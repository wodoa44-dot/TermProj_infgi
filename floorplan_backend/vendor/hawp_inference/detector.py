"""Inference-only port of official HAWPv3; numerical inference methods retained.

Upstream: cherubicXN/hawp at 92ae446875ef9296fc95de7313519aabd638ebb5.
Training targets/CUDA extension, training methods and registry are omitted.
See provenance.json and LICENSE. State dictionary is loaded strictly.
"""
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .base import HAWPBase
from .heatmap_decoder import PixelShuffleDecoder
from .backbone import build_backbone

class HAWP(HAWPBase):
    def __init__(self, cfg, *, gray_scale=False):
        super(HAWP, self).__init__(
            num_points = cfg.MODEL.LOI_POOLING.NUM_POINTS,
            num_residuals = int(cfg.MODEL.PARSING_HEAD.USE_RESIDUAL),
            distance_threshold =  cfg.ENCODER.DIS_TH)

        # Training-only CUDA target encoder is not constructed for inference.

        self.backbone = build_backbone(cfg,gray_scale=gray_scale)

        self.n_dyn_junc = cfg.MODEL.PARSING_HEAD.N_DYN_JUNC
        self.n_dyn_posl = cfg.MODEL.PARSING_HEAD.N_DYN_POSL
        self.n_dyn_negl = cfg.MODEL.PARSING_HEAD.N_DYN_NEGL
        self.n_dyn_othr = cfg.MODEL.PARSING_HEAD.N_DYN_OTHR
        self.n_dyn_othr2= cfg.MODEL.PARSING_HEAD.N_DYN_OTHR2

        #Matcher
        self.j2l_threshold = cfg.MODEL.PARSING_HEAD.J2L_THRESHOLD
        self.jmatch_threshold = cfg.MODEL.PARSING_HEAD.JMATCH_THRESHOLD

        # LOI POOLING
        self.use_init_lines = cfg.MODEL.LOI_POOLING.USE_INIT_LINES
        self.dim_junction_feature    = cfg.MODEL.LOI_POOLING.DIM_JUNCTION_FEATURE
        self.dim_junction_feature    = cfg.MODEL.LOI_POOLING.DIM_JUNCTION_FEATURE
        self.dim_edge_feature = cfg.MODEL.LOI_POOLING.DIM_EDGE_FEATURE
        self.dim_fc     = cfg.MODEL.LOI_POOLING.DIM_FC


        self.n_out_junc = cfg.MODEL.PARSING_HEAD.N_OUT_JUNC
        self.n_out_line = cfg.MODEL.PARSING_HEAD.N_OUT_LINE

        # TODO: add to cfg
        self.num_junctions_inference = 300
        self.junction_threshold_hm = 0.008
        self.use_residual = int(cfg.MODEL.PARSING_HEAD.USE_RESIDUAL)
        
        assert cfg.MODEL.LOI_POOLING.TYPE in ['softmax', 'sigmoid']
        assert cfg.MODEL.LOI_POOLING.ACTIVATION in ['relu', 'gelu']

        self.loi_cls_type = cfg.MODEL.LOI_POOLING.TYPE
        self.loi_layer_norm = cfg.MODEL.LOI_POOLING.LAYER_NORM
        self.loi_activation = nn.ReLU if cfg.MODEL.LOI_POOLING.ACTIVATION == 'relu' else nn.GELU        

        self.fc1 = nn.Conv2d(256, self.dim_junction_feature, 1)

        self.fc3 = nn.Conv2d(256, self.dim_edge_feature, 1)
        self.fc4 = nn.Conv2d(256, self.dim_edge_feature, 1)

        self.regional_head = nn.Conv2d(256, 1, 1)
        fc2 = [nn.Linear(self.dim_junction_feature*2 + (self.num_points-2)*self.dim_edge_feature*(1+self.use_init_lines), self.dim_fc),
        ]
        for i in range(2):
            fc2.append(nn.ReLU(True))
            fc2.append(nn.Linear(self.dim_fc,self.dim_fc))

        
        self.fc2 = nn.Sequential(*fc2)
        self.fc2_res = nn.Sequential(nn.Linear((1+self.use_init_lines)*(self.num_points-2)*self.dim_edge_feature, self.dim_fc),nn.ReLU(True))

        self.line_mlp = nn.Sequential(
            nn.Linear((self.num_points-2)*self.dim_edge_feature,128),
            nn.ReLU(True),
            nn.Linear(128,32),nn.ReLU(True),
            nn.Linear(32,1)
        )

        if self.loi_cls_type == 'softmax':
            self.fc2_head = nn.Linear(self.dim_fc, 2)
            self.loss = nn.CrossEntropyLoss(reduction='none')
        elif self.loi_cls_type == 'sigmoid':
            self.fc2_head = nn.Linear(self.dim_fc, 1)
            self.loss = nn.BCEWithLogitsLoss(reduction='none')
        else:
            raise NotImplementError()
        
        self.use_heatmap_decoder = cfg.MODEL.USE_LINE_HEATMAP
        if self.use_heatmap_decoder:
            self.heatmap_decoder = PixelShuffleDecoder(input_feat_dim=256)

        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        self.train_step = 0

    def wireframe_matcher(self, juncs_pred, lines_pred, is_train=False, is_shuffle=False):
        cost1 = torch.sum((lines_pred[:,:2]-juncs_pred[:,None])**2,dim=-1)
        cost2 = torch.sum((lines_pred[:,2:]-juncs_pred[:,None])**2,dim=-1)
        
        dis1, idx_junc_to_end1 = cost1.min(dim=0)
        dis2, idx_junc_to_end2 = cost2.min(dim=0)
        length = torch.sum((lines_pred[:,:2]-lines_pred[:,2:])**2,dim=-1)


        idx_junc_to_end_min = torch.min(idx_junc_to_end1,idx_junc_to_end2)
        idx_junc_to_end_max = torch.max(idx_junc_to_end1,idx_junc_to_end2)

        iskeep = idx_junc_to_end_min < idx_junc_to_end_max
        if self.j2l_threshold>0:
            iskeep *= (dis1<self.j2l_threshold)*(dis2<self.j2l_threshold)

        idx_lines_for_junctions = torch.stack((idx_junc_to_end_min[iskeep],idx_junc_to_end_max[iskeep]),dim=1)#.unique(dim=0)


        if is_shuffle:
            cost_atoi_argsort = torch.randperm(iskeep.sum(),device=juncs_pred.device)
        else:
            cost_atoi = torch.min(
             torch.sum((juncs_pred[idx_lines_for_junctions].reshape(-1,4) - lines_pred[iskeep])**2,dim=-1),
             torch.sum((juncs_pred[idx_lines_for_junctions].reshape(-1,4) - lines_pred[iskeep][:,[2,3,0,1]])**2,dim=-1)
             )

            cost_atoi_argsort = cost_atoi.argsort(descending=True)
            

        lines_pred_kept = lines_pred[iskeep][cost_atoi_argsort]
        idx_lines_for_junctions = idx_lines_for_junctions[cost_atoi_argsort]

        _, perm = np.unique(idx_lines_for_junctions.cpu().numpy(),return_index=True,axis=0)

        idx_lines_for_junctions = idx_lines_for_junctions[perm]
        lines_init = lines_pred_kept[perm]
        
        if is_train:
            idx_lines_for_junctions_mirror = torch.cat((idx_lines_for_junctions[:,1,None],idx_lines_for_junctions[:,0,None]),dim=1)
            idx_lines_for_junctions = torch.cat((idx_lines_for_junctions, idx_lines_for_junctions_mirror))
        
        #lines_adjusted = torch.cat((juncs_pred[idx_lines_for_junctions[:,0]], juncs_pred[idx_lines_for_junctions[:,1]]),dim=1)
        lines_adjusted = juncs_pred[idx_lines_for_junctions].reshape(-1,4)
        #lines_adjusted = torch.stack((juncs_pred[idx_lines_for_junctions[:,0]], juncs_pred[idx_lines_for_junctions[:,1]]),dim=1)
        
        return lines_adjusted, lines_init, perm, idx_lines_for_junctions

    def forward_test(self, images, annotations = None):
        device = images.device

        extra_info = {
            'time_backbone': 0.0,
            'time_proposal': 0.0,
            'time_matching': 0.0,
            'time_verification': 0.0,
        }

        extra_info['time_backbone'] = time.time()

        outputs, features = self.backbone(images)

        loi_features = self.fc1(features)
        loi_features_thin = self.fc3(features)
        loi_features_aux = self.fc4(features)

        output = outputs[0]
        md_pred = output[:,:3].sigmoid()
        dis_pred = output[:,3:4].sigmoid()
        res_pred = output[:,4:5].sigmoid()
        jloc_pred= output[:,5:7].softmax(1)[:,1:]
        jloc_logits = output[:,5:7].softmax(1)
        joff_pred= output[:,7:9].sigmoid() - 0.5

        extra_info['time_backbone'] = time.time() - extra_info['time_backbone']

        batch_size = md_pred.size(0)
        
        lines_pred = self.hafm_decoding(md_pred, dis_pred, res_pred if self.use_residual else None, flatten = True)[0]


        jloc_pred_nms = self.non_maximum_suppression(jloc_pred[0])

        #building
        # self.num_junctions_inference = 512
        topK = min(self.num_junctions_inference, int((jloc_pred_nms>self.junction_threshold_hm).float().sum().item()))
        
        juncs_pred, _ = self.get_junctions(jloc_pred_nms,joff_pred[0], topk=topK,th=self.junction_threshold_hm)
        if juncs_pred.shape[0] == 0:
            return {'lines_pred': None, 'lines_score': None}
        lines_adjusted, lines_init, perm, _ = self.wireframe_matcher(juncs_pred, lines_pred)
        matcher_time = time.time()
        # lines_adjusted_trials = []
        # lines_init_trials = []
        # for i in range(10):
        #     lines_adjusted, lines_init, perm = self.wireframe_matcher(juncs_pred, lines_pred)
        #     lines_adjusted_trials.append(lines_adjusted)
        #     lines_init_trials.append(lines_init)
        # matcher_time = time.time()-matcher_time
        # lines_init_trials = torch.stack(lines_init_trials)
        # is_stable = lines_init_trials.std(dim=0).mean(dim=-1)<1e-6
        
        e1_features = self.bilinear_sampling(loi_features[0], lines_adjusted[:,:2]-0.5).t()
        e2_features = self.bilinear_sampling(loi_features[0], lines_adjusted[:,2:]-0.5).t()

        f1 = self.compute_loi_features(loi_features_thin[0],lines_adjusted, tspan=self.tspan[...,1:-1])
        if self.use_init_lines:
            f2 = self.compute_loi_features(loi_features_aux[0],lines_init, tspan=self.tspan[...,1:-1])
            line_features = torch.cat((e1_features,e2_features,f1,f2),dim=-1)
            logits = self.fc2_head(self.fc2(line_features)+self.fc2_res(torch.cat((f1,f2),dim=-1)))
        else:
            line_features = torch.cat((e1_features,e2_features,f1),dim=-1)
            logits = self.fc2_head(self.fc2(line_features)+self.fc2_res(f1))


        if self.loi_cls_type == 'softmax':
            scores = logits.softmax(dim=-1)[:,1]
        else:
            scores = logits.sigmoid()[:,0]

        sarg = torch.argsort(scores,descending=True)

        lines_final = lines_adjusted[sarg]
        score_final = scores[sarg]
        lines_before = lines_init[sarg]

        num_detection = min((score_final>0.00).sum(),1000)
        lines_final = lines_final[:num_detection]
        score_final = score_final[:num_detection]

        juncs_final = juncs_pred
        juncs_score = _

        sx = annotations[0]['width']/output.size(3)
        sy = annotations[0]['height']/output.size(2)

        lines_final[:,0] *= sx
        lines_final[:,1] *= sy
        lines_final[:,2] *= sx
        lines_final[:,3] *= sy

        juncs_final[:,0] *= sx
        juncs_final[:,1] *= sy

        output = {
            'lines_pred': lines_final,
            'lines_score': score_final,
            'juncs_pred': juncs_final,
            'juncs_score': juncs_score,
            'num_proposals': lines_adjusted.size(0),
            'filename': annotations[0]['filename'],
            'width': annotations[0]['width'],
            'height': annotations[0]['height'],
        }
        # Plain dict preserves the upstream output mapping without easydict.
        return output, extra_info

    def forward(self, images, annotations=None):
        if self.training:
            raise RuntimeError("This vendored HAWP port supports inference only.")
        return self.forward_test(images, annotations)
