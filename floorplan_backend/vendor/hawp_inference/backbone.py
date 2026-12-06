"""Official HAWPv3 hourglass builder without the unused model registry.

The constructor arguments and modules match hawp/fsl/backbones/build.py at
92ae446875ef9296fc95de7313519aabd638ebb5. No pretrained download occurs here.
"""
from .stacked_hg import HourglassNet, Bottleneck2D
from .multi_task_head import MultitaskHead


def build_backbone(config, *, gray_scale=False):
    """Keep the checkpoint's exact named hourglass and multitask heads."""
    model_config = config.MODEL
    model = HourglassNet(
        input_channels=1 if gray_scale else 3,
        block=Bottleneck2D,
        inplanes=model_config.HGNETS.INPLANES,
        num_feats=model_config.OUT_FEATURE_CHANNELS // 2,
        depth=model_config.HGNETS.DEPTH,
        head=lambda inputs, outputs: MultitaskHead(
            inputs, outputs, head_size=model_config.HEAD_SIZE),
        num_stacks=model_config.HGNETS.NUM_STACKS,
        num_blocks=model_config.HGNETS.NUM_BLOCKS,
        num_classes=sum(sum(model_config.HEAD_SIZE, [])),
    )
    model.out_feature_channels = model_config.OUT_FEATURE_CHANNELS
    return model
