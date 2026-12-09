"""Check real graph-input routing, opening-safe edges and conservative wall edits."""
from copy import deepcopy
import numpy as np
from PIL import Image
import pytest
import torch
from floorplan_backend.wall_graph_integration.decoder import typed_projection,graph_prediction,guarded_labels,vector_graph,line_mask,geometry_set


def inputs():
    torch.manual_seed(6)
    cache={"baseJunctionLogits":torch.randn(1,13,32,40)}
    output={"wallLogits":torch.full((1,1,32,40),-2.),
            "geometryJunctionLogits":torch.randn(1,13,32,40)-3,
            "junctionLogits":torch.randn(1,1,32,40)}
    output["wallLogits"][:,:,10:20,12:28]=2
    return cache,output


def test_projection_keeps_orientation_and_uses_new_maximum():
    cache,output=inputs();prior=cache["baseJunctionLogits"]
    typed=typed_projection(prior,output["junctionLogits"])
    assert torch.allclose(typed.amax(1,keepdim=True),output["junctionLogits"],atol=1e-6)
    assert torch.equal(typed.argmax(1),prior.argmax(1))


def test_official_confidence_reproduces_typed_prior_exactly():
    cache,_=inputs();prior=cache["baseJunctionLogits"]
    assert torch.equal(typed_projection(prior,prior.amax(1,keepdim=True)),prior)


def test_alpha_zero_is_original_decoder_head_and_inputs_do_not_mutate():
    cache,output=inputs();before={k:v.clone() for k,v in output.items()}
    result=graph_prediction(cache,output,{"alpha":0.,"scope":"all"})
    assert torch.equal(result["junctionLogits"],output["geometryJunctionLogits"])
    assert all(torch.equal(output[k],v) for k,v in before.items())


def test_new_confidence_is_passed_to_actual_decoder_input():
    cache,output=inputs()
    result=graph_prediction(cache,output,{"alpha":1.,"scope":"all"})
    assert torch.allclose(result["junctionLogits"].amax(1,keepdim=True),output["junctionLogits"],atol=1e-6)
    assert torch.equal(result["wallLogits"],output["wallLogits"])
    assert not torch.equal(result["junctionLogits"],output["geometryJunctionLogits"])


def test_wall_scope_leaves_distant_decoder_hints_unchanged():
    cache,output=inputs();result=graph_prediction(cache,output,{"alpha":1.,"scope":"wall"})
    assert torch.equal(result["junctionLogits"][:,:,0,0],output["geometryJunctionLogits"][:,:,0,0])
    assert not torch.equal(result["junctionLogits"][:,:,15,20],output["geometryJunctionLogits"][:,:,15,20])


def test_zero_and_shift_are_graph_interventions_only():
    cache,output=inputs();original=output["junctionLogits"].clone()
    profile={"alpha":1.,"scope":"all"}
    zero=graph_prediction(cache,output,profile,"zero")["junctionLogits"]
    shifted=graph_prediction(cache,output,profile,"shifted")["junctionLogits"]
    assert torch.allclose(zero.amax(1,keepdim=True),torch.full_like(original,-20.),atol=1e-6)
    assert torch.allclose(shifted.amax(1,keepdim=True),torch.roll(original,10,-1),atol=1e-6)
    assert torch.equal(output["junctionLogits"],original)


@pytest.mark.parametrize("guard",["ink_confidence","add_only"])
def test_guard_protects_openings_railing_and_rejects_weak_additions(guard):
    reference=np.zeros((64,64),np.uint8);reference[5,5]=8
    candidate=reference.copy();icons=np.zeros_like(reference);icons[10,10]=1
    for point in [(10,10),(20,20),(40,40)]:candidate[point]=2
    pixels=np.full((64,64,3),255,np.uint8)
    for point in [(10,10),(20,20),(40,40)]:pixels[point]=0
    logits=torch.full((1,1,64,64),-10.);logits[:,:,10,10]=2;logits[:,:,20,20]=2
    before=reference.copy()
    result,stats=guarded_labels(reference,candidate,icons,logits,Image.fromarray(pixels),guard)
    assert result[20,20]==2 and result[40,40]==0 and result[10,10]==0 and result[5,5]==8
    assert stats["accepted"]==1
    assert np.array_equal(reference,before)


def test_add_only_never_removes_an_existing_wall():
    reference=np.zeros((32,32),np.uint8);reference[16,16]=2
    result,_=guarded_labels(reference,np.zeros_like(reference),np.zeros_like(reference),
         torch.full((1,1,32,32),-10.),Image.new("RGB",(32,32),"white"),"add_only")
    assert np.array_equal(result,reference)


def graph_fixture(score=.8):
    return {"workSize":{"height":64,"width":64},"lines":[{"points":[[5,32],[58,32]],"score":score,"source":"test typed line"}]}


def test_vector_graph_splits_at_openings_and_preserves_short_supported_parts():
    rooms=np.zeros((64,64),np.uint8);rooms[30:35,5:59]=2
    icons=np.zeros_like(rooms);icons[29:36,20:25]=1
    graph=vector_graph(graph_fixture(),rooms,icons)
    assert len(graph["edges"])==2 and all(n["degree"]==1 for n in graph["nodes"])
    pixels=line_mask(graph)
    assert not pixels[:,19:26].any()
    assert pixels[32,5:19].all() and pixels[32,26:59].all()


def test_graph_geometry_comparison_does_not_count_score_only_changes():
    rooms=np.zeros((64,64),np.uint8);rooms[30:35,5:59]=2;icons=np.zeros_like(rooms)
    first=vector_graph(graph_fixture(.1),rooms,icons);second=vector_graph(graph_fixture(.9),rooms,icons)
    assert geometry_set(first)==geometry_set(second)


def test_no_supported_wall_produces_no_vector_edges():
    graph=vector_graph(graph_fixture(),np.zeros((64,64),np.uint8),np.zeros((64,64),np.uint8))
    assert graph["nodes"]==[] and graph["edges"]==[] and not line_mask(graph).any()


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA device unavailable")
def test_cpu_feature_cache_can_feed_gpu_refined_confidence():
    cache,output=inputs();prior=cache["baseJunctionLogits"]
    confidence=output["junctionLogits"].cuda()
    result=typed_projection(prior,confidence)
    assert result.is_cuda
    assert torch.allclose(result.amax(1,keepdim=True),confidence,atol=1e-6)
    assert prior.device.type=="cpu"


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA device unavailable")
@pytest.mark.parametrize("source",["refined","official","zero","shifted"])
def test_every_graph_source_routes_cpu_cache_to_gpu_decoder(source):
    cache,output=inputs();gpu_output={k:v.cuda() for k,v in output.items()}
    result=graph_prediction(cache,gpu_output,{"alpha":.5,"scope":"wall"},source)
    assert result["junctionLogits"].is_cuda
    assert torch.equal(result["wallLogits"],gpu_output["wallLogits"])
    assert cache["baseJunctionLogits"].device.type=="cpu"
