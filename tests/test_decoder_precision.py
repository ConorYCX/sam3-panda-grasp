"""Exercise SAM 3's real autocast-disabled decoder FFN after conversion."""
import pytest
import torch
from sam3.model.decoder import TransformerDecoderLayer
from panda_pick_place.vision import SAMSegmenter


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decoder_ffn_accepts_fp32_residuals_after_model_conversion(dtype):
    layer = TransformerDecoderLayer(
        activation="relu", d_model=4, dim_feedforward=8, dropout=0,
        cross_attention=torch.nn.MultiheadAttention(4, 2), n_heads=2)
    model = torch.nn.Module()
    model.add_module("decoder_layer", layer)
    model.add_module("backbone_projection", torch.nn.Linear(4, 4))
    SAMSegmenter._prepare_model(model, torch.device("cpu"), dtype)
    output = layer.forward_ffn(torch.randn(3, 1, 4, dtype=torch.float32))
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    assert model.backbone_projection.weight.dtype == dtype
