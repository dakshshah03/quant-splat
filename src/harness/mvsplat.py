# TODO: quantize encoder ONLY
from collections import OrderedDict
import torch
import torch.nn as nn
from torchao.quantization import (
    FqnToConfig,
    Int4WeightOnlyConfig,
    Int8DynamicActivationInt8WeightConfig,
    quantize_,
)

# likely only quantize layers 0-5 in transformer, avoid touching the conv2d and unet layers
# skip depth and gaussian predictor layers
quant_dict = OrderedDict([
    ("encoder.backbone.transformer", None)
])

def quantize_mvsplat():
    linear_config


# encoder.backbone.backbone.conv1
# encoder.backbone.backbone.layer1.0.conv1
# encoder.backbone.backbone.layer1.0.conv2
# encoder.backbone.backbone.layer1.1.conv1
# encoder.backbone.backbone.layer1.1.conv2
# encoder.backbone.backbone.layer2.0.conv1
# encoder.backbone.backbone.layer2.0.conv2
# encoder.backbone.backbone.layer2.0.downsample.0
# encoder.backbone.backbone.layer2.1.conv1
# encoder.backbone.backbone.layer2.1.conv2
# encoder.backbone.backbone.layer3.0.conv1
# encoder.backbone.backbone.layer3.0.conv2
# encoder.backbone.backbone.layer3.0.downsample.0
# encoder.backbone.backbone.layer3.1.conv1
# encoder.backbone.backbone.layer3.1.conv2
# encoder.backbone.backbone.conv2
# encoder.backbone.transformer.layers.0.self_attn.q_proj
# encoder.backbone.transformer.layers.0.self_attn.k_proj
# encoder.backbone.transformer.layers.0.self_attn.v_proj
# encoder.backbone.transformer.layers.0.self_attn.merge
# encoder.backbone.transformer.layers.0.self_attn.norm1
# encoder.backbone.transformer.layers.0.cross_attn_ffn.q_proj
# encoder.backbone.transformer.layers.0.cross_attn_ffn.k_proj
# encoder.backbone.transformer.layers.0.cross_attn_ffn.v_proj
# encoder.backbone.transformer.layers.0.cross_attn_ffn.merge
# encoder.backbone.transformer.layers.0.cross_attn_ffn.norm1
# encoder.backbone.transformer.layers.0.cross_attn_ffn.mlp.0
# encoder.backbone.transformer.layers.0.cross_attn_ffn.mlp.2
# encoder.backbone.transformer.layers.0.cross_attn_ffn.norm2
# encoder.backbone.transformer.layers.1.self_attn.q_proj
# encoder.backbone.transformer.layers.1.self_attn.k_proj
# encoder.backbone.transformer.layers.1.self_attn.v_proj
# encoder.backbone.transformer.layers.1.self_attn.merge
# encoder.backbone.transformer.layers.1.self_attn.norm1
# encoder.backbone.transformer.layers.1.cross_attn_ffn.q_proj
# encoder.backbone.transformer.layers.1.cross_attn_ffn.k_proj
# encoder.backbone.transformer.layers.1.cross_attn_ffn.v_proj
# encoder.backbone.transformer.layers.1.cross_attn_ffn.merge
# encoder.backbone.transformer.layers.1.cross_attn_ffn.norm1
# encoder.backbone.transformer.layers.1.cross_attn_ffn.mlp.0
# encoder.backbone.transformer.layers.1.cross_attn_ffn.mlp.2
# encoder.backbone.transformer.layers.1.cross_attn_ffn.norm2
# encoder.backbone.transformer.layers.2.self_attn.q_proj
# encoder.backbone.transformer.layers.2.self_attn.k_proj
# encoder.backbone.transformer.layers.2.self_attn.v_proj
# encoder.backbone.transformer.layers.2.self_attn.merge
# encoder.backbone.transformer.layers.2.self_attn.norm1
# encoder.backbone.transformer.layers.2.cross_attn_ffn.q_proj
# encoder.backbone.transformer.layers.2.cross_attn_ffn.k_proj
# encoder.backbone.transformer.layers.2.cross_attn_ffn.v_proj
# encoder.backbone.transformer.layers.2.cross_attn_ffn.merge
# encoder.backbone.transformer.layers.2.cross_attn_ffn.norm1
# encoder.backbone.transformer.layers.2.cross_attn_ffn.mlp.0
# encoder.backbone.transformer.layers.2.cross_attn_ffn.mlp.2
# encoder.backbone.transformer.layers.2.cross_attn_ffn.norm2
# encoder.backbone.transformer.layers.3.self_attn.q_proj
# encoder.backbone.transformer.layers.3.self_attn.k_proj
# encoder.backbone.transformer.layers.3.self_attn.v_proj
# encoder.backbone.transformer.layers.3.self_attn.merge
# encoder.backbone.transformer.layers.3.self_attn.norm1
# encoder.backbone.transformer.layers.3.cross_attn_ffn.q_proj
# encoder.backbone.transformer.layers.3.cross_attn_ffn.k_proj
# encoder.backbone.transformer.layers.3.cross_attn_ffn.v_proj
# encoder.backbone.transformer.layers.3.cross_attn_ffn.merge
# encoder.backbone.transformer.layers.3.cross_attn_ffn.norm1
# encoder.backbone.transformer.layers.3.cross_attn_ffn.mlp.0
# encoder.backbone.transformer.layers.3.cross_attn_ffn.mlp.2
# encoder.backbone.transformer.layers.3.cross_attn_ffn.norm2
# encoder.backbone.transformer.layers.4.self_attn.q_proj
# encoder.backbone.transformer.layers.4.self_attn.k_proj
# encoder.backbone.transformer.layers.4.self_attn.v_proj
# encoder.backbone.transformer.layers.4.self_attn.merge
# encoder.backbone.transformer.layers.4.self_attn.norm1
# encoder.backbone.transformer.layers.4.cross_attn_ffn.q_proj
# encoder.backbone.transformer.layers.4.cross_attn_ffn.k_proj
# encoder.backbone.transformer.layers.4.cross_attn_ffn.v_proj
# encoder.backbone.transformer.layers.4.cross_attn_ffn.merge
# encoder.backbone.transformer.layers.4.cross_attn_ffn.norm1
# encoder.backbone.transformer.layers.4.cross_attn_ffn.mlp.0
# encoder.backbone.transformer.layers.4.cross_attn_ffn.mlp.2
# encoder.backbone.transformer.layers.4.cross_attn_ffn.norm2
# encoder.backbone.transformer.layers.5.self_attn.q_proj
# encoder.backbone.transformer.layers.5.self_attn.k_proj
# encoder.backbone.transformer.layers.5.self_attn.v_proj
# encoder.backbone.transformer.layers.5.self_attn.merge
# encoder.backbone.transformer.layers.5.self_attn.norm1
# encoder.backbone.transformer.layers.5.cross_attn_ffn.q_proj
# encoder.backbone.transformer.layers.5.cross_attn_ffn.k_proj
# encoder.backbone.transformer.layers.5.cross_attn_ffn.v_proj
# encoder.backbone.transformer.layers.5.cross_attn_ffn.merge
# encoder.backbone.transformer.layers.5.cross_attn_ffn.norm1
# encoder.backbone.transformer.layers.5.cross_attn_ffn.mlp.0
# encoder.backbone.transformer.layers.5.cross_attn_ffn.mlp.2
# encoder.backbone.transformer.layers.5.cross_attn_ffn.norm2
# encoder.depth_predictor.corr_refine_net.0
# encoder.depth_predictor.corr_refine_net.1
# encoder.depth_predictor.corr_refine_net.3.input_blocks.0.0
# encoder.depth_predictor.corr_refine_net.3.input_blocks.1.0.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.input_blocks.1.0.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.input_blocks.1.0.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.input_blocks.1.0.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.input_blocks.2.0.op
# encoder.depth_predictor.corr_refine_net.3.input_blocks.3.0.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.input_blocks.3.0.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.input_blocks.3.0.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.input_blocks.3.0.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.input_blocks.4.0.op
# encoder.depth_predictor.corr_refine_net.3.input_blocks.5.0.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.input_blocks.5.0.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.input_blocks.5.0.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.input_blocks.5.0.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.input_blocks.5.1.qkv
# encoder.depth_predictor.corr_refine_net.3.input_blocks.5.1.proj_out
# encoder.depth_predictor.corr_refine_net.3.input_blocks.5.1.norm
# encoder.depth_predictor.corr_refine_net.3.middle_block.0.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.middle_block.0.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.middle_block.0.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.middle_block.0.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.middle_block.2.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.middle_block.2.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.middle_block.2.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.middle_block.2.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.0.0.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.0.0.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.0.0.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.0.0.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.0.0.skip_connection
# encoder.depth_predictor.corr_refine_net.3.output_blocks.0.1.qkv
# encoder.depth_predictor.corr_refine_net.3.output_blocks.0.1.proj_out
# encoder.depth_predictor.corr_refine_net.3.output_blocks.0.1.norm
# encoder.depth_predictor.corr_refine_net.3.output_blocks.1.0.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.1.0.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.1.0.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.1.0.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.1.0.skip_connection
# encoder.depth_predictor.corr_refine_net.3.output_blocks.1.1.qkv
# encoder.depth_predictor.corr_refine_net.3.output_blocks.1.1.proj_out
# encoder.depth_predictor.corr_refine_net.3.output_blocks.1.1.norm
# encoder.depth_predictor.corr_refine_net.3.output_blocks.1.2.conv
# encoder.depth_predictor.corr_refine_net.3.output_blocks.2.0.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.2.0.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.2.0.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.2.0.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.2.0.skip_connection
# encoder.depth_predictor.corr_refine_net.3.output_blocks.3.0.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.3.0.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.3.0.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.3.0.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.3.0.skip_connection
# encoder.depth_predictor.corr_refine_net.3.output_blocks.3.1.conv
# encoder.depth_predictor.corr_refine_net.3.output_blocks.4.0.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.4.0.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.4.0.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.4.0.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.4.0.skip_connection
# encoder.depth_predictor.corr_refine_net.3.output_blocks.5.0.in_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.5.0.in_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.5.0.out_layers.0
# encoder.depth_predictor.corr_refine_net.3.output_blocks.5.0.out_layers.1
# encoder.depth_predictor.corr_refine_net.3.output_blocks.5.0.skip_connection
# encoder.depth_predictor.corr_refine_net.3.out.0
# encoder.depth_predictor.corr_refine_net.3.out.1
# encoder.depth_predictor.corr_refine_net.4
# encoder.depth_predictor.regressor_residual
