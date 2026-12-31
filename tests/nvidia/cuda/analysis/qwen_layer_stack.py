# RUN: roundtrip %s:Qwen3_1_7B | filecheck %s --check-prefix=STACK
# STACK: layers = ModuleList({{.*}}, 28)
# RUN: tilefoundry analyze %s:Qwen3_1_7B_DecoderLayer.decoder_layer --dim ctx_len=128 | filecheck %s --check-prefix=LAYER
# LAYER: # Tensor[

from tilefoundry_nvidia.cuda.models.qwen3_1_7b import model

Qwen3_1_7B = model.Qwen3_1_7B
Qwen3_1_7B_DecoderLayer = model.Qwen3_1_7B_DecoderLayer
