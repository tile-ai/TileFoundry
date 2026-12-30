# RUN: as_script %s:Qwen3_5_35B_A3B | filecheck %s

# CHECK: entry="linear_attention",
# CHECK-NEXT: target=
# CHECK-NEXT: topologies=
# CHECK-NEXT: )
# CHECK-NEXT: class Qwen3_5LinearAttention:
# CHECK-LABEL: class Qwen3_5LinearAttentionDecoderLayer:
# CHECK-NEXT: mixer = Qwen3_5LinearAttention
# CHECK-NEXT: moe = Qwen3_5MoE
# CHECK: entry="full_attention",
# CHECK-NEXT: target=
# CHECK-NEXT: topologies=
# CHECK-NEXT: )
# CHECK-NEXT: class Qwen3_5FullAttention:
# CHECK-LABEL: class Qwen3_5FullAttentionDecoderLayer:
# CHECK-NEXT: mixer = Qwen3_5FullAttention
# CHECK-NEXT: moe = Qwen3_5MoE
# CHECK-LABEL: class Qwen3_5_35B_A3B:
# CHECK-NEXT: layers = ModuleList(({{((Qwen3_5LinearAttentionDecoderLayer, ){3}Qwen3_5FullAttentionDecoderLayer,([ ]|(?=[)]))){10}[)]}})

"""The published decoder stack repeats three linear layers and one full layer."""

from tilefoundry_nvidia.cuda.models.qwen3_5_35b_a3b import model

Qwen3_5_35B_A3B = model.Qwen3_5_35B_A3B
