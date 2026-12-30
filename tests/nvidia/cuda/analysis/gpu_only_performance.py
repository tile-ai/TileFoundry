# RUN: roundtrip %s:_GpuOnlyGemm
# RUN: tilefoundry analyze %s:_GpuOnlyGemm %t.gpu1.json --performance --json
# RUN: json_facts %t.gpu1.json --key /functions/0/function_records/performance > %t.gpu1.facts
# RUN: tilefoundry analyze %s:_GpuOnlyGemm %t.gpu2.json --performance --topology gpu --json
# RUN: json_facts %t.gpu2.json --key /functions/0/function_records/performance > %t.gpu2.facts
# RUN: diff %t.gpu1.facts %t.gpu2.facts



"""A card-sharded gemm that declares no level below the card."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_GPU = Topology("gpu", 8)
_MESH = Mesh((_GPU,), Layout((8,)), ("dp",))
_ROWS = ShardLayout(Layout((8, 512, 2048), (0, 2048, 1)), (Split(0),), _MESH)
_COPY = ShardLayout(Layout((2048, 2048), (2048, 1)), (Broadcast(),), _MESH)


@module(entry="forward", target=cuda.Target("nvidia.b200_sxm", device_count=8), topologies=(_GPU,))
class _GpuOnlyGemm:
    @func
    def forward(a: Tensor[(4096, 2048), "bf16", _ROWS, "gmem"], w: Tensor[(2048, 2048), "bf16", _COPY, "gmem"]):
        with _MESH:
            return tf.matmul(a, w)
