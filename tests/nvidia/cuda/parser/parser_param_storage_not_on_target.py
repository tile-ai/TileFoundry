from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@func(target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1),))
def wrong(x: Tensor[(4,), "f32", None, "tmem"]):
    return x

# RUN: not as_script %s 2>&1 | filecheck %s
# CHECK: ParseError: storage tmem is not allowed by hardware context ('gmem', 'smem', 'rmem', 'umat') (role 'parameter') at {{.*}}/parser_param_storage_not_on_target.py:[[# @LINE - 4]]:14
