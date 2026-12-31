# RUN: roundtrip %s:StoredBounds
# RUN: build %s
# RUN: emit %s | filecheck %s --check-prefix=STORED

# STORED: for ({{.*}}; i_{{[0-9]+}} < k_tensor(0);
# STORED: if ((i_{{[0-9]+}}) < (held_{{[0-9]+}}(0)))
# STORED: "r"(unsigned((held_{{[0-9]+}}(0)) < (3)))

"""A rank 0 tensor in gmem or rmem is read through its element where a scalar is read."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda


@module(entry="host", target=cuda.Target("nvidia.h200_sxm"))
class StoredBounds:
    @prim_func(target=cuda.Target("nvidia.h200_sxm"), output_count=0)
    def device(k: Tensor[(), "i64"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as thread:
            held = T.alloc_tensor(tensor_type=Tensor[(), "i64", None, "rmem"])
            T.copy(k, held)
            bar = T.alloc_tensor(Tensor[(1,), "i64", None, "smem"])
            T.mbarrier_init(bar, arrive_count=1)
            T.sync(thread)
            for i in range(thread.lane, k, 32):
                if i < held:
                    pass
            T.mbarrier_wait_parity(bar, held < 3)

    @prim_func(target=cpu.Target(), output_count=0)
    def host(k: Tensor[(), "i64"]):
        launch(device, k, grid=(1, 1, 1), block=(32, 1, 1))
