# RUN: analyze %s:Mod.entry --cli-source %s:Mod.entry | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %s:Mod.leaf --cli-source %s:Mod.leaf | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: analyze %s:Mod.other --cli-source %s:Mod.other | filecheck %s --check-prefix=CASE2 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 51539608064
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 160
# CASE0-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: allocation_over_bound = []
# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 512
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "smem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 64
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2: allocation_over_bound = []
# CASE2-NOT: allocation_over_bound{{.*}}
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE2: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 51539608064
# CASE2-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE2-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[2].capacity_bytes = {{.*}}
# CASE2-NEXT: functions[0].function_records.memory.peaks[2].memory_level = "smem"
# CASE2-NEXT: functions[0].function_records.memory.peaks[2].peak_bytes = 160
# CASE2-NEXT: functions[0].function_records.memory.peaks[2].persistent_bytes = {{.*}}
# CASE2-NOT: functions[0].function_records.memory.peaks{{.*}}

"""Modules whose sibling-only weights must stay lazy when one leaf runs."""

from tilefoundry import runtime
from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

D, W = 64, 4
PER = 48 * (1 << 30) // 2 // D


@module(entry="entry", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", W),))
class Mod:
    """Sibling weights total 96 GiB, so checking any leaf loads too much today."""

    @func
    def leaf(x: Tensor[(1, D), "f32"]) -> Tensor[(1, D), "f32"]:
        """A leaf with no constants, beside functions with medium weights."""
        with Mesh(("cta",), layout=(W,), names=("w",)) as m:
            xs = tf.reshard(x, (1, D @ m.w), "smem")
            return tf.reshard(xs + xs, (1, D), "gmem")

    @func
    def entry(
        x: Tensor[(1, D), "f32"], w_a: ConstTensor[(PER, D), "bf16"]
    ) -> Tensor[(1, D), "f32"]:
        with Mesh(("cta",), layout=(W,), names=("w",)) as m:
            xs = tf.reshard(x, (1, D @ m.w), "smem")
            ws = tf.reshard(w_a[0:1, :], (1, D @ m.w), "smem")
            return tf.reshard(xs + tf.cast(ws, dtype="f32"), (1, D), "gmem")

    @func
    def other(
        x: Tensor[(1, D), "f32"], w_b: ConstTensor[(PER, D), "bf16"]
    ) -> Tensor[(1, D), "f32"]:
        """The second declaration keeps each function below the memory budget."""
        with Mesh(("cta",), layout=(W,), names=("w",)) as m:
            xs = tf.reshard(x, (1, D @ m.w), "smem")
            ws = tf.reshard(w_b[0:1, :], (1, D @ m.w), "smem")
            return tf.reshard(xs * tf.cast(ws, dtype="f32"), (1, D), "gmem")


@module(entry="entry", target=cpu.Target(), topologies=(Topology("cta", W),))
class Small:
    @func
    def leaf(x: Tensor[(1, D), "f32"]) -> Tensor[(1, D), "f32"]:
        """A runnable leaf with no constants."""
        with Mesh(("cta",), layout=(W,), names=("b",)) as m:
            xs = tf.reshard(x, (1, D @ m.b), "rmem")
            return tf.reshard(xs + xs, (1, D), "gmem")

    @func
    def entry(
        x: Tensor[(1, D), "f32"], w: ConstTensor[(1, D), "f32"]
    ) -> Tensor[(1, D), "f32"]:
        with Mesh(("cta",), layout=(W,), names=("b",)) as m:
            xs = tf.reshard(x, (1, D @ m.b), "rmem")
            ws = tf.reshard(w, (1, D @ m.b), "rmem")
            return tf.reshard(tf.mul(xs, ws), (1, D), "gmem")


@runtime.module(Small)
class SmallTwin:
    @runtime.func
    def leaf(self, x):
        return x + x

    @runtime.func
    def entry(self, x, w):
        return x * w
