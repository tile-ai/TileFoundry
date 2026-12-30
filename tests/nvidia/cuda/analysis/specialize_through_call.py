# RUN: roundtrip %s:Direct.pick
# RUN: tilefoundry analyze %s:Direct.pick %t.analysis1.json --compute-cost --memory --roofline --performance --json --dim n=128
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:Direct.run %t.analysis2.json --compute-cost --memory --roofline --performance --json --dim n=128
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:ToCallee.pick %t.analysis3.json --compute-cost --memory --roofline --performance --json --dim n=128
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines
# RUN: tilefoundry analyze %s:ToCallee.run %t.analysis4.json --compute-cost --memory --roofline --performance --json --dim n=128
# RUN: json_facts %t.analysis4.json | filecheck %s --check-prefix=CASE3 --match-full-lines
# RUN: tilefoundry analyze %s:ToCallee.run --dim n=64 | filecheck %s --check-prefix=SMALL
# RUN: tilefoundry analyze %s:ToCallee.run --dim n=512 | filecheck %s --check-prefix=LARGE

# SMALL: = pick(x, k)
# SMALL: def pick(
# SMALL: [[PAIR:v[0-9]+]] = tf.add(xs, xs)
# SMALL-NEXT: = tf.reshard([[PAIR]],

# LARGE: = pick(x, k)
# LARGE: def pick(
# LARGE: [[PAIR:v[0-9]+]] = tf.add(xs, xs)
# LARGE-NEXT: [[TRIPLE:v[0-9]+]] = tf.add([[PAIR]], xs)
# LARGE-NEXT: = tf.reshard([[TRIPLE]],

# CASE0: $.functions[0].function_records.memory.peaks length = 2
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1024
# CASE0: $.functions[0].function_records.memory.peaks[1].memory_level = "smem"
# CASE0: $.functions[0].function_records.memory.peaks[1].peak_bytes = 128

# CASE1: $.functions[0].function_records.memory.peaks length = 2
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1024
# CASE1: $.functions[0].function_records.memory.peaks[1].memory_level = "smem"
# CASE1: $.functions[0].function_records.memory.peaks[1].peak_bytes = 128

# CASE2: $.functions[0].function_records.memory.peaks length = 2
# CASE2: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1024
# CASE2: $.functions[0].function_records.memory.peaks[1].memory_level = "smem"
# CASE2: $.functions[0].function_records.memory.peaks[1].peak_bytes = 128

# CASE3: $.functions[0].function_records.memory.peaks length = 2
# CASE3: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE3: $.functions[0].function_records.memory.peaks[0].peak_bytes = 1024
# CASE3: $.functions[0].function_records.memory.peaks[1].memory_level = "smem"
# CASE3: $.functions[0].function_records.memory.peaks[1].peak_bytes = 128

"""A dispatch on a callee: check and analyze both select its implementation."""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

D, W, BOUND = 64, 4, 128
N_MAX = 1023
N = DimVar("n", 1, N_MAX)
_CUDA = cuda.Target("nvidia.h200_sxm")
_CTA = Topology("cta", W)


@module(entry="run", target=_CUDA, topologies=(_CTA,))
class ToCallee:
    """The dispatch is on a callee; the entry calls the prototype."""

    @func
    def pick(x: Tensor[(1, D), "f32"], k: Tensor[(1, N), "f32"]) -> Tensor[(1, D), "f32"]:
        pass

    @pick.specialize(pattern.Range("n", 1, BOUND - 1))
    def pick_small(x: Tensor[(1, D), "f32"], k: Tensor[(1, N), "f32"]) -> Tensor[(1, D), "f32"]:
        with Mesh(("cta",), layout=(W,), names=("w",)) as m:
            xs = tf.reshard(x, (1, D @ m.w), "smem")
            return tf.reshard(xs + xs, (1, D), "gmem")

    @pick.specialize(pattern.Range("n", BOUND, N_MAX))
    def pick_big(x: Tensor[(1, D), "f32"], k: Tensor[(1, N), "f32"]) -> Tensor[(1, D), "f32"]:
        with Mesh(("cta",), layout=(W,), names=("w",)) as m:
            xs = tf.reshard(x, (1, D @ m.w), "smem")
            return tf.reshard(xs + xs + xs, (1, D), "gmem")

    @func
    def run(x: Tensor[(1, D), "f32"], k: Tensor[(1, N), "f32"]) -> Tensor[(1, D), "f32"]:
        return pick(x, k)


@module(entry="run", target=_CUDA, topologies=(_CTA,))
class Direct:
    """The entry calls one variant body directly."""

    @func
    def pick(x: Tensor[(1, D), "f32"], k: Tensor[(1, N), "f32"]) -> Tensor[(1, D), "f32"]:
        pass

    @pick.specialize(pattern.Range("n", 1, BOUND - 1))
    def pick_small(x: Tensor[(1, D), "f32"], k: Tensor[(1, N), "f32"]) -> Tensor[(1, D), "f32"]:
        with Mesh(("cta",), layout=(W,), names=("w",)) as m:
            xs = tf.reshard(x, (1, D @ m.w), "smem")
            return tf.reshard(xs + xs, (1, D), "gmem")

    @pick.specialize(pattern.Range("n", BOUND, N_MAX))
    def pick_big(x: Tensor[(1, D), "f32"], k: Tensor[(1, N), "f32"]) -> Tensor[(1, D), "f32"]:
        with Mesh(("cta",), layout=(W,), names=("w",)) as m:
            xs = tf.reshard(x, (1, D @ m.w), "smem")
            return tf.reshard(xs + xs + xs, (1, D), "gmem")

    @func
    def run(x: Tensor[(1, D), "f32"], k: Tensor[(1, N), "f32"]) -> Tensor[(1, D), "f32"]:
        return pick_big(x, k)
