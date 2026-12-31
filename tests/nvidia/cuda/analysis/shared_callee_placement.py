# RUN: roundtrip %s:SharedPressure
# RUN: tilefoundry analyze %s:SharedPressure %t.p.json --memory --json
# RUN: json_facts %t.p.json | filecheck %s --check-prefix=PRESSURE --match-full-lines
# RUN: tilefoundry analyze %s:SharedAliases %t.a.json --memory --json
# RUN: json_facts %t.a.json | filecheck %s --check-prefix=ALIASES --match-full-lines

# PRESSURE: $.functions length = 2
# PRESSURE: $.functions[0].calls[0].callee_ref = "helper"
# PRESSURE: $.functions[0].calls[2].callee_ref = "helper"
# PRESSURE: $.functions[1].calls[1].memory.offsets length = 1
# PRESSURE: $.functions[1].function = "SharedPressure.helper"
# ALIASES: $.functions length = 2
# ALIASES: $.functions[0].calls[0].callee_ref = "helper"
# ALIASES: $.functions[0].calls[1].callee_ref = "helper"
# ALIASES: $.functions[1].calls[0].memory.offsets length = 1
# ALIASES: $.functions[1].calls[0].value = "held:{{[0-9]+}}"
# ALIASES: $.functions[1].calls[1].memory.offsets length = 1
# ALIASES: $.functions[1].calls[1].value = "update:{{[0-9]+}}"
# ALIASES: $.functions[1].function = "SharedAliases.helper"

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

_TOPOLOGIES = (Topology("cta", 1), Topology("thread", 32))


@module(entry="root", target=cuda.Target("nvidia.h200_sxm"), topologies=_TOPOLOGIES)
class SharedPressure:
    @func
    def helper(x: Tensor[(32,), "f32"], w: ConstTensor[(32,), "f32"]):
        return tf.reshard(x, (32,), "smem") * tf.reshard(w, (32,), "smem")

    @func
    def root(x: Tensor[(32,), "f32"], w: ConstTensor[(32,), "f32"]):
        with Mesh(("cta", "thread"), layout=(1, 32), names=("block", "lane")):
            first = helper(x, w)
            second = helper(x, w)
            return tf.reshard(tf.reshard(first, (32,), "smem") + tf.reshard(second, (32,), "smem"), (32,), "gmem")


@module(entry="root", target=cuda.Target("nvidia.h200_sxm"), topologies=_TOPOLOGIES)
class SharedAliases:
    @func
    def helper(x: Tensor[(32,), "f32"], y: Tensor[(16,), "f32"], offset: Tensor[(), "i64", "umat"]):
        held = tf.reshard(x, (32,), "smem")
        update = tf.reshard(y, (16,), "smem")
        updated = tf.insert_slice(held, update, (offset,))
        return tf.reshard(updated + updated, (32,), "gmem")

    @func
    def root(x: Tensor[(32,), "f32"], y: Tensor[(16,), "f32"]):
        with Mesh(("cta", "thread"), layout=(1, 32), names=("block", "lane")):
            return helper(x, y, 1), helper(x, y, 2)
