# RUN: roundtrip %s:TwoUnitSetsFull | filecheck %s
# CHECK: v0 = tf.reshard(x, layout=ShardLayout(
# CHECK-NEXT: layout=Layout((1, 16), (0, 1)),
# CHECK-NEXT: attrs=(S(0), S(1)),
# CHECK-NEXT: mesh=cta[:, 16:],

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="run", target=cpu.Target(), topologies=(Topology("cta", 1), Topology("thread", 32)))
class TwoUnitSetsFull:
    both = Mesh((Topology("cta", 1), Topology("thread", 32)), layout=(1, 32), names=("block", "thread"))

    @func
    def run(x: Tensor[(1, 16), "f32"]):
        with Mesh(("cta",), layout=(1,), names=("block",)):
            with Mesh(("thread",), layout=(32,), names=("thread",)) as t:
                with t[16:32] as s:
                    return tf.reshard(
                        x, ShardLayout(layout=Layout((1, 16), (16, 1)), attrs=(S(0), S(1)), mesh=both[0, 16:32]), "gmem"
                    )
