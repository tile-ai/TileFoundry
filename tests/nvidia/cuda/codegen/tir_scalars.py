# RUN: roundtrip %s:ConstantBounds
# RUN: execute %s:ConstantBounds %s:BoundRounds --writes out
# RUN: emit %s:Scalars | filecheck %s
# RUN: not emit %s:PastI64 2>&1 | filecheck %s --check-prefix=PAST
# PAST: ValueError: integer constant 9223372036854775808 is past the i64 a dimension is

# CHECK: for (int [[I:i_[0-9]+]] = 0; [[I]] < x_shape_0; [[I]] += 128) {
# CHECK: for (int64_t [[A:a_[0-9]+]] = 0; [[A]] < tilefoundry::floor_div(static_cast<int64_t>(back_{{[0-9]+}}), 2);
# CHECK: for (int [[C:c_[0-9]+]] = 0; [[C]] < (n_{{[0-9]+}} / 2);
# CHECK: for (int64_t [[D:d_[0-9]+]] = 0; [[D]] < y_shape_0; [[D]] += 1) {
# CHECK: auto [[M:mixed_[0-9]+]] = cute::make_tuple(1, 2.5);
# CHECK: auto first_{{[0-9]+}} = cute::get<0>([[M]]);
# CHECK: auto [[PAIR:pair_[0-9]+]] = cute::array<decltype(1), 2>{1, 2};
# CHECK: auto head_{{[0-9]+}} = cute::get<0>([[PAIR]]);
# CHECK: auto least_{{[0-9]+}} = cute::array<decltype((-9223372036854775807LL - 1)), 2>{(-9223372036854775807LL - 1), 1};
# CHECK: tilefoundry::ops::elementwise(held_{{[0-9]+}}, []() { return (-9223372036854775807LL - 1); });

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

_CUDA = cuda.Target("nvidia.h200_sxm")
_S = DimVar("S", 1, 255)
_K = DimVar("K", 1, 2**31)


@module(entry="host", target=_CUDA)
class Scalars:
    @prim_func(target=_CUDA, output_count=0)
    def device(x: Tensor[(_S,), "f32"], y: Tensor[(_K,), "f32"]):
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as thread:
            unit = thread.lane
            for i in range(0, shape_of(x, axis=0), 128):
                pass
            for j in range(unit * 32, unit * 32 + 32):
                pass
            back = unit - 1
            for a in range(0, back // 2):
                pass
            for n in range(16):
                for c in range(0, n // 2):
                    pass
            for d in range(0, shape_of(y, axis=0)):
                pass
            mixed = (1, 2.5)
            first = mixed[0]
            pair = (1, 2)
            head = pair[0]
            least = (-9223372036854775808, 1)
            held = T.alloc_tensor(tensor_type=Tensor[(), "i64", "rmem"])
            T.fill(held, -9223372036854775808)

    @prim_func(target=cpu.Target(), output_count=0)
    def host(x: Tensor[(_S,), "f32"], y: Tensor[(_K,), "f32"]):
        launch(device, x, y, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=_CUDA)
class PastI64:
    @prim_func(target=_CUDA, output_count=0)
    def device():
        with Mesh((Topology("thread", 32),), layout=(32,), names=("lane",)) as _thread:
            big = (9223372036854775808, 1)

    @prim_func(target=cpu.Target(), output_count=0)
    def host():
        launch(device, grid=(1, 1, 1), block=(32, 1, 1))


@module(entry="host", target=_CUDA)
class ConstantBounds:
    @prim_func(target=_CUDA)
    def kernel(out: Tensor[(3,), "i64"]):
        with Mesh((Topology("thread", 1),), layout=(1,), names=("lane",)) as _thread:
            count = T.alloc_tensor(tensor_type=Tensor[(), "i64", "rmem"])
            one = T.alloc_tensor(tensor_type=Tensor[(), "i64", "rmem"])
            T.fill(one, 1)
            T.fill(count, 0)
            for i in range(2147483638, 2147483647, 4):
                T.binary(count, one, count, kind=BinaryKind.ADD)
            first = T.tensor_view(T.ptr_of(out[0:1]), layout=(), shape=())
            T.copy(count, first)
            T.fill(count, 0)
            for j in range(9223372036854775798, 9223372036854775807, 4):
                T.binary(count, one, count, kind=BinaryKind.ADD)
            second = T.tensor_view(T.ptr_of(out[1:2]), layout=(), shape=())
            T.copy(count, second)
            T.fill(count, 0)
            for k in range(0, -9223372036854775808):
                T.binary(count, one, count, kind=BinaryKind.ADD)
            third = T.tensor_view(T.ptr_of(out[2:3]), layout=(), shape=())
            T.copy(count, third)

    @prim_func(target=cpu.Target())
    def host(out: Tensor[(3,), "i64"]):
        launch(kernel, out, grid=(1, 1, 1), block=(1, 1, 1))


@module(entry="run", target=cpu.Target())
class BoundRounds:
    @func
    def run():
        three = tf.full_like(tf.zeros(Tensor[(2,), "i64"]), value=3)
        return tf.concat((three, tf.zeros(Tensor[(1,), "i64"])), axis=0)
