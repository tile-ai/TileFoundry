# RUN: analyze %s:Training.release_step --cli-source %s:Training.release_step | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: analyze %s:Training.retain_step --cli-source %s:Training.retain_step | filecheck %s --check-prefix=CASE1 --match-full-lines

# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0: allocation_over_bound = []
# CASE0-NOT: allocation_over_bound{{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE0: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1348
# CASE0-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE0-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE0-NOT: functions[0].function_records.memory.peaks{{.*}}

# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1: allocation_over_bound = []
# CASE1-NOT: allocation_over_bound{{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}
# CASE1: functions[0].function_records.memory.peaks[0].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].peak_bytes = 1348
# CASE1-NEXT: functions[0].function_records.memory.peaks[0].persistent_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].capacity_bytes = {{.*}}
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].peak_bytes = 0
# CASE1-NEXT: functions[0].function_records.memory.peaks[1].persistent_bytes = {{.*}}
# CASE1-NOT: functions[0].function_records.memory.peaks{{.*}}

"""Two-layer FSDP training on two cards, with release and retain entry points."""

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

participants = 2
target = cuda.Target("nvidia.h200_sxm", device_count=participants)
gpu = Topology("gpu", participants)
local_scale = 2.0 / ((8 // participants) * 4)
inverse_participants = 1.0 / participants

@module(entry="release_step", target=target, topologies=(gpu, Topology("cta", 1)))
class Training:
    mesh = Mesh(("gpu",), (participants,), names=("dp",))

    @func
    def forward1(x: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)], w: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)]):
        full = tf.reshard(w, layout=(8, 8), storage="gmem")
        h = tf.relu(tf.matmul(x, full))
        return h

    @func
    def forward2(h: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)], w: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)]):
        full = tf.reshard(w, layout=(8, 4), storage="gmem")
        return tf.matmul(h, full)

    @func
    def retain1(x: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)], w: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)]):
        full = tf.reshard(w, layout=(8, 8), storage="gmem")
        h = tf.relu(tf.matmul(x, full))
        return h, full

    @func
    def retain2(h: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)], w: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)]):
        full = tf.reshard(w, layout=(8, 4), storage="gmem")
        return tf.matmul(h, full), full

    @func
    def backward2(
        h: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        dy: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
        full: Tensor[(8, 4), "f32", (8, 4)],
    ):
        dh = tf.matmul(dy, full, b_layout="NK")
        partial = tf.matmul(h, dy, a_layout="KM")
        gradient = tf.reshard(partial, layout=(8 @ mesh.dp, 4), storage="gmem")
        return dh, gradient * inverse_participants

    @func
    def backward1(
        x: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        h: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        dh: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        full: Tensor[(8, 8), "f32", (8, 8)],
    ):
        dz = tf.where(h > 0.0, dh, 0.0)
        dx = tf.matmul(dz, full, b_layout="NK")
        partial = tf.matmul(x, dz, a_layout="KM")
        gradient = tf.reshard(partial, layout=(8 @ mesh.dp, 8), storage="gmem")
        return dx, gradient * inverse_participants

    @func
    def regather2(
        h: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        dy: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
        w: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
    ):
        full = tf.reshard(w, layout=(8, 4), storage="gmem")
        return backward2(h, dy, full)

    @func
    def regather1(
        x: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        h: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        dh: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        w: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
    ):
        full = tf.reshard(w, layout=(8, 8), storage="gmem")
        return backward1(x, h, dh, full)

    @func
    def finish(
        y: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
        target_value: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
        dx: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        g1: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        g2: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
        w1: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        w2: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
        v1: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        v2: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
    ):
        error = y - target_value
        squared_sum = tf.reduce(error * error, axes=(0, 1), kind=ReduceKind.SUM, keepdim=False)
        loss = tf.reshard(squared_sum, (), "gmem") / 32.0
        next_v1 = 0.9 * v1 + g1
        next_v2 = 0.9 * v2 + g2
        next_w1 = w1 - 0.01 * next_v1
        next_w2 = w2 - 0.01 * next_v2
        return y, loss, dx, g1, g2, next_w1, next_w2, next_v1, next_v2

    @func
    def release_step(
        x: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        target_value: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
        w1: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        w2: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
        v1: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        v2: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
    ):
        with Mesh(("gpu",), layout=(participants,), names=("dp",)) as _dp:
            h = forward1(x, w1)
            y = forward2(h, w2)
            dy = (y - target_value) * local_scale
            dh, g2 = regather2(h, dy, w2)
            dx, g1 = regather1(x, h, dh, w1)
            return finish(y, target_value, dx, g1, g2, w1, w2, v1, v2)

    @func
    def retain_step(
        x: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        target_value: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
        w1: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        w2: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
        v1: Tensor[(8, 8), "f32", (8 @ mesh.dp, 8)],
        v2: Tensor[(8, 4), "f32", (8 @ mesh.dp, 4)],
    ):
        with Mesh(("gpu",), layout=(participants,), names=("dp",)) as _dp:
            h, full1 = retain1(x, w1)
            y, full2 = retain2(h, w2)
            dy = (y - target_value) * local_scale
            dh, g2 = backward2(h, dy, full2)
            dx, g1 = backward1(x, h, dh, full1)
            return finish(y, target_value, dx, g1, g2, w1, w2, v1, v2)
