# RUN: roundtrip %s:Root | filecheck %s --check-prefix=INDEXED
# RUN: not as_script %s:DynamicLaunch 2>&1 | filecheck %s --check-prefix=DYNAMIC_LAUNCH
# RUN: not as_script %s:LaunchPastEnd 2>&1 | filecheck %s --check-prefix=LAUNCH_PAST_END
# RUN: not as_script %s:LaunchMissing 2>&1 | filecheck %s --check-prefix=LAUNCH_MISSING
# RUN: not as_script %s:LaunchBareSlot 2>&1 | filecheck %s --check-prefix=LAUNCH_BARE_SLOT

# INDEXED: launch(layers[0].run, x
# INDEXED: launch(layers[1].run, x
# DYNAMIC_LAUNCH: ParseError: {{.*}}a launch index must be a constant
# LAUNCH_PAST_END: ParseError: {{.*}}{{'layers\.2\.run'.*index 2 out of range for N=2}}
# LAUNCH_MISSING: ParseError: {{.*}}{{'layers\.0\.step' must resolve to exactly one function}}
# LAUNCH_BARE_SLOT: ParseError: {{.*}}'layers': name the function to call

"""Host launches of two instance definitions chosen by constant index."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu
from tilefoundry_nvidia import cuda

CUDA = cuda.Target("nvidia.h200_sxm")


@module(entry="run", topologies=(Topology("thread", 32),))
class Scale:
    @prim_func(target=CUDA)
    def run(x: Tensor[(8,), "f32"]):
        pass


@module(entry="run", topologies=(Topology("thread", 64),))
class Shift:
    @prim_func(target=CUDA)
    def run(x: Tensor[(8,), "f32"]):
        pass


@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class Root:
    layers = ModuleList((Scale, Shift))

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(8,), "f32"]):
        launch(layers[0].run, x, grid=(1, 1, 1), block=(32, 1, 1))
        launch(layers[1].run, x, grid=(1, 1, 1), block=(64, 1, 1))


@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class DynamicLaunch:
    layers = ModuleList((Scale, Shift))

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(8,), "f32"], i: Tensor[(), "i32"]):
        launch(layers[i].run, x, grid=(1, 1, 1), block=(32, 1, 1))
        launch(layers[1].run, x, grid=(1, 1, 1), block=(64, 1, 1))



@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class LaunchPastEnd:
    layers = ModuleList((Scale, Shift))

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(8,), "f32"]):
        launch(layers[2].run, x, grid=(1, 1, 1), block=(32, 1, 1))
        launch(layers[1].run, x, grid=(1, 1, 1), block=(64, 1, 1))



@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class LaunchMissing:
    layers = ModuleList((Scale, Shift))

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(8,), "f32"]):
        launch(layers[0].step, x, grid=(1, 1, 1), block=(32, 1, 1))
        launch(layers[1].run, x, grid=(1, 1, 1), block=(64, 1, 1))



@module(entry="host", target=CUDA, topologies=(Topology("thread", 32),))
class LaunchBareSlot:
    layers = ModuleList((Scale, Shift))

    @prim_func(target=cpu.Target())
    def host(x: Tensor[(8,), "f32"]):
        launch(layers, x, grid=(1, 1, 1), block=(32, 1, 1))
        launch(layers[1].run, x, grid=(1, 1, 1), block=(64, 1, 1))
