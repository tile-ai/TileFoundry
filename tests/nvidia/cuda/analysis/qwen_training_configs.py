# RUN: as_script %s:TrainingConfigs | filecheck %s

# CHECK: class TrainingConfigs:
# CHECK-NEXT: cp = Step_cp_none
# CHECK-NEXT: cp_ep = Step_cp_ep_none
# CHECK-NEXT: ep = Step_ep_none
# CHECK-NEXT: cp_hsdp = Step_cp_hsdp_none
# CHECK-NEXT: ep_hsdp = Step_ep_hsdp_none

"""Each supported partition can produce a training step with local callees."""

from tests.nvidia.cuda.analysis.Inputs.cp_attention import SIZE
from tests.nvidia.cuda.analysis.Inputs.qwen3_training.configs import CONFIGS
from tests.nvidia.cuda.analysis.Inputs.qwen3_training.step import build_step
from tilefoundry.dsl import *


@module
class TrainingConfigs:
    cp = build_step(CONFIGS["cp"], SIZE)
    cp_ep = build_step(CONFIGS["cp_ep"], SIZE)
    ep = build_step(CONFIGS["ep"], SIZE)
    cp_hsdp = build_step(CONFIGS["cp_hsdp"], SIZE)
    ep_hsdp = build_step(CONFIGS["ep_hsdp"], SIZE)
