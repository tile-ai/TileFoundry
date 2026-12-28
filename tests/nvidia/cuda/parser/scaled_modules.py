# RUN: roundtrip %s:PairedScaledParent | filecheck %s --check-prefix=PAIRED
# RUN: roundtrip %s:StackedScaledParent | filecheck %s --check-prefix=STACKED

# PAIRED: left = [[CHILD:[a-zA-Z_][a-zA-Z0-9_]*]]
# PAIRED: right = [[CHILD]]
# PAIRED: left([[INPUT:[a-zA-Z_][a-zA-Z0-9_]*]])
# PAIRED: right([[INPUT]])
# STACKED: layers = ModuleList({{.*}}, 3)
# STACKED: layers[{{[a-zA-Z_][a-zA-Z0-9_]*}}](x)

from tests.nvidia.cuda.parser.Inputs.scaled_modules import PairedScaledParent as PairedScaledParent
from tests.nvidia.cuda.parser.Inputs.scaled_modules import (
    StackedScaledParent as StackedScaledParent,
)
