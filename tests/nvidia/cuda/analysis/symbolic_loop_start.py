# RUN: roundtrip %s:SymbolicStart
# RUN: not tilefoundry analyze %s:SymbolicStart 2>&1 | filecheck %s --check-prefix=UNBOUND
# RUN: tilefoundry analyze %s:SymbolicStart --dim chunks=8 | filecheck %s --check-prefix=BOUND

# UNBOUND: chunks is declared as [1, 32]; bind it with --dim chunks=EXTENT
# BOUND: for n in range(2, 4, 1):

from tests.nvidia.cuda.analysis.Inputs.symbolic_loop_start import SymbolicStart as SymbolicStart
