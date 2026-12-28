# RUN: roundtrip %s:static_online_attend > %t.py
# RUN: filecheck %s --input-file %t.py --check-prefix=LOOP --strict-whitespace
# RUN: filecheck %s --input-file %t.py --check-prefix=CARRY --strict-whitespace

# LOOP-NOT:{{^ +for }}
# LOOP:target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 132),))
# LOOP-NOT:{{^ +for }}
# LOOP:for {{[a-z_][a-z_0-9]*}} in range(4096):{{$}}
# LOOP-NOT:{{^ +for }}
# LOOP-NOT:{{^ {16}(?![lmo] = )[a-z_][a-z_0-9]* = [a-z_][a-z_0-9]*$}}

# CARRY-DAG:{{^ {16}(?=[lmo])}}l = {{[a-z_][a-z_0-9]*$}}
# CARRY-DAG:{{^ {16}(?=[lmo])}}m = {{[a-z_][a-z_0-9]*$}}
# CARRY-DAG:{{^ {16}(?=[lmo])}}o = {{[a-z_][a-z_0-9]*$}}

from tests.nvidia.cuda.ir.core.Inputs.gqa_static import static_online_attend as static_online_attend
