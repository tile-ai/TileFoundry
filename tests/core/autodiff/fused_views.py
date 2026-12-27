# RUN: tilefoundry autodiff %s:Fused --wrt w --saved > %t.BUFFER0.table
# RUN: filecheck %s --input-file %t.BUFFER0.table --check-prefix=BUFFER0_VALUES --match-full-lines
# RUN: filecheck %s --input-file %t.BUFFER0.table --check-prefix=BUFFER0_RULES --match-full-lines
# RUN: tilefoundry autodiff %s:Fused --wrt w --recompute Fused:k --saved > %t.BUFFER1.table
# RUN: filecheck %s --input-file %t.BUFFER1.table --check-prefix=BUFFER1_VALUES --match-full-lines
# RUN: filecheck %s --input-file %t.BUFFER1.table --check-prefix=BUFFER1_RULES --match-full-lines
# RUN: tilefoundry autodiff %s:Fused --wrt w --recompute Fused:q --recompute Fused:k --recompute Fused:v --saved > %t.BUFFER2.table
# RUN: filecheck %s --input-file %t.BUFFER2.table --check-prefix=BUFFER2_VALUES --match-full-lines
# RUN: filecheck %s --input-file %t.BUFFER2.table --check-prefix=BUFFER2_RULES --match-full-lines
# RUN: tilefoundry autodiff %s:Fused --wrt w --recompute Fused:qk --saved > %t.BUFFER3.table
# RUN: filecheck %s --input-file %t.BUFFER3.table --check-prefix=BUFFER3_VALUES --match-full-lines
# RUN: filecheck %s --input-file %t.BUFFER3.table --check-prefix=BUFFER3_RULES --match-full-lines

# BUFFER0_VALUES-NOT: {{.+}}
# BUFFER0_VALUES: saved shape bytes layout buffer from
# BUFFER0_VALUES-DAG: {{k[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER0_VALUES-DAG: {{q[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER0_VALUES-DAG: {{qk[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER0_VALUES-DAG: {{v[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER0_VALUES: held 2048
# BUFFER0_VALUES-NEXT: parameters 512
# BUFFER0_VALUES-NOT: {{.+}}

# BUFFER0_RULES-NOT: {{^(?!(?:k|q|qk|v)[ \t])\S+[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+$}}
# BUFFER0_RULES-NOT: {{^(?!(?:k|q|v)[ \t])(?P<saved>\S+)[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!(?P=saved)(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# BUFFER0_RULES-NOT: {{^k[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!qkv(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# BUFFER0_RULES-NOT: {{^q[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!qkv(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# BUFFER0_RULES-NOT: {{^v[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!qkv(?:[ \t]|$))\S+[ \t]+[^\n]+$}}

# BUFFER1_VALUES-NOT: {{.+}}
# BUFFER1_VALUES: saved shape bytes layout buffer from
# BUFFER1_VALUES-DAG: {{q[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER1_VALUES-DAG: {{qk[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER1_VALUES-DAG: {{qkv[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER1_VALUES-DAG: {{v[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER1_VALUES: held 2048
# BUFFER1_VALUES-NEXT: parameters 512
# BUFFER1_VALUES-NOT: {{.+}}

# BUFFER1_RULES-NOT: {{^(?!(?:q|qk|qkv|v)[ \t])\S+[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+$}}
# BUFFER1_RULES-NOT: {{^(?!(?:q|v)[ \t])(?P<saved>\S+)[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!(?P=saved)(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# BUFFER1_RULES-NOT: {{^q[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!qkv(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# BUFFER1_RULES-NOT: {{^v[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!qkv(?:[ \t]|$))\S+[ \t]+[^\n]+$}}

# BUFFER2_VALUES-NOT: {{.+}}
# BUFFER2_VALUES: saved shape bytes layout buffer from
# BUFFER2_VALUES-DAG: {{qk[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER2_VALUES-DAG: {{qkv[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER2_VALUES: held 2048
# BUFFER2_VALUES-NEXT: parameters 512
# BUFFER2_VALUES-NOT: {{.+}}

# BUFFER2_RULES-NOT: {{^(?!(?:qk|qkv)[ \t])\S+[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+$}}
# BUFFER2_RULES-NOT: {{^(?P<saved>\S+)[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!(?P=saved)(?:[ \t]|$))\S+[ \t]+[^\n]+$}}

# BUFFER3_VALUES-NOT: {{.+}}
# BUFFER3_VALUES: saved shape bytes layout buffer from
# BUFFER3_VALUES-DAG: {{k[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER3_VALUES-DAG: {{q[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER3_VALUES-DAG: {{v[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+}}
# BUFFER3_VALUES: held 1536
# BUFFER3_VALUES-NEXT: parameters 512
# BUFFER3_VALUES-NOT: {{.+}}

# BUFFER3_RULES-NOT: {{^(?!(?:k|q|v)[ \t])\S+[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+\S+[ \t]+(?![ \t]*parameter$)[^\n]+$}}
# BUFFER3_RULES-NOT: {{^(?!(?:k|q|v)[ \t])(?P<saved>\S+)[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!(?P=saved)(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# BUFFER3_RULES-NOT: {{^k[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!qkv(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# BUFFER3_RULES-NOT: {{^q[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!qkv(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# BUFFER3_RULES-NOT: {{^v[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!qkv(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# RUN: gradients %s:Fused --wrt x,w
# RUN: tilefoundry autodiff %s:Fused %t.case14.py --wrt x,w
# RUN: roundtrip %t.case14.py:FusedForward
# RUN: roundtrip %t.case14.py:FusedBackward
# RUN: as_script %t.case14.py:FusedForward %t.case14.py:FusedBackward > %t.printed
# RUN: diff %t.case14.py %t.printed

"""q, k and v are slices of one fused projection: a saved slice keeps the whole projection."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward", target=cpu.Target())
class Fused:
    @func
    def forward(x: Tensor[(8, 16), "f32"], w: Tensor[(16, 48), "f32"]):
        qkv = tf.matmul(x, w)
        q = tf.slice(qkv, (0, 0), sizes=(8, 16), strides=(1, 1))
        k = tf.slice(qkv, (0, 16), sizes=(8, 16), strides=(1, 1))
        v = tf.slice(qkv, (0, 32), sizes=(8, 16), strides=(1, 1))
        qk = q * k
        return qk * v
