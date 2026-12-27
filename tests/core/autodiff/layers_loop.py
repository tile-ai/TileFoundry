# RUN: tilefoundry autodiff %s:Layers --wrt x,wn0,norms,up,down --saved > %t.BUFFER6.table
# RUN: filecheck %s --input-file %t.BUFFER6.table --check-prefix=BUFFER6_VALUES --match-full-lines
# RUN: filecheck %s --input-file %t.BUFFER6.table --check-prefix=BUFFER6_RULES --match-full-lines

# BUFFER6_VALUES-NOT: {{.+}}
# BUFFER6_VALUES: saved shape bytes layout buffer from
# BUFFER6_VALUES: held 2688
# BUFFER6_VALUES-NEXT: parameters 3328
# BUFFER6_VALUES-NOT: {{.+}}

# BUFFER6_RULES-NOT: {{^(?P<saved>\S+)[ \t]+\([^\n)]*\)[ \t]+[0-9]+[ \t]+\S+[ \t]+(?!(?P=saved)(?:[ \t]|$))\S+[ \t]+[^\n]+$}}
# RUN: gradients %s:Layers --wrt x,wn0,norms,up,down --rtol 0.0001 --atol 1e-05 --details | filecheck %s --check-prefix=CASE20 --match-full-lines
# RUN: tilefoundry autodiff %s:Layers %t.case20.py --wrt x,wn0,norms,up,down
# RUN: roundtrip %t.case20.py:LayersForward
# RUN: roundtrip %t.case20.py:LayersBackward
# RUN: as_script %t.case20.py:LayersForward %t.case20.py:LayersBackward > %t.printed
# RUN: diff %t.case20.py %t.printed

# CASE20: saved keys = ["down", "h", "layer.saved[2]", "layer.saved[5]", "layer.saved[6]", "norms", "up", "v8", "v9", "wn0", "x", "x0"]
"""Three layers in a loop; the body calls a sibling layer with the weights the induction picks."""
from tilefoundry.dsl import *
from tilefoundry.target import cpu

L, T, C, F = 3, 4, 8, 16


@module(entry="forward", target=cpu.Target())
class Layers:
    @func
    def layer(h: Tensor[(T, C), "f32"], wn: Tensor[(C,), "f32"], w1: Tensor[(F, C), "f32"], w2: Tensor[(C, F), "f32"]):
        a = tf.matmul(tf.rms_norm(h, wn, eps=1e-6), w1, b_layout="NK")
        return h + tf.matmul(tf.silu(a), w2, b_layout="NK")

    @func
    def forward(x: Tensor[(T, C), "f32"], wn0: Tensor[(C,), "f32"], norms: Tensor[(L, C), "f32"],
                up: Tensor[(L, F, C), "f32"], down: Tensor[(L, C, F), "f32"]):
        x0 = tf.rms_norm(x, wn0, eps=1e-6)
        h = x0 * tf.exp(x0)
        for t in range(L):
            index = tf.reshape(t, new_shape=(1,))
            wn = tf.reshape(tf.index_select(norms, index, dim=0), new_shape=(C,))
            w1 = tf.reshape(tf.index_select(up, index, dim=0), new_shape=(F, C))
            w2 = tf.reshape(tf.index_select(down, index, dim=0), new_shape=(C, F))
            h = layer(h, wn, w1, w2)
        return h * h
