# RUN: tilefoundry autodiff %s:ChildCall %t.cli.py --wrt x,w1,w2 --recompute ChildCall.rest.1:h | filecheck %s --check-prefix=QUIET --allow-empty
# RUN: differentiate %s:ChildCall --wrt x,w1,w2 --recompute ChildCall.rest.1:h > %t.api.py
# RUN: diff %t.cli.py %t.api.py
# QUIET-NOT:{{.}}

# RUN: gradients %s:ChildCall --wrt x,w1,w2
# RUN: tilefoundry autodiff %s:ChildCall %t.case5.py --wrt x,w1,w2
# RUN: roundtrip %t.case5.py:ChildCallForward
# RUN: roundtrip %t.case5.py:ChildCallBackward
# RUN: as_script %t.case5.py:ChildCallForward %t.case5.py:ChildCallBackward > %t.printed
# RUN: diff %t.case5.py %t.printed
# RUN: gradients %s:ChildCall --wrt x,w1,w2 --recompute ChildCall.first:h,ChildCall.rest.1:h --details | filecheck %s --check-prefix=CASE6 --match-full-lines
# RUN: tilefoundry autodiff %s:ChildCall %t.case6.py --wrt x,w1,w2 --recompute ChildCall.first:h --recompute ChildCall.rest.1:h
# RUN: roundtrip %t.case6.py:ChildCallForward
# RUN: roundtrip %t.case6.py:ChildCallBackward
# RUN: as_script %t.case6.py:ChildCallForward %t.case6.py:ChildCallBackward > %t.printed
# RUN: diff %t.case6.py %t.printed
# RUN: gradients %s:ChildCall --wrt x,w1,w2 --recompute ChildCall.first --details | filecheck %s --check-prefix=CASE7 --match-full-lines
# RUN: tilefoundry autodiff %s:ChildCall %t.case7.py --wrt x,w1,w2 --recompute ChildCall.first
# RUN: roundtrip %t.case7.py:ChildCallForward
# RUN: roundtrip %t.case7.py:ChildCallBackward
# RUN: as_script %t.case7.py:ChildCallForward %t.case7.py:ChildCallBackward > %t.printed
# RUN: diff %t.case7.py %t.printed
# RUN: gradients %s:ChildCall --wrt x,w1,w2 --recompute ChildCall.rest.1:h --details | filecheck %s --check-prefix=CASE8 --match-full-lines
# RUN: tilefoundry autodiff %s:ChildCall %t.case8.py --wrt x,w1,w2 --recompute ChildCall.rest.1:h
# RUN: roundtrip %t.case8.py:ChildCallForward
# RUN: roundtrip %t.case8.py:ChildCallBackward
# RUN: as_script %t.case8.py:ChildCallForward %t.case8.py:ChildCallBackward > %t.printed
# RUN: diff %t.case8.py %t.printed
# RUN: gradients %s:ChildCall --wrt x,w1,w2 --recompute Layer,ChildCall.rest.0:None --details | filecheck %s --check-prefix=CASE9 --match-full-lines
# RUN: tilefoundry autodiff %s:ChildCall %t.case9.py --wrt x,w1,w2 --recompute Layer --recompute ChildCall.rest.0:None
# RUN: roundtrip %t.case9.py:ChildCallForward
# RUN: roundtrip %t.case9.py:ChildCallBackward
# RUN: as_script %t.case9.py:ChildCallForward %t.case9.py:ChildCallBackward > %t.printed
# RUN: diff %t.case9.py %t.printed
# RUN: not differentiate %s:ChildCall --wrt x --recompute ChildCall.nope.0 2>&1 | filecheck %s --check-prefix=REFUSED19
# RUN: not differentiate %s:ChildCall --wrt x --recompute ChildCall.rest.5 2>&1 | filecheck %s --check-prefix=REFUSED20
# RUN: not differentiate %s:ChildCall --wrt x --recompute ChildCall.rest 2>&1 | filecheck %s --check-prefix=REFUSED21
# RUN: not differentiate %s:ChildCall --wrt x --recompute ChildCall.first.0 2>&1 | filecheck %s --check-prefix=REFUSED22
# RUN: not differentiate %s:ChildCall --wrt x --recompute Layer:None 2>&1 | filecheck %s --check-prefix=REFUSED25
# RUN: not differentiate %s:ChildCall --wrt x --recompute ChildCall.rest.0:None,ChildCall.rest.0:h 2>&1 | filecheck %s --check-prefix=REFUSED26
# RUN: not differentiate %s:ChildCall --wrt x --recompute :h 2>&1 | filecheck %s --check-prefix=REFUSED27
# RUN: not differentiate %s:ChildCall --wrt x --recompute Layer.forward 2>&1 | filecheck %s --check-prefix=REFUSED28

# CASE6: saved keys = ["first.saved[0]", "rest.0.saved[0]", "rest.0.saved[1]", "rest.1.saved[0]", "w1", "w2", "x", "y", "z"]
# CASE6: slots keys = ["first", "rest"]
# CASE6: slots.first length = 1
# CASE6: slots.first[0] = "Layer_1Forward"
# CASE6: slots.rest length = 2
# CASE6: slots.rest[0] = "LayerForward"
# CASE6: slots.rest[1] = "Layer_1Forward"

# CASE7: saved keys = ["rest.0.saved[0]", "rest.0.saved[1]", "rest.1.saved[0]", "rest.1.saved[1]", "w1", "w2", "x", "y", "z"]
# CASE7: slots keys = ["first", "rest"]
# CASE7: slots.first length = 1
# CASE7: slots.first[0] = "Layer_1Forward"
# CASE7: slots.rest length = 2
# CASE7: slots.rest[0] = "LayerForward"
# CASE7: slots.rest[1] = "LayerForward"

# CASE8: saved keys = ["first.saved[0]", "first.saved[1]", "rest.0.saved[0]", "rest.0.saved[1]", "rest.1.saved[0]", "w1", "w2", "x", "y", "z"]
# CASE8: slots keys = ["first", "rest"]
# CASE8: slots.first length = 1
# CASE8: slots.first[0] = "LayerForward"
# CASE8: slots.rest length = 2
# CASE8: slots.rest[0] = "LayerForward"
# CASE8: slots.rest[1] = "Layer_1Forward"

# CASE9: saved keys = ["rest.0.saved[0]", "rest.0.saved[1]", "w1", "w2", "x", "y", "z"]
# CASE9: slots keys = ["first", "rest"]
# CASE9: slots.first length = 1
# CASE9: slots.first[0] = "LayerForward"
# CASE9: slots.rest length = 2
# CASE9: slots.rest[0] = "Layer_1Forward"
# CASE9: slots.rest[1] = "LayerForward"

# REFUSED19: {{^}}ValueError: {{.*}}child slot 'nope' does not exist

# REFUSED20: {{^}}ValueError: {{.*}}index 5 out of range for N=2

# REFUSED21: {{^}}ValueError: {{.*}}ModuleList slot 'rest' must be indexed before calling

# REFUSED22: {{^}}ValueError: {{.*}}single slot 'first' cannot be indexed

# REFUSED25: {{^}}ValueError: {{.*}}':None' names one element

# REFUSED26: {{^}}ValueError: {{.*}}':None' and another selector

# REFUSED27: {{^}}ValueError: {{.*}}an empty segment names nothing

# REFUSED28: {{^}}ValueError: {{.*}}name a variable after the function
"""A Module that calls the entry of a child slot and of an indexed child slot."""

from tilefoundry.dsl import *
from tilefoundry.target import cpu


@module(entry="forward")
class Layer:
    @func
    def forward(x: Tensor[(4, 3), "f32"], w: Tensor[(3, 3), "f32"]):
        h = tf.matmul(x, w)
        return h * tf.exp(-h)


@module(entry="forward", target=cpu.Target())
class ChildCall:
    first = Layer
    rest = ModuleList(Layer, 2)

    @func
    def forward(x: Tensor[(4, 3), "f32"], w1: Tensor[(3, 3), "f32"], w2: Tensor[(3, 3), "f32"]):
        y = first(x, w1)
        z = rest[0](y, w2)
        return rest[1](z, w1)
