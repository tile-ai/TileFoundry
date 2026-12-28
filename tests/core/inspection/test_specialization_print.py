"""Render a standalone HIR prototype when its variant has no authored name."""

from tilefoundry import inspection
from tilefoundry.dsl import DimVar, pattern
from tilefoundry.ir import core, expr, types


def test_prototype_prints_a_generated_variant_name():
    ty = types.TensorType.from_shape((DimVar("S", 1, 2),))
    x = expr.Var(type=ty, name="x")
    prototype = core.Function.from_parts(name="run", params=(x,), body=None, return_type=ty)
    prototype.add_variant(core.Function.from_parts(
        name="run", params=(x,), body=x, return_type=ty,
        specializations=(pattern.Range("S", 1, 2),),
    ))

    standalone = inspection.as_script(prototype)
    wrapped = inspection.as_script(prototype, module="Wrapped")

    assert "@func\ndef run(" in standalone
    assert "class Wrapped:" in wrapped
    for script in (standalone, wrapped):
        assert '@run.specialize(pattern.Range("S", 1, 2))' in script
        assert "def variant_S_1_2(" in script
        compile(script, "<specialization>", "exec")
