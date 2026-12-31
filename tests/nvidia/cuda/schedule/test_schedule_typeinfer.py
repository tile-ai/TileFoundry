"""The registered operand declarations state structural patterns."""

import pytest

from tilefoundry import inspection
from tilefoundry.interfaces import schedule, typeinfer
from tilefoundry.ir import expr, tir, types
from tilefoundry.ir.hir import tensor


def test_parameter_pattern_states_structure() -> None:
    declarations = {schema.op_class for schema in expr.iter_schemas() if schema.op_class is not None}
    for schema in expr.iter_schemas():
        if schema.op_class is None:
            continue
        stated = vars(schema.op_class).get("capability")
        capabilities = (stated,) if isinstance(stated, expr.OpCapability) else stated or ()
        declarations.update(
            capability.declaration
            for capability in capabilities
            if capability.declaration is not None
        )
    printer = inspection.PatternPrinter()
    for declaration in declarations:
        parameters = tuple(getattr(declaration, "parameters", ())) or expr.collect_param_defs(
            declaration
        )
        for parameter in parameters:
            if parameter.pattern is not None:
                assert printer.written(parameter.pattern, parameter.name) != parameter.name, (
                    f"{declaration.__name__}.{parameter.name} puts a predicate in its "
                    "structural pattern slot"
                )


def test_arange_candidates_refuse_symbolic_start() -> None:
    type_ = types.TensorType((8,), expr.DType.i32, types.Layout((8,), (1,)), expr.StorageKind.RMEM)
    call = expr.Call(target=tensor.Arange(type=type_, start=expr.DimVar("start", 0, 8)), args=(), type=type_)
    with pytest.raises(typeinfer.RefusalError, match="start must be a static integer"):
        schedule.candidate_operands(call, tir.arange.Arange)
