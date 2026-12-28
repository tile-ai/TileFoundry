"""Shared scheduling assertions and unit-test program builders."""

from __future__ import annotations

from dataclasses import replace

import torch

from tilefoundry.interfaces import evaluator
from tilefoundry.ir import core, expr, hir, pattern, tir, types
from tilefoundry.ir.hir import tensor
from tilefoundry.ir.tir import memory


class _RetainedStatements(core.StmtVisitor[None]):
    def __init__(self):
        self.calls = []
        self.loops = []
        self.operations = []
        self.statements = []
        self.bindings = {}

    def visit_LetStmt(self, stmt, ctx=None):
        self.bindings[id(stmt.var)] = stmt.value

    def visit_Allocate(self, stmt, ctx=None):
        self.bindings[id(stmt.var)] = stmt

    def storage(self, value):
        if isinstance(value, expr.Var) and id(value) in self.bindings:
            return self.storage(self.bindings[id(value)])
        if isinstance(value, expr.Call) and isinstance(value.target, (memory.TensorView, memory.PtrOf, tensor.Slice)):
            return self.storage(value.args[0])
        return value

    def visit_For(self, stmt, ctx=None):
        self.loops.append(stmt)
        self.visit(stmt.body)

    def visit_Evaluate(self, stmt, ctx=None):
        self.operations.append(stmt.callable)
        self.statements.append(stmt)
        if isinstance(stmt.callable, core.FunctionRef):
            self.calls.append(stmt)


def _copy_schedule_call(
    *, repeat=None, order=None, storage: expr.StorageKind = expr.StorageKind.GMEM
) -> expr.Call:
    layout = types.Layout((4,), (1,))
    type_ = types.TensorType((4,), expr.DType.bf16, layout, storage)
    return expr.Call(
        target=hir.schedule.ScheduleOp(
            op=tir.async_copy.CopyAsync(),
            repeat=repeat,
            order=order,
        ),
        args=(
            expr.Var(name="src", type=type_),
            expr.Call(
                tensor.Empty(type=replace(type_, storage=expr.StorageKind.SMEM)),
                (),
                type=replace(type_, storage=expr.StorageKind.SMEM),
            ),
        ),
        type=type_,
    )


def _evaluate_call(
    op: expr.Op,
    typed_inputs: tuple[tuple[types.TensorType, torch.Tensor], ...],
    result_type: types.TensorType,
) -> torch.Tensor:
    params = tuple(
        expr.Var(name=f"arg{index}", type=type_) for index, (type_, _data) in enumerate(typed_inputs)
    )
    call = expr.Call(target=op, args=params, type=result_type)
    function = core.Function.from_parts(
        name="schedule_value",
        params=params,
        body=call,
        return_type=result_type,
    )
    return evaluator.evaluate(function, *(data for _type, data in typed_inputs))


@expr.register_op(dialect="T", category="schedule", name="unstated_instruction")
class _UnstatedInstruction(expr.Op):
    execution_mesh = pattern.thread_execution_mesh()

    value = expr.ParamDef(
        kind="input",
        effect=expr.MemoryEffect.READ | expr.MemoryEffect.WRITE,
        pattern=pattern.is_ranked_tensor(),
    )


def entry_function(program):
    return program.entry_function() if isinstance(program, core.Module) else program
