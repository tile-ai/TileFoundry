# RUN: not tilefoundry analyze %s:Unstated %t.json --memory --json 2>&1 | filecheck %s --check-prefix=RELATIONS
# RUN: not tilefoundry analyze %s:PartTile %t.json --memory --json 2>&1 | filecheck %s --check-prefix=TILES
# RUN: not tilefoundry analyze %s:MissingTypeRule %t.json --memory --json 2>&1 | filecheck %s --check-prefix=TYPE-RULE
# RUN: not tilefoundry analyze %s:Meshless %t.json --memory --json 2>&1 | filecheck %s --check-prefix=MESH
# RUN: not tilefoundry analyze %s:NoOperands %t.json --memory --json 2>&1 | filecheck %s --check-prefix=OPERANDS
# RUN: roundtrip %s:Whole | filecheck %s --check-prefix=WHOLE
# RUN: not evaluate %s:Whole %s:Reference 2>&1 | filecheck %s --check-prefix=EVALUATOR
# WHOLE: tf.schedule(
# WHOLE: return held
# EVALUATOR: no schedule evaluator registered
# RELATIONS: states no access relations
# TILES: iteration extent 4 is not divisible by single-issue extent 3
# TYPE-RULE: has no input pattern, between relation, or type rule
# MESH: execution_mesh must be
# OPERANDS: expects operands ('value',) (1..1), got 0

"""Instructions this file declares, each missing one part a schedule needs."""

from tilefoundry.dsl import *
from tilefoundry.interfaces import access
from tilefoundry.ir import expr, pattern
from tilefoundry_nvidia import cuda


def declare(name, *, relations, shape=None, stated=True, mesh=True, effect=expr.MemoryEffect.READ | expr.MemoryEffect.WRITE):
    body = {
        "value": expr.ParamDef(
            kind="input",
            effect=effect,
            pattern=None if not stated else (pattern.Tensor(shape=shape) if shape else pattern.is_ranked_tensor()),
        )
    }
    if mesh:
        body["execution_mesh"] = pattern.thread_execution_mesh()
    cls = expr.register_op(dialect="T", category="schedule", name=name)(type(name, (expr.Op,), body))
    if relations:
        access.register_relation(cls)(access.identity_relations)
    return cls


def program(op):
    @module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 32)))
    class Program:
        @func
        def run(x: Tensor[(4,), "bf16"]):
            with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
                with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                    value = tf.reshard(x, (4,), "rmem")
                    held = tf.schedule((value,), op=op())
                    return held
    return Program


Unstated = program(declare("audit_unstated", relations=False))
PartTile = program(declare("audit_part_tile", relations=True, shape=(3,)))
MissingTypeRule = program(declare("audit_missing_type_rule", relations=True, stated=False))
Meshless = program(declare("audit_meshless", relations=True, mesh=False))
Whole = program(declare("audit_whole", relations=True))


_Written = declare("audit_no_operands", relations=False, stated=False, effect=expr.MemoryEffect.WRITE)


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 32)))
class NoOperands:
    @func
    def run(x: Tensor[(4,), "bf16"]):
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(32,), names=("lane",)) as _threads:
                held = tf.schedule((), op=_Written())
                return x


@module(entry="run", target=cuda.Target("nvidia.h200_sxm"))
class Reference:
    @func
    def run(x: Tensor[(4,), "bf16"]):
        return x
