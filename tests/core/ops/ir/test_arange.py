"""MeshCoord type inference on a literal IR vector of axes."""

from tilefoundry.dsl import *
from tilefoundry.interfaces import typeinfer
from tilefoundry.ir import dim, expr, types

_COORD_MESH = types.Mesh((Topology("thread", 4),), types.Layout((4,), (1,)), ("t",))


def test_one_axis_vector_returns_a_varying_vector() -> None:
    axis = expr.Constant((0,), type=TensorType.from_umat_tensor((1,)))
    coord = expr.Call(dim.MeshCoord(mesh=_COORD_MESH), (axis,), type=axis.type)
    inferred = typeinfer.TypeInferVisitor().visit(
        coord, typeinfer.TypeInferContext(mesh_scope=_COORD_MESH)
    )
    layout = types.ShardLayout(types.Layout((1,)), (types.Varying(),), _COORD_MESH)
    assert inferred == TensorType((1,), DType.i64, layout, StorageKind.UMAT)
