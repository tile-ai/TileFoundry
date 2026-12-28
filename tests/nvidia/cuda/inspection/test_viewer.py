"""The viewer builds its DOT graph and detail index without a server."""

from __future__ import annotations

import re

from tilefoundry import inspection
from tilefoundry.inspection import viewer
from tilefoundry.ir import core, expr, types


def test_instance_calls_name_index_and_argument_ports():
    """An instance call node is titled by its path; its index and argument ports match its detail.

    A run-time index takes its own port, not the first parameter's name, and
    the weight an instance entry reads from its instance is not shown as an
    argument.
    """
    tensor = types.TensorType((4,), expr.DType.f32, None, expr.StorageKind.GMEM)
    x, w = expr.Var("x", type=tensor), expr.Var("w", type=tensor, is_const=True)
    leaf = core.Module("Leaf", (core.Function.from_parts(name="run", params=(x, w), body=x, return_type=tensor),), "run")
    a, i = expr.Var("a", type=tensor), expr.Var("i", type=types.TensorType.from_scalar(expr.DType.i32))
    child = expr.Call(core.FunctionRef(("child",), None), (a,), type=tensor)
    layer = expr.Call(core.FunctionRef(("layers", None), None), (i, child), type=tensor)
    main = core.Function.from_parts(name="main", params=(a, i), body=layer, return_type=tensor)
    root = core.Module("Root", (main,), "main", children={"child": leaf, "layers": (leaf, leaf)})

    builder = viewer.Builder(root, collapsed=set())
    source = builder.build().source
    vids = {ref.hir_expr: vid for vid, ref in builder.index.entries.items() if ref.kind != "Param"}
    names = {
        call: [param["name"] for param in viewer.format_detail(vids[call], builder.index.get(vids[call]))["params"]]
        for call in (child, layer)
    }

    assert [builder.index.get(vids[call]).kind for call in (child, layer)] == ["child", "layers.*"]
    assert names == {child: ["x"], layer: ["index", "x"]}
    assert f"{vids[main]}:pout1 -> {vids[layer]}:in0" in source
    assert f"{vids[child]} -> {vids[layer]}:in1" in source
    assert f"{vids[main]}:pout0 -> {vids[child]}:in0" in source
    dot = inspection.hir_function_to_dot(main)
    assert "child" in dot and "layers.*" in dot


def test_labels_write_each_dimension_by_its_own_name():
    """A graph is not a printed file: two `N`s with other bounds both read `N`, beside an `N_2`."""
    functions = []
    dims = (expr.DimVar("N", 1, 8), expr.DimVar("N", 1, 16), expr.DimVar("N_2", 1, 4))
    for name, dim in zip("fgh", dims):
        tensor = types.TensorType((dim,), expr.DType.f32, None, expr.StorageKind.GMEM)
        x = expr.Var("x", type=tensor)
        functions.append(
            core.Function.from_parts(name=name, params=(x,), body=x, return_type=tensor)
        )
    root = core.Module("Dims", tuple(functions), "f")
    source = viewer.Builder(root, collapsed=set()).build().source

    assert re.findall(r"\bN(?:_\d+)*\b", source) == ["N", "N", "N_2"]



def test_output_region_has_an_opaque_node_and_output_marker():
    tensor = types.TensorType((4,), expr.DType.f32, None, expr.StorageKind.GMEM)
    x = expr.Var("x", type=tensor)
    mesh = types.Mesh((types.Topology("thread", 1),), types.Layout((1,), (1,)))
    region = core.MeshRegion(mesh, x, type=tensor)
    main = core.Function.from_parts(name="run", params=(x,), body=region, return_type=tensor)
    root = core.Module("Root", (main,), "run")

    builder = viewer.Builder(root, collapsed=set())
    source = builder.build().source
    (ident,) = (key for key, ref in builder.index.entries.items() if ref.hir_expr is region)
    assert builder.index.get(ident).kind == "MeshRegion"
    (node,) = (line for line in source.splitlines() if line.lstrip().startswith(f"{ident} [label="))
    assert ">MeshRegion<" in node
    assert "out0" in node
