"""Register fragment placement against the Metal SIMD lane formula."""

import torch

from tilefoundry import core as runtime
from tilefoundry.ir import expr, types


def test_ldmatrix_fragment_placement() -> None:
    mesh = types.Mesh((types.Topology("thread", 64),), types.Layout(((2, 2, 4, 2, 2),), ((32, 1, 2, 8, 16),)))
    layout = types.ShardLayout(
        types.Layout((2, (2, 4), (2, 2, 2)), (0, (0, 0), (0, 0, 1))),
        tuple(types.Split(axis) for axis in (0, 4, 2, 3, 1)),
        mesh,
    )
    held = types.TensorType((2, 8, 8), expr.DType.f32, layout, expr.StorageKind.RMEM)
    result = torch.arange(128.0).reshape(2, 8, 8).mT
    fragment = runtime.ShardTensor(held, result)

    seen = []
    for thread in range(64):
        group, lane = divmod(thread, 32)
        row = (lane >> 1 & 3) + (lane >> 4 & 1) * 4
        col = (lane & 1) * 2 + (lane >> 3 & 1) * 4
        local = fragment.to_local(types.Placement({"thread": thread})).flatten().tolist()
        assert local == result[group, row, col : col + 2].tolist(), thread
        seen.extend(local)
    assert sorted(seen) == list(range(128))
