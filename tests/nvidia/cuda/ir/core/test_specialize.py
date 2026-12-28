"""The bound dimensions of a derived function are not part of its signature."""

from pathlib import Path

from tilefoundry import analysis, cli
from tilefoundry.interfaces import valuation


def test_bound_dims_distinguish_identical_signatures() -> None:
    path = Path(__file__).with_name("Inputs") / "body_only_loop_dimension.py"
    module = cli.load_authored_ir(f"{path}:_LoopOnly")
    entry = module.entry_function()
    for extent in (8, 512):
        _, concrete = analysis.check_program(module, entry, dims={"loop_ctx": extent})
        assert valuation.bound_dims_of(concrete) == (("loop_ctx", extent),)
