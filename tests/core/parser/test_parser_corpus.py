"""Read a parsed shape interval beyond the printed dimension expression."""

from pathlib import Path

from tilefoundry import cli, services


def test_a_shape_isl_folds_past_i64_keeps_its_value():
    """An affine shape keeps its interval when constant folding passes i64."""
    module = cli.load_authored_ir(str(Path(__file__).with_name("constant_past_i64_shape.py")))
    (dimension,) = module.entry_function().params[0].type.shape
    assert services.dim_range(dimension) == (4 - 2**63, 11 - 2**63)
