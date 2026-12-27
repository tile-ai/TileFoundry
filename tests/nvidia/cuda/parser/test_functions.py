"""Dispatch prototype return types agree with their variants before display-only printing."""

from pathlib import Path

from tilefoundry import cli
from tilefoundry.ir import types


def test_tuple_prototype_contract():
    prototype = cli.load_authored_ir(str(Path(__file__).with_name("tuple_dispatch_prototype.py"))).entry_function()
    assert isinstance(prototype.return_type, types.TupleType)
    assert prototype.return_type == prototype.variants[0].return_type
    assert prototype.type.return_type == prototype.return_type
