"""Shared scalar Expr to C renderer for TIR statement emitters."""

from types import MappingProxyType

from tilefoundry import services
from tilefoundry.ir import dim, expr

SCALAR_BINARY_OP = MappingProxyType({
    expr.BinaryKind.EQ: "==",
    expr.BinaryKind.NE: "!=",
    expr.BinaryKind.LT: "<",
    expr.BinaryKind.LE: "<=",
    expr.BinaryKind.GT: ">",
    expr.BinaryKind.GE: ">=",
    expr.BinaryKind.AND: "&&",
})

DIM_OPERATORS = MappingProxyType({
    expr.DimAdd: "+",
    expr.DimSub: "-",
    expr.DimMul: "*",
    expr.DimFloorDiv: "/",
    expr.DimMod: "%",
})

FLOOR_HELPERS = MappingProxyType({
    expr.DimFloorDiv: "tilefoundry::floor_div",
    expr.DimMod: "tilefoundry::floor_mod",
})

INT_BOUNDS = (-(2**31), 2**31 - 1)
INT64_BOUNDS = (-(2**63), 2**63 - 1)


def integer_literal(value: int, suffix: str = "") -> str:
    """*value* as a C++ integer literal in a signed type that holds it, then *suffix*.

    C++ writes a negative literal as a minus before a positive one, and the least `int64_t`
    has no positive one in any signed type, so it is written as the next value less one.
    A dimension is an `i64`, so a value past one is refused rather than written unsigned.
    """
    if not INT64_BOUNDS[0] <= value <= INT64_BOUNDS[1]:
        raise ValueError(f"integer constant {value} is past the i64 a dimension is")
    if value == INT64_BOUNDS[0]:
        return f"(-{INT64_BOUNDS[1]}LL - 1)"
    return f"{value}{suffix}"


def dim_bounds(node) -> tuple[int, int] | None:
    """The least and greatest value of *node* that `dim_range` gives; None when it gives none.

    A quotient or remainder by a divisor that is not one constant has no range there, as its
    error says, so none here.
    """
    try:
        bounds = services.dim_range(node)
    except NotImplementedError:
        return None
    return None if bounds is None else (bounds[0], bounds[1] - 1)


def within_int(bounds: tuple[int, int] | None) -> bool:
    """Whether *bounds* are known and an `int` holds every value between them."""
    return bounds is not None and INT_BOUNDS[0] <= bounds[0] and bounds[1] <= INT_BOUNDS[1]


def signed(node, written: str, ctype: str) -> str:
    """*written*, cast to *ctype* when *node* is unsigned, so C++ does not compute unsigned."""
    dtype = getattr(getattr(node, "type", None), "dtype", None)
    unsigned = isinstance(dtype, expr.IntegerDType) and not dtype.signed
    return f"static_cast<{ctype}>({written})" if unsigned else written


def step_type(node) -> str | None:
    """The C++ type dimension step *node* computes in, or None when it is not a step.

    `int` when its operands and its result are bounded within one, else `int64_t`.
    """
    if not isinstance(node, expr.Call) or dim.arithmetic_op(node) is None:
        return None
    bounds = (*(dim_bounds(arg) for arg in node.args), dim_bounds(node))
    return "int" if all(within_int(bound) for bound in bounds) else "int64_t"


def render_dim_call(node: expr.Call, operand) -> str | None:
    """C for dimension arithmetic *node*, each operand written by *operand*; else None.

    Every emitter of scalar dimensions shares this one rendering and supplies
    only how it writes a leaf. The IR computes in `i64` and divides to the floor.
    Each step computes in the type `step_type` gives it: an unsigned operand is
    cast to that type, and so is the left operand of an `int64_t` step unless it
    is such a step itself. The truncating `/` and `%` are written only for a
    dividend bounded below by 0 and a divisor by 1; the floor helpers otherwise.
    """
    op = dim.arithmetic_op(node)
    if op is None:
        return None
    left, right = node.args
    lhs_bounds, rhs_bounds = (dim_bounds(arg) for arg in node.args)
    ctype = step_type(node)
    lhs, rhs = operand(left), operand(right)
    widened = ctype == "int64_t" and step_type(left) != ctype
    lhs = f"static_cast<{ctype}>({lhs})" if widened else signed(left, lhs, ctype)
    rhs = signed(right, rhs, ctype)
    if op in FLOOR_HELPERS and not (
        lhs_bounds is not None and rhs_bounds is not None and lhs_bounds[0] >= 0 and rhs_bounds[0] > 0
    ):
        return f"{FLOOR_HELPERS[op]}({lhs}, {rhs})"
    if op in DIM_OPERATORS:
        return f"({lhs} {DIM_OPERATORS[op]} {rhs})"
    compare = "<" if op is expr.DimMin else ">"
    return f"(({lhs}) {compare} ({rhs}) ? ({lhs}) : ({rhs}))"


def compare(node: expr.Call, operand) -> str | None:
    """Render scalar comparisons, with mixed integer signs compared by value."""
    kind = getattr(node.target, "kind", None)
    if not isinstance(kind, expr.BinaryKind) or kind not in SCALAR_BINARY_OP:
        return None
    if len(node.args) != 2:
        raise ValueError(f"scalar Binary expects 2 args, got {len(node.args)}")
    bounds = [dim_bounds(arg) for arg in node.args]
    ctype = "int" if all(within_int(bound) for bound in bounds) else "int64_t"
    written = [signed(arg, operand(arg), ctype) for arg in node.args]
    return f"({written[0]}) {SCALAR_BINARY_OP[kind]} ({written[1]})"


__all__ = [
    "INT64_BOUNDS",
    "dim_bounds",
    "integer_literal",
    "render_dim_call",
    "compare",
    "signed",
    "within_int",
]
