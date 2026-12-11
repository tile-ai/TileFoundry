"""Shared scalar Expr to C renderer for TIR statement emitters."""

from types import MappingProxyType

from tilefoundry.ir import core, expr

from .signature import tensor_signature_of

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


def dim_op(node) -> type | None:
    """The dimension Op *node* calls, or None when it is not dimension arithmetic."""
    target = getattr(node, "target", None) if isinstance(node, expr.Call) else None
    return next((op for op in expr.DIM_OP_TYPES if isinstance(target, op)), None)


def combine(op: type, lhs: tuple[int, int], rhs: tuple[int, int]) -> tuple[int, int] | None:
    """The least and greatest IR result of *op* over operands in *lhs* and *rhs*."""
    (a, b), (c, d) = lhs, rhs
    if op is expr.DimAdd:
        return a + c, b + d
    if op is expr.DimSub:
        return a - d, b - c
    if op is expr.DimMin:
        return min(a, c), min(b, d)
    if op is expr.DimMax:
        return max(a, c), max(b, d)
    if op is expr.DimMul:
        corners = (a * c, a * d, b * c, b * d)
        return min(corners), max(corners)
    if c <= 0 <= d:
        return None
    if op is expr.DimFloorDiv:
        corners = (a // c, a // d, b // c, b // d)
        return min(corners), max(corners)
    if c > 0:
        return (a, b) if 0 <= a and b < c else (0, d - 1)
    return (a, b) if b <= 0 and a > d else (c + 1, 0)


def dim_bounds(node, leaf) -> tuple[int, int] | None:
    """The least and greatest value of *node*, each leaf bounded by *leaf*; None when unknown."""
    op = dim_op(node)
    if op is None:
        return leaf(node)
    operands = [dim_bounds(arg, leaf) for arg in node.args]
    return None if None in operands else combine(op, *operands)


def value_bounds(node, ctx=None) -> tuple[int, int] | None:
    """The least and greatest value a leaf of dimension arithmetic holds; None when unknown.

    A constant is itself, a `DimVar` or a shape entry has its declared bounds, a loop
    index the bounds its loop recorded in *ctx*, a value with a stored range that range,
    and any other integer value the range of its dtype.
    """
    value = node.value if isinstance(node, expr.Constant) else node
    if isinstance(value, int) and not isinstance(value, bool):
        return value, value
    if isinstance(node, expr.DimVar):
        return node.lo, node.hi
    if isinstance(node, core.ShapeOf):
        return dim_bounds(node.param.type.shape[node.axis], value_bounds)
    held = ctx.bounds_of(node) if ctx is not None else None
    if held is not None:
        return held
    stored = expr.get_metadata(node, expr.RangeMetadata) if isinstance(node, expr.Expr) else None
    if stored is not None:
        return stored.lo, stored.hi - 1
    dtype = getattr(getattr(node, "type", None), "dtype", None)
    if isinstance(dtype, expr.IntegerDType):
        width = dtype.bit_width - 1 if dtype.signed else dtype.bit_width
        return (-(2**width) if dtype.signed else 0), 2**width - 1
    return None


def within_int(bounds: tuple[int, int] | None) -> bool:
    """Whether *bounds* are known and an `int` holds every value between them."""
    return bounds is not None and INT_BOUNDS[0] <= bounds[0] and bounds[1] <= INT_BOUNDS[1]


def signed(node, written: str, ctype: str) -> str:
    """*written*, cast to *ctype* when *node* is unsigned, so C++ does not compute unsigned."""
    dtype = getattr(getattr(node, "type", None), "dtype", None)
    unsigned = isinstance(dtype, expr.IntegerDType) and not dtype.signed
    return f"static_cast<{ctype}>({written})" if unsigned else written


def step_type(node, leaf) -> str | None:
    """The C++ type dimension step *node* computes in, or None when it is not a step.

    `int` when its operands and its result are bounded within one, else `int64_t`.
    """
    op = dim_op(node)
    if op is None:
        return None
    lhs, rhs = (dim_bounds(arg, leaf) for arg in node.args)
    result = None if None in (lhs, rhs) else combine(op, lhs, rhs)
    return "int" if all(within_int(bounds) for bounds in (lhs, rhs, result)) else "int64_t"


def render_dim_call(node: expr.Call, operand, leaf) -> str | None:
    """C for dimension arithmetic *node*, each operand written by *operand*; else None.

    Every emitter of scalar dimensions shares this one rendering and supplies
    how it writes a leaf and what *leaf* bounds it by. The IR computes in `i64` and
    divides to the floor. Each step computes in the type `step_type` gives it: an
    unsigned operand is cast to that type, and so is the left operand of an `int64_t`
    step unless it is such a step itself. The truncating `/` and `%` are written only
    for a dividend bounded below by 0 and a divisor by 1; the floor helpers otherwise.
    """
    op = dim_op(node)
    if op is None:
        return None
    left, right = node.args
    lhs_bounds, rhs_bounds = (dim_bounds(arg, leaf) for arg in node.args)
    ctype = step_type(node, leaf)
    lhs, rhs = operand(left), operand(right)
    widened = ctype == "int64_t" and step_type(left, leaf) != ctype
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


class PredicateVisitor(core.ExprVisitor[str]):
    def visit_Constant(self, node: expr.Constant, ctx: "EmitContext") -> str:
        if isinstance(node.value, bool):
            return "true" if node.value else "false"
        if isinstance(node.value, int):
            return integer_literal(node.value)
        raise NotImplementedError(
            f"render_scalar_expr: Constant value of type {type(node.value).__name__!r} "
            "is not supported (only int / bool)."
        )

    def visit_Var(self, node: expr.Var, ctx: "EmitContext") -> str:
        return ctx.name_for(node)

    def visit_ShapeOf(self, node: core.ShapeOf, ctx: "EmitContext") -> str:
        dim = node.param.type.shape[node.axis]
        return (
            integer_literal(dim)
            if isinstance(dim, int)
            else ctx.local_extent(tensor_signature_of(node.param), node.axis)
        )

    def visit_Call(self, node: expr.Call, ctx: "EmitContext") -> str:
        rendered = render_dim_call(
            node, lambda arg: self.visit(arg, ctx), lambda leaf: value_bounds(leaf, ctx)
        )
        if rendered is not None:
            return rendered
        kind = getattr(node.target, "kind", None)
        if not isinstance(kind, expr.BinaryKind):
            return ctx.handler_for(type(node.target))(node, ctx)
        if kind not in SCALAR_BINARY_OP:
            raise NotImplementedError(
                f"render_scalar_expr: Call target {type(node.target).__name__} "
                f"with kind {kind!r} is not a supported scalar binary. "
                f"Supported kinds: {sorted(k.name for k in SCALAR_BINARY_OP)}."
            )
        if len(node.args) != 2:
            raise ValueError(
                f"render_scalar_expr: scalar Binary expects 2 args, got {len(node.args)}"
            )
        return compare(node, kind, [self.visit(arg, ctx) for arg in node.args], ctx)

    def default_visit(self, node, ctx: "EmitContext") -> str:
        raise NotImplementedError(
            f"render_scalar_expr: Expr type {type(node).__name__!r} is not supported."
        )


def compare(node: expr.Call, kind: expr.BinaryKind, written: list[str], ctx: "EmitContext") -> str:
    """C for scalar Binary *node*, its operands *written*, which compares integers by value.

    C++ compares a signed and an unsigned integer in the unsigned type, so an unsigned
    operand is cast first, to an `int` when both operands are bounded within one, else to
    an `int64_t`. Operands that are not integers are compared as they are written.
    """
    bounds = [dim_bounds(arg, lambda leaf: value_bounds(leaf, ctx)) for arg in node.args]
    ctype = "int" if all(within_int(bound) for bound in bounds) else "int64_t"
    written = [signed(arg, text, ctype) for arg, text in zip(node.args, written, strict=True)]
    return f"({written[0]}) {SCALAR_BINARY_OP[kind]} ({written[1]})"


def render_scalar_expr(node, ctx: "EmitContext") -> str:
    return PredicateVisitor().visit(node, ctx)


__all__ = [
    "INT64_BOUNDS",
    "dim_bounds",
    "integer_literal",
    "render_dim_call",
    "render_scalar_expr",
    "signed",
    "value_bounds",
    "within_int",
]
