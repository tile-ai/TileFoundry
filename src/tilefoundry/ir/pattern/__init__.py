"""Public operation-declaration pattern language: patterns, predicates and matching."""

from __future__ import annotations

from . import predicates
from .constraint import (
    Constraint,
    DistinctConstraint,
    SameConstraint,
    SameModesConstraint,
    strided_layout,
)
from .match import (
    OPAQUE,
    Match,
    Matcher,
    Pattern,
    Refusal,
    between_rules,
    evaluated,
    is_symbolic,
    matched,
    refusals_between,
)
from .pattern import (
    And,
    Bits,
    ComposedLayout,
    Count,
    ForAll,
    Formula,
    In,
    Layout,
    Mesh,
    Or,
    Predicate,
    Range,
    Sequence,
    ShardLayout,
    Star,
    Sum,
    Switch,
    Swizzle,
    Table,
    Tensor,
    Term,
    Wildcard,
    same_structure,
    variable,
)
from .predicates import (
    BoxDims,
    Forward,
    Injective,
    Ranked,
    Strided,
    TensorMap,
    WholeVectors,
    is_ranked_tensor,
    is_scalar_tensor,
    static_strided_layout,
)
from .solve import UNKNOWN, Unknown, evaluate, failing, solve
from .utils import (
    MOVED_STORAGES,
    declared_execution_mesh,
    declared_shape,
    declared_symbol_axes,
    dtype_place,
    fixed_value,
    locate_dim_var,
    mangle_variant_name,
    matching_execution_mesh,
    memory_execution_mesh,
    operand_tile,
    selected,
    storage_place,
    tensor_in,
    thread_execution_mesh,
    variants,
    whole_vectors,
)
