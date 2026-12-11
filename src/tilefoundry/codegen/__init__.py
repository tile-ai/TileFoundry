"""Code generation, including CPU host ABI registrations."""

from __future__ import annotations

from . import context, cpu, linkable_function, linkable_module, signature
from .context import EmitContext
from .context_builder import Context, build_context, mangle
from .emitter import CppEmitter
from .link_module import link_modules, link_program
from .linkable_function import LinkableFunction
from .linkable_module import LinkableModule
from .linked_module import LinkedModule
from .options import Options
from .registry import Role, register, registry
from .scalar_expr import (
    dim_bounds,
    integer_literal,
    render_dim_call,
    render_scalar_expr,
    value_bounds,
    within_int,
)
from .signature import (
    CallableSignature,
    LaunchSignature,
    PlacementSignature,
    Signature,
    TensorSignature,
    UnitIdSignature,
    tensor_signature_of,
)
from .visitor import Visitor
