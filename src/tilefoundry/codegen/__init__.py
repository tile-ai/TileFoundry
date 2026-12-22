"""Code generation and CPU emitter registration."""

from . import (
    context,
    cpu,
    emitter,
    launcher,
    linkable_function,
    linkable_module,
    scalar_expr,
    signature,
)
from .context import EmitContext
from .context_builder import Context, build_context, mangle
from .emitter import CppEmitter, dynamic_axes, extent_name
from .launcher import LauncherEmitter
from .link_module import link_modules, link_program
from .linkable_function import LinkableFunction
from .linkable_module import LinkableModule
from .linked_module import LinkedModule
from .options import Options
from .registry import register, registry
from .scalar_expr import integer_literal, render_dim_call
from .signature import CallableSignature, TensorSignature, UnitIdSignature, tensor_signature_of
