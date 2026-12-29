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
    template,
)
from .build_module import build_function, build_module
from .context import EmitContext
from .emitter import CppEmitter, dynamic_axes, extent_name
from .launcher import LauncherEmitter
from .link_module import CMakeProject, link_module
from .linkable_function import LinkableFunction
from .linkable_module import LinkableModule
from .linked_function import LinkedFunction
from .linked_module import LinkedModule
from .registry import register, registry
from .scalar_expr import integer_literal, render_dim_call
from .signature import (
    CallableSignature,
    TensorSignature,
    UnitIdSignature,
    callable_signature,
    export_name,
    mangle,
    stride_params,
    stride_variables,
    tensor_signature_of,
    unit_id_params,
)
