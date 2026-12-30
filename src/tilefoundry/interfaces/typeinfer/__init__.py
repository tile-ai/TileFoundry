"""Type inference: rules registered per Op, and the visitor that applies them."""

from . import dim, layouts, mesh_coord
from .anchor_storage import resolve_anchor_storage
from .context import TypeInferContext, TypeInferResults
from .instruction import (
    Projection,
    RefusalError,
    admit_fields,
    call_params,
    check_call,
    operand_relations,
    project,
)
from .reachability import check_input_reachability
from .registry import register, registry
from .shard_propagate import derive_output_shard_layout, induction_type, unite_varying
from .statements import infer_prim_function, match_signature
from .visitor import TypeInferVisitor, infer_function, inference_type, loop_range
