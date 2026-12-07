"""CUDA analyses: the ``sync`` family and the completion registry it reads."""

from .completion import Group
from .emission import (
    copies_carry_backedge,
    copies_carry_entry,
    copies_insert_slice_base,
    copies_insert_slice_update,
    execution_mesh_of,
    operand_roles,
    over_groups,
    required_execution_mesh,
    result_param,
    tensor_map_load,
)
from .reach import Need, UnprovenError, missing, operand_needs, within
from .sync import PipelineMetadata, StepKind, SyncMetadata, SyncPlanMetadata, analyze_sync
