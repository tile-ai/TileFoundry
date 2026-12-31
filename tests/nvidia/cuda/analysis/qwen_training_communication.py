# RUN: roundtrip %s:CompositeLayer
# RUN: tilefoundry analyze %s:CompositeNone %t.composite.json --memory --json
# RUN: tilefoundry analyze %s:ExpandedNone %t.expanded.json --memory --json
# RUN: json_facts %t.composite.json --key /functions/0/totals > %t.composite.totals
# RUN: json_facts %t.expanded.json --key /functions/0/totals > %t.expanded.totals
# RUN: diff %t.composite.totals %t.expanded.totals
# RUN: json_facts %t.composite.json --key /functions/0/function_records/memory/peaks > %t.composite.peaks
# RUN: json_facts %t.expanded.json --key /functions/0/function_records/memory/peaks > %t.expanded.peaks
# RUN: diff %t.composite.peaks %t.expanded.peaks
# RUN: json_facts %t.composite.json | filecheck %s --check-prefix=FORWARD_GATHERS --match-full-lines

# RUN: tilefoundry analyze %s:CompositeLayer %t.composite-layer.json --memory --json
# RUN: tilefoundry analyze %s:ExpandedLayer %t.expanded-layer.json --memory --json
# RUN: json_facts %t.composite-layer.json --key /functions/0/totals > %t.composite-layer.totals
# RUN: json_facts %t.expanded-layer.json --key /functions/0/totals > %t.expanded-layer.totals
# RUN: diff %t.composite-layer.totals %t.expanded-layer.totals
# RUN: json_facts %t.composite-layer.json --key /functions/0/function_records/memory/peaks > %t.composite-layer.peaks
# RUN: json_facts %t.expanded-layer.json --key /functions/0/function_records/memory/peaks > %t.expanded-layer.peaks
# RUN: diff %t.composite-layer.peaks %t.expanded-layer.peaks
# RUN: json_facts %t.composite-layer.json | filecheck %s --check-prefixes=FORWARD_GATHERS,RECOMPUTED --match-full-lines

# FORWARD_GATHERS: $.functions[3].calls[0].memory.communication.gpu.per_unit[0].read = 1024
# FORWARD_GATHERS: $.functions[3].calls[0].memory.communication.gpu.per_unit[0].write = 1024
# FORWARD_GATHERS: $.functions[3].calls[0].value = "k_all:{{[0-9]+}}"
# FORWARD_GATHERS: $.functions[3].calls[1].memory.communication.gpu.per_unit[0].read = 1024
# FORWARD_GATHERS: $.functions[3].calls[1].memory.communication.gpu.per_unit[0].write = 1024
# FORWARD_GATHERS: $.functions[3].calls[1].value = "v_all:{{[0-9]+}}"
# FORWARD_GATHERS: $.functions[3].function = "CPAttention0Forward.forward"
# RECOMPUTED: $.functions[7].calls[2].memory.communication.gpu.per_unit[0].read = 1024
# RECOMPUTED: $.functions[7].calls[2].value = "k_all:{{[0-9]+}}"
# RECOMPUTED: $.functions[7].calls[4].memory.communication.gpu.per_unit[0].read = 1024
# RECOMPUTED: $.functions[7].calls[4].value = "v_all:{{[0-9]+}}"
# RECOMPUTED: $.functions[7].function = "CPAttention0Backward.backward"

"""Moving CP gathers inside attention preserves training traffic and peaks."""

from tests.nvidia.cuda.analysis.Inputs.cp_attention import CompositeLayer as CompositeLayer
from tests.nvidia.cuda.analysis.Inputs.cp_attention import CompositeNone as CompositeNone
from tests.nvidia.cuda.analysis.Inputs.cp_attention import ExpandedLayer as ExpandedLayer
from tests.nvidia.cuda.analysis.Inputs.cp_attention import ExpandedNone as ExpandedNone
