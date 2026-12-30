# RUN: roundtrip %s:TiledQKVProjection
# RUN: tilefoundry analyze %s:TiledQKVProjection %t.qkv.json --memory --json
# RUN: json_facts %t.qkv.json | filecheck %s --check-prefix=QKV --match-full-lines

# QKV: $.functions[0].function_records.memory.traffic.gmem.logical.read = 27262976
# QKV: $.functions[0].function_records.memory.traffic.gmem.logical.write = 16777216
# QKV: $.functions[0].function_records.memory.traffic.gmem.total.read = 18824036352
# QKV: $.functions[0].function_records.memory.traffic.gmem.total.write = 2214592512

from tests.nvidia.cuda.models.access_footprint.model import TiledQKVProjection as TiledQKVProjection
