# RUN: tilefoundry analyze %s:N16 %t.analysis1.json --memory --json
# RUN: not tilefoundry schedule candidates %s:N16 %t.candidates1.json --json 2>&1 | filecheck %s --check-prefix=SCHEDULE_CANDIDATES
# SCHEDULE_CANDIDATES: source has no unscheduled candidate site
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[2].memory.peaks[1].peak_bytes = 24576
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].memory_level = "rmem"
# SCHEDULE-DAG: $.functions[0].meshes[1].memory.peaks[1].peak_bytes = 24576
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].memory_level = "smem"
# SCHEDULE-DAG: $.functions[0].function_records.memory.peaks[2].peak_bytes = 61440

# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=SCHEDULE --match-full-lines
# RUN: tilefoundry schedule finalize %s:N16 %t.lowered.py
# RUN: roundtrip %t.lowered.py
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=LAUNCH

# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=ADDRESS
# RUN: filecheck %s --input-file %t.lowered.py --check-prefix=ISSUES

# ISSUES-COUNT-36: T.tiled_mma(
# ISSUES-NOT: T.tiled_mma(

# ADDRESS: T.cuda.copy_async_tensor_tx(q_map, 0,
# ADDRESS: [[K:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view(
# ADDRESS-NEXT: [[KBASE:[0-9]+]],
# ADDRESS: T.cuda.copy_async_tensor_tx(k_map, 0, [[K]],
# ADDRESS: ) as [[MESH:[a-zA-Z_][a-zA-Z_0-9]*]]:
# ADDRESS: [[CROOT:[a-zA-Z_][a-zA-Z_0-9]*]] = T.alloc_tensor(
# ADDRESS: (64, 96),
# ADDRESS: "rmem",
# ADDRESS: [[CPTR:[a-zA-Z_][a-zA-Z_0-9]*]] = T.ptr_of([[CROOT]])
# ADDRESS: [[KLOAD:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}[[KBASE]],
# ADDRESS: [[KTRANSPOSE:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view(
# ADDRESS-NEXT: T.ptr_of([[KLOAD]]),
# ADDRESS-NEXT: layout=Layout(((3, 64), 96), ((6144, 1), 64)) | Swizzle(3, 3, 3),
# ADDRESS: [[KTILE:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view(
# ADDRESS-NEXT: T.ptr_of([[KTRANSPOSE]]),
# ADDRESS: [[COORD:[a-zA-Z_][a-zA-Z_0-9]*]] = [[MESH]].group
# ADDRESS: [[RPTR:[a-zA-Z_][a-zA-Z_0-9]*]] = T.ptr_of([[KTILE]])
# ADDRESS: [[C:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view(
# ADDRESS-NEXT: [[CPTR]],
# ADDRESS-NEXT: layout=ShardLayout(
# ADDRESS-NEXT: layout=Layout((4, 2, 8, 3, 2, 4, 2), (16, 8, 1, 1024, 512, 128, 64)),
# ADDRESS-NEXT: attrs=(V(), S(0), S(2), S(5)),
# ADDRESS-NEXT: mesh=[[MESH]],
# ADDRESS-NEXT: ),
# ADDRESS-NEXT: shape=(64, 48),
# ADDRESS: [[B:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view(
# ADDRESS-NEXT: [[RPTR]],
# ADDRESS-NEXT: layout=Layout(((3, 4, 16), (3, 2, 8)), ((6144, 16, 1), (1024, 512, 64))) + (3072 * [[COORD]]) | Swizzle(3, 3, 3),
# ADDRESS: [[C0:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B0:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][0:0 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + (3072 * [[COORD]]) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C0]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B0]],
# ADDRESS: [[C1:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B1:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][16:16 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 16) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C1]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B1]],
# ADDRESS: [[C2:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B2:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][32:32 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 32) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C2]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B2]],
# ADDRESS: [[C3:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B3:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][48:48 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 48) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C3]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B3]],
# ADDRESS: [[C4:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B4:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][64:64 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 6144) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C4]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B4]],
# ADDRESS: [[C5:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B5:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][80:80 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 6160) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C5]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B5]],
# ADDRESS: [[C6:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B6:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][96:96 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 6176) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C6]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B6]],
# ADDRESS: [[C7:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B7:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][112:112 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 6192) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C7]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B7]],
# ADDRESS: [[C8:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B8:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][128:128 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 12288) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C8]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B8]],
# ADDRESS: [[C9:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B9:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][144:144 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 12304) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C9]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B9]],
# ADDRESS: [[C10:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B10:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][160:160 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 12320) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C10]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B10]],
# ADDRESS: [[C11:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 0:0 + 16]
# ADDRESS: [[B11:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][176:176 + 16, 0:0 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 12336) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C11]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B11]],
# ADDRESS: [[C12:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B12:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][0:0 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 1024) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C12]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B12]],
# ADDRESS: [[C13:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B13:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][16:16 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 1040) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C13]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B13]],
# ADDRESS: [[C14:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B14:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][32:32 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 1056) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C14]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B14]],
# ADDRESS: [[C15:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B15:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][48:48 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 1072) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C15]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B15]],
# ADDRESS: [[C16:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B16:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][64:64 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 7168) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C16]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B16]],
# ADDRESS: [[C17:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B17:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][80:80 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 7184) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C17]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B17]],
# ADDRESS: [[C18:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B18:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][96:96 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 7200) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C18]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B18]],
# ADDRESS: [[C19:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B19:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][112:112 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 7216) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C19]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B19]],
# ADDRESS: [[C20:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B20:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][128:128 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 13312) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C20]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B20]],
# ADDRESS: [[C21:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B21:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][144:144 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 13328) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C21]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B21]],
# ADDRESS: [[C22:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B22:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][160:160 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 13344) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C22]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B22]],
# ADDRESS: [[C23:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 16:16 + 16]
# ADDRESS: [[B23:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][176:176 + 16, 16:16 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 13360) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C23]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B23]],
# ADDRESS: [[C24:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B24:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][0:0 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 2048) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C24]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B24]],
# ADDRESS: [[C25:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B25:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][16:16 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 2064) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C25]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B25]],
# ADDRESS: [[C26:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B26:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][32:32 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 2080) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C26]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B26]],
# ADDRESS: [[C27:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B27:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][48:48 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 2096) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C27]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B27]],
# ADDRESS: [[C28:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B28:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][64:64 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 8192) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C28]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B28]],
# ADDRESS: [[C29:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B29:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][80:80 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 8208) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C29]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B29]],
# ADDRESS: [[C30:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B30:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][96:96 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 8224) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C30]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B30]],
# ADDRESS: [[C31:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B31:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][112:112 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 8240) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C31]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B31]],
# ADDRESS: [[C32:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B32:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][128:128 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 14336) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C32]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B32]],
# ADDRESS: [[C33:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B33:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][144:144 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 14352) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C33]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B33]],
# ADDRESS: [[C34:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B34:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][160:160 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 14368) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C34]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B34]],
# ADDRESS: [[C35:[a-zA-Z_][a-zA-Z_0-9]*]] = [[C]][0:0 + 64, 32:32 + 16]
# ADDRESS: [[B35:[a-zA-Z_][a-zA-Z_0-9]*]] = T.tensor_view({{\n[ ]*}}T.ptr_of([[B]][176:176 + 16, 32:32 + 16]),
# ADDRESS-NEXT: layout=Layout((16, (2, 8)), (1, (512, 64))) + ((3072 * [[COORD]]) + 14384) | Swizzle(3, 3, 3),
# ADDRESS-NEXT: shape=(16, 16),
# ADDRESS: T.tiled_mma(
# ADDRESS-NEXT: [[C35]],
# ADDRESS-NEXT: {{[a-zA-Z_][a-zA-Z_0-9]*}},
# ADDRESS-NEXT: [[B35]],

# LAUNCH: launch(gemm,
# LAUNCH-NOT: launch(
# LAUNCH: dynamic_smem=61536{{[,)]}}

"""Issue n16 atoms within each warpgroup share of a split N axis.

The B window uses 3 N tiles per group. Its base advances by 6144 for each
four K tiles, by 16 for each K tile within that group, and by 1024 per N tile.
"""

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda

Q_SMEM = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((8, 8), (3, 4, 16)), ((512, 64), (4096, 16, 1))))
K_SMEM = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((12, 8), (3, 4, 16)), ((512, 64), (6144, 16, 1))))
K_T16 = ComposedLayout(Swizzle(3, 3, 3), 0, Layout(((3, 4, 16), (2, 3, 2, 8)), ((6144, 16, 1), (3072, 1024, 512, 64))))


def _wg(n):
    return T.cuda.sm90.Wgmma(n=n, dtype="bf16", form=T.cuda.sm90.Form.SS,
                             a_major=T.cuda.sm90.Major.K, b_major=T.cuda.sm90.Major.K)


@module(entry="gemm", target=cuda.Target("nvidia.h200_sxm"), topologies=(Topology("cta", 1), Topology("thread", 384)))
class N16:
    @func
    def gemm(q: Tensor[(64, 192), "bf16"], k: Tensor[(96, 192), "bf16"]) -> Tensor[(64, 96), "f32"]:
        with Mesh(("cta",), layout=(1,), names=("block",)) as _cta:
            with Mesh(("thread",), layout=(3, 128), names=("warpgroup", "participant")) as threads:
                with threads[0, :32] as _loader:
                    q_s = tf.schedule((q, tf.empty(Tensor[(64, 192), "bf16", Q_SMEM, "smem"])), op=T.copy_async_tensor())
                    k_s = tf.schedule((k, tf.empty(Tensor[(96, 192), "bf16", K_SMEM, "smem"])), op=T.copy_async_tensor())
                with Mesh(threads[1:3, :], layout=(2, 4, 8, 4), names=("group", "warp", "lane8", "lane4")) as cg:
                    s = tf.schedule(
                        (tf.zeros(Tensor[(64, 96), "f32", ((4 @ cg.warp, 2, 8 @ cg.lane8, 2 @ cg.group, 3, 2, 4 @ cg.lane4, 2), (16, 8, 1, 3072, 1024, 512, 128, 64)), "rmem"]),
                         q_s, tf.bitcast(k_s, K_T16)),
                        op=T.tiled_mma(atom=_wg(16)),
                    )
                    return tf.schedule((s, tf.empty(Tensor[(64, 96), "f32", (64, 96)])), op=T.copy())
