# RUN: tilefoundry analyze %s:Program %t.cost.json --compute-cost --memory --roofline --json
# RUN: json_facts %t.cost.json | filecheck %s --check-prefix=COST --match-full-lines
# COST-DAG: $.functions[0].function_records.memory.peaks[1].capacity_bytes = 2097152
# COST-DAG: $.functions[0].function_records.memory.peaks[1].memory_level = "smem"
# COST-DAG: $.functions[0].function_records.memory.traffic.gmem.total.read = 26554880
# COST-DAG: $.functions[0].function_records.memory.traffic.gmem.total.write = 327680
# COST-DAG: $.functions[0].function_records.roofline.bound_by = "compute"
# COST-DAG: $.functions[0].function_records.roofline.compute_ns = 200805
# COST-DAG: $.functions[0].function_records.roofline.memory_ns = 134413
# COST-DAG: $.functions[0].function_records["compute-cost"].flops.f16.logical = 3355443200
# COST-DAG: $.functions[0].function_records["compute-cost"].flops.f16.total = 3355443200

# RUN: tilefoundry schedule finalize %s %t.case0.py
# RUN: as_script %t.case0.py > %t.case0.printed.py
# RUN: diff %t.case0.py %t.case0.printed.py
# RUN: image_sha256 %t.case0.py | filecheck %s --check-prefix=CASE0_IMAGE
# RUN: emit %t.case0.py | filecheck %s --check-prefix=CASE0_EMIT
# RUN: filecheck %s --input-file %t.case0.py --check-prefix=CASE0_TIR

# CASE0_IMAGE: e19dbc5f53de0957d78627a293267a55cb98d5aa66a5839e0780d3e4598b9e03
# CASE0_EMIT: #include "tilefoundry/runtime/ane/launcher.h"
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.load({{\s*}}x,{{\s*}}[[T0:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T1:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T2:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T3:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T4:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T5:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T6:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T7:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T8:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T9:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T10:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T11:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T12:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T13:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T14:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T15:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T16:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T17:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T18:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T19:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T20:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T21:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T22:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T23:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T24:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T25:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T26:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T27:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T28:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T29:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T30:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T31:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T32:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T33:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T34:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T35:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T36:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T37:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T38:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T39:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T40:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T41:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T42:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T43:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T44:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T45:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T0]],{{\s*}}[[T46:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T47:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T48:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}nonlinear=T.ane.Nonlinear.GELU
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T50:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T51:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T52:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T53:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T54:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T55:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T56:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T57:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T58:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T59:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T60:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T61:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T62:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T63:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T64:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T65:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T66:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T67:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T68:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T69:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T70:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T71:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T72:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T73:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T74:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T75:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T76:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T77:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T78:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T79:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T80:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T81:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T82:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T83:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T84:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T85:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T86:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T87:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T88:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T89:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T90:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T91:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T92:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T93:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T94:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T95:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T96:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T97:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T98:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T99:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T100:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T101:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T102:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T103:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T104:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T105:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T106:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.conv({{\s*}}[[T49]],{{\s*}}[[T107:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T108:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T109:[a-zA-Z_][a-zA-Z_0-9]*]]
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.binary({{\s*}}[[T110:[a-zA-Z_][a-zA-Z_0-9]*]],{{\s*}}[[T0]],{{\s*}}[[T111:[a-zA-Z_][a-zA-Z_0-9]*]]{{(?:(?!T\.ane\.[a-z_]+\()[\s\S])*?}}kind=BinaryKind.ADD
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(
# CASE0_TIR: T.ane.store({{\s*}}[[T111]],{{\s*}}out
# CASE0_TIR-NOT: T.ane.{{[a-z_]+}}(

from tests.apple.ane.schedule.Inputs.ffn_tile import Program as Program
