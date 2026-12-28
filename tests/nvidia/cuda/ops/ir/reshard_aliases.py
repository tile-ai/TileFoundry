# RUN: tilefoundry analyze %s:TestBroadcastRegistersAliasInAnotherNotation0 %t.0.json --compute-cost --memory --json
# RUN: json_facts %t.0.json | filecheck %s --check-prefix=ALIAS0 --match-full-lines
# RUN: tilefoundry analyze %s:TestBroadcastSplitAliasFollowsStorageGmem0 %t.1.json --compute-cost --memory --json
# RUN: json_facts %t.1.json | filecheck %s --check-prefix=ALIAS1 --match-full-lines
# RUN: tilefoundry analyze %s:TestBroadcastSplitAliasFollowsStorageGmem1 %t.2.json --compute-cost --memory --json
# RUN: json_facts %t.2.json | filecheck %s --check-prefix=ALIAS2 --match-full-lines
# RUN: tilefoundry analyze %s:TestBroadcastSplitAliasFollowsStorageRmem0 %t.3.json --compute-cost --memory --json
# RUN: json_facts %t.3.json | filecheck %s --check-prefix=ALIAS3 --match-full-lines
# RUN: tilefoundry analyze %s:TestBroadcastSplitAliasFollowsStorageRmem1 %t.4.json --compute-cost --memory --json
# RUN: json_facts %t.4.json | filecheck %s --check-prefix=ALIAS4 --match-full-lines
# RUN: tilefoundry analyze %s:TestCompactFactoredLayoutsAliasGmem0 %t.5.json --compute-cost --memory --json
# RUN: json_facts %t.5.json | filecheck %s --check-prefix=ALIAS5 --match-full-lines
# RUN: tilefoundry analyze %s:TestCompactFactoredLayoutsAliasGmem1 %t.6.json --compute-cost --memory --json
# RUN: json_facts %t.6.json | filecheck %s --check-prefix=ALIAS6 --match-full-lines
# RUN: tilefoundry analyze %s:TestCompactFactoredLayoutsAliasRmem0 %t.7.json --compute-cost --memory --json
# RUN: json_facts %t.7.json | filecheck %s --check-prefix=ALIAS7 --match-full-lines
# RUN: tilefoundry analyze %s:TestCompactFactoredLayoutsAliasRmem1 %t.8.json --compute-cost --memory --json
# RUN: json_facts %t.8.json | filecheck %s --check-prefix=ALIAS8 --match-full-lines
# RUN: tilefoundry analyze %s:TestCompactFactoredLayoutsAliasSmem0 %t.9.json --compute-cost --memory --json
# RUN: json_facts %t.9.json | filecheck %s --check-prefix=ALIAS9 --match-full-lines
# RUN: tilefoundry analyze %s:TestCompactFactoredLayoutsAliasSmem1 %t.10.json --compute-cost --memory --json
# RUN: json_facts %t.10.json | filecheck %s --check-prefix=ALIAS10 --match-full-lines
# RUN: tilefoundry analyze %s:TestLargeGmemFactorizationAliasesSource0 %t.11.json --compute-cost --memory --json
# RUN: json_facts %t.11.json | filecheck %s --check-prefix=ALIAS11 --match-full-lines
# RUN: tilefoundry analyze %s:TestLargeGmemFactorizationAliasesSource1 %t.12.json --compute-cost --memory --json
# RUN: json_facts %t.12.json | filecheck %s --check-prefix=ALIAS12 --match-full-lines
# RUN: tilefoundry analyze %s:TestPrivateSplitFactorizationsAlias0 %t.13.json --compute-cost --memory --json
# RUN: json_facts %t.13.json | filecheck %s --check-prefix=ALIAS13 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadOtherThreadsGmem0 %t.14.json --compute-cost --memory --json
# RUN: json_facts %t.14.json | filecheck %s --check-prefix=ALIAS14 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadOtherThreadsRmem0 %t.15.json --compute-cost --memory --json
# RUN: json_facts %t.15.json | filecheck %s --check-prefix=ALIAS15 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadOtherThreadsSmem0 %t.16.json --compute-cost --memory --json
# RUN: json_facts %t.16.json | filecheck %s --check-prefix=ALIAS16 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameNumberingOnCtasGmem0 %t.17.json --compute-cost --memory --json
# RUN: json_facts %t.17.json | filecheck %s --check-prefix=ALIAS17 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameNumberingOnCtasRmem0 %t.18.json --compute-cost --memory --json
# RUN: json_facts %t.18.json | filecheck %s --check-prefix=ALIAS18 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameNumberingOnCtasSmem0 %t.19.json --compute-cost --memory --json
# RUN: json_facts %t.19.json | filecheck %s --check-prefix=ALIAS19 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsReorderedGmem0 %t.20.json --compute-cost --memory --json
# RUN: json_facts %t.20.json | filecheck %s --check-prefix=ALIAS20 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsReorderedRmem0 %t.21.json --compute-cost --memory --json
# RUN: json_facts %t.21.json | filecheck %s --check-prefix=ALIAS21 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsReorderedSmem0 %t.22.json --compute-cost --memory --json
# RUN: json_facts %t.22.json | filecheck %s --check-prefix=ALIAS22 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsWithAZeroOffsetGmem0 %t.23.json --compute-cost --memory --json
# RUN: json_facts %t.23.json | filecheck %s --check-prefix=ALIAS23 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsWithAZeroOffsetRmem0 %t.24.json --compute-cost --memory --json
# RUN: json_facts %t.24.json | filecheck %s --check-prefix=ALIAS24 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsWithAZeroOffsetSmem0 %t.25.json --compute-cost --memory --json
# RUN: json_facts %t.25.json | filecheck %s --check-prefix=ALIAS25 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersMoveWhenTheMeshAxesTradeModes0 %t.26.json --compute-cost --memory --json
# RUN: json_facts %t.26.json | filecheck %s --check-prefix=ALIAS26 --match-full-lines
# RUN: tilefoundry analyze %s:TestRegistersMoveWithinAThread0 %t.27.json --compute-cost --memory --json
# RUN: json_facts %t.27.json | filecheck %s --check-prefix=ALIAS27 --match-full-lines
# RUN: tilefoundry analyze %s:TestRepartitionFollowsIndependentSplitCoordinatesGmem0 %t.28.json --compute-cost --memory --json
# RUN: json_facts %t.28.json | filecheck %s --check-prefix=ALIAS28 --match-full-lines
# RUN: tilefoundry analyze %s:TestReshardTransposeRequiresDataMovementGmem0 %t.29.json --compute-cost --memory --json
# RUN: json_facts %t.29.json | filecheck %s --check-prefix=ALIAS29 --match-full-lines
# RUN: tilefoundry analyze %s:TestReshardTransposeRequiresDataMovementRmem0 %t.30.json --compute-cost --memory --json
# RUN: json_facts %t.30.json | filecheck %s --check-prefix=ALIAS30 --match-full-lines
# RUN: tilefoundry analyze %s:TestReshardTransposeRequiresDataMovementSmem0 %t.31.json --compute-cost --memory --json
# RUN: json_facts %t.31.json | filecheck %s --check-prefix=ALIAS31 --match-full-lines

# ALIAS0: $.functions[0].calls[0].memory.operands length = 2
# ALIAS0: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS0: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS0: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS0: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS0: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS0: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS1: $.functions[0].calls[0].memory.operands length = 2
# ALIAS1: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS1: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS1: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS1: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS1: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS1: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS2: $.functions[0].calls[0].memory.operands length = 2
# ALIAS2: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS2: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS2: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS2: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS2: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS2: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS3: $.functions[0].calls[0].memory.operands length = 2
# ALIAS3: $.functions[0].calls[0].memory.operands[0].read = 256
# ALIAS3: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS3: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS3: $.functions[0].calls[0].memory.operands[1].write = 256
# ALIAS3: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS3: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS3: $.functions[0].function_records.memory.lifetimes[1].binding = "result"
# ALIAS4: $.functions[0].calls[0].memory.operands length = 2
# ALIAS4: $.functions[0].calls[0].memory.operands[0].read = 256
# ALIAS4: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS4: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS4: $.functions[0].calls[0].memory.operands[1].write = 256
# ALIAS4: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS4: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS4: $.functions[0].function_records.memory.lifetimes[1].binding = "result"
# ALIAS5: $.functions[0].calls[0].memory.operands length = 2
# ALIAS5: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS5: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS5: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS5: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS5: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS5: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS6: $.functions[0].calls[0].memory.operands length = 2
# ALIAS6: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS6: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS6: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS6: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS6: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS6: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS7: $.functions[0].calls[0].memory.operands length = 2
# ALIAS7: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS7: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS7: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS7: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS7: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS7: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS8: $.functions[0].calls[0].memory.operands length = 2
# ALIAS8: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS8: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS8: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS8: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS8: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS8: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS9: $.functions[0].calls[0].memory.operands length = 2
# ALIAS9: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS9: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS9: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS9: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS9: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS9: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS10: $.functions[0].calls[0].memory.operands length = 2
# ALIAS10: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS10: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS10: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS10: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS10: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS10: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS11: $.functions[0].calls[0].memory.operands length = 2
# ALIAS11: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS11: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS11: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS11: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS11: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS11: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS12: $.functions[0].calls[0].memory.operands length = 2
# ALIAS12: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS12: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS12: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS12: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS12: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS12: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS13: $.functions[0].calls[0].memory.operands length = 2
# ALIAS13: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS13: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS13: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS13: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS13: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS13: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS14: $.functions[0].calls[0].memory.operands length = 2
# ALIAS14: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS14: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS14: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS14: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS14: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS14: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS15: $.functions[0].calls[0].memory.operands length = 2
# ALIAS15: $.functions[0].calls[0].memory.operands[0].read = 128
# ALIAS15: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS15: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS15: $.functions[0].calls[0].memory.operands[1].write = 128
# ALIAS15: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS15: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS15: $.functions[0].function_records.memory.lifetimes[1].binding = "result"
# ALIAS16: $.functions[0].calls[0].memory.operands length = 2
# ALIAS16: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS16: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS16: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS16: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS16: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS16: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS17: $.functions[0].calls[0].memory.operands length = 2
# ALIAS17: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS17: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS17: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS17: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS17: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS17: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS18: $.functions[0].calls[0].memory.operands length = 2
# ALIAS18: $.functions[0].calls[0].memory.operands[0].read = 128
# ALIAS18: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS18: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS18: $.functions[0].calls[0].memory.operands[1].write = 128
# ALIAS18: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS18: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS18: $.functions[0].function_records.memory.lifetimes[1].binding = "result"
# ALIAS19: $.functions[0].calls[0].memory.operands length = 2
# ALIAS19: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS19: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS19: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS19: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS19: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS19: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS20: $.functions[0].calls[0].memory.operands length = 2
# ALIAS20: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS20: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS20: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS20: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS20: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS20: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS21: $.functions[0].calls[0].memory.operands length = 2
# ALIAS21: $.functions[0].calls[0].memory.operands[0].read = 128
# ALIAS21: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS21: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS21: $.functions[0].calls[0].memory.operands[1].write = 128
# ALIAS21: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS21: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS21: $.functions[0].function_records.memory.lifetimes[1].binding = "result"
# ALIAS22: $.functions[0].calls[0].memory.operands length = 2
# ALIAS22: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS22: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS22: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS22: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS22: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS22: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS23: $.functions[0].calls[0].memory.operands length = 2
# ALIAS23: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS23: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS23: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS23: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS23: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS23: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS24: $.functions[0].calls[0].memory.operands length = 2
# ALIAS24: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS24: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS24: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS24: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS24: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS24: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS25: $.functions[0].calls[0].memory.operands length = 2
# ALIAS25: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS25: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS25: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS25: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS25: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS25: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS26: $.functions[0].calls[0].memory.operands length = 2
# ALIAS26: $.functions[0].calls[0].memory.operands[0].read = 128
# ALIAS26: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS26: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS26: $.functions[0].calls[0].memory.operands[1].write = 128
# ALIAS26: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS26: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS26: $.functions[0].function_records.memory.lifetimes[1].binding = "result"
# ALIAS27: $.functions[0].calls[0].memory.operands length = 2
# ALIAS27: $.functions[0].calls[0].memory.operands[0].read = 64
# ALIAS27: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS27: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS27: $.functions[0].calls[0].memory.operands[1].write = 64
# ALIAS27: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS27: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS27: $.functions[0].function_records.memory.lifetimes[1].binding = "result"
# ALIAS28: $.functions[0].calls[0].memory.operands length = 2
# ALIAS28: $.functions[0].calls[0].memory.operands[0].read = 0
# ALIAS28: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS28: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS28: $.functions[0].calls[0].memory.operands[1].write = 0
# ALIAS28: $.functions[0].function_records.memory.lifetimes length = 1
# ALIAS28: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS29: $.functions[0].calls[0].memory.operands length = 2
# ALIAS29: $.functions[0].calls[0].memory.operands[0].read = 64
# ALIAS29: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS29: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS29: $.functions[0].calls[0].memory.operands[1].write = 64
# ALIAS29: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS29: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS29: $.functions[0].function_records.memory.lifetimes[1].binding = "result"
# ALIAS30: $.functions[0].calls[0].memory.operands length = 2
# ALIAS30: $.functions[0].calls[0].memory.operands[0].read = 64
# ALIAS30: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS30: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS30: $.functions[0].calls[0].memory.operands[1].write = 64
# ALIAS30: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS30: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS30: $.functions[0].function_records.memory.lifetimes[1].binding = "result"
# ALIAS31: $.functions[0].calls[0].memory.operands length = 2
# ALIAS31: $.functions[0].calls[0].memory.operands[0].read = 64
# ALIAS31: $.functions[0].calls[0].memory.operands[0].write = 0
# ALIAS31: $.functions[0].calls[0].memory.operands[1].read = 0
# ALIAS31: $.functions[0].calls[0].memory.operands[1].write = 64
# ALIAS31: $.functions[0].function_records.memory.lifetimes length = 2
# ALIAS31: $.functions[0].function_records.memory.lifetimes[0].binding = "x0"
# ALIAS31: $.functions[0].function_records.memory.lifetimes[1].binding = "result"

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 64)))
class TestBroadcastRegistersAliasInAnotherNotation0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', (8 @ thread.b, 4), 'rmem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8, 2, 2), (4, 2, 1)), attrs=(B(), S(0)), mesh=Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 4)))
class TestBroadcastSplitAliasFollowsStorageGmem0:
    thread = Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))

    @func
    def run(x0: Tensor[(64,), 'f32', ShardLayout(layout=Layout((4, 16), (16, 1)), attrs=(B(),), mesh=thread)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 16), (16, 1)), attrs=(S(0),), mesh=Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 4)))
class TestBroadcastSplitAliasFollowsStorageGmem1:
    thread = Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))

    @func
    def run(x0: Tensor[(64,), 'f32', (4 @ thread.unit, 16)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 16), (16, 1)), attrs=(B(),), mesh=Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 4)))
class TestBroadcastSplitAliasFollowsStorageRmem0:
    thread = Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))

    @func
    def run(x0: Tensor[(64,), 'f32', ShardLayout(layout=Layout((4, 16), (16, 1)), attrs=(B(),), mesh=thread), 'rmem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 16), (0, 1)), attrs=(S(0),), mesh=Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 4)))
class TestBroadcastSplitAliasFollowsStorageRmem1:
    thread = Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))

    @func
    def run(x0: Tensor[(64,), 'f32', ((4 @ thread.unit, 16), (0, 1)), 'rmem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 16), (16, 1)), attrs=(B(),), mesh=Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class TestCompactFactoredLayoutsAliasGmem0:

    @func
    def run(x0: Tensor[(64,), 'f32']):
        result = tf.reshard(x0, layout=Layout(((8, 8),), ((8, 1),)), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class TestCompactFactoredLayoutsAliasGmem1:

    @func
    def run(x0: Tensor[(64,), 'f32', Layout(((8, 8),), ((8, 1),))]):
        result = tf.reshard(x0, layout=Layout((64,), (1,)), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class TestCompactFactoredLayoutsAliasRmem0:

    @func
    def run(x0: Tensor[(64,), 'f32', 'rmem']):
        result = tf.reshard(x0, layout=Layout(((8, 8),), ((8, 1),)), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class TestCompactFactoredLayoutsAliasRmem1:

    @func
    def run(x0: Tensor[(64,), 'f32', Layout(((8, 8),), ((8, 1),)), 'rmem']):
        result = tf.reshard(x0, layout=Layout((64,), (1,)), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class TestCompactFactoredLayoutsAliasSmem0:

    @func
    def run(x0: Tensor[(64,), 'f32', 'smem']):
        result = tf.reshard(x0, layout=Layout(((8, 8),), ((8, 1),)), storage='smem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class TestCompactFactoredLayoutsAliasSmem1:

    @func
    def run(x0: Tensor[(64,), 'f32', Layout(((8, 8),), ((8, 1),)), 'smem']):
        result = tf.reshard(x0, layout=Layout((64,), (1,)), storage='smem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 128),))
class TestLargeGmemFactorizationAliasesSource0:

    @func
    def run(x0: Tensor[(1, 2048, 8192), 'f32', ((1, 2048, 8192), (16777216, 8192, 1))]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((1, 2048, 128, 64), (16777216, 8192, 64, 1)), attrs=(S(2),), mesh=Mesh((Topology('cta', 128),), layout=(128,), names=('tile',))), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 128),))
class TestLargeGmemFactorizationAliasesSource1:
    cta = Mesh((Topology('cta', 128),), layout=(128,), names=('tile',))

    @func
    def run(x0: Tensor[(1, 2048, 8192), 'f32', ((1, 2048, 128 @ cta.tile, 64), (16777216, 8192, 64, 1))]):
        result = tf.reshard(x0, layout=Layout((1, 2048, 8192), (16777216, 8192, 1)), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 4)))
class TestPrivateSplitFactorizationsAlias0:
    thread = Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))

    @func
    def run(x0: Tensor[(64,), 'f32', ((4 @ thread.unit, 16), (0, 1)), 'rmem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((1, 4, 8, 2), (0, 0, 2, 1)), attrs=(S(1),), mesh=Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadOtherThreadsGmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', (4 @ thread.a, 8 @ thread.b)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (8, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology('thread', 64),), layout=ComposedLayout(inner=None, offset=32, outer=Layout((4, 8), (8, 1))), names=('a', 'b'))), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadOtherThreadsRmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', ((4 @ thread.a, 8 @ thread.b), (0, 0)), 'rmem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (0, 0)), attrs=(S(0), S(1)), mesh=Mesh((Topology('thread', 64),), layout=ComposedLayout(inner=None, offset=32, outer=Layout((4, 8), (8, 1))), names=('a', 'b'))), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadOtherThreadsSmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', (4 @ thread.a, 8 @ thread.b), 'smem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (8, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology('thread', 64),), layout=ComposedLayout(inner=None, offset=32, outer=Layout((4, 8), (8, 1))), names=('a', 'b'))), storage='smem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 64), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameNumberingOnCtasGmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', (4 @ thread.a, 8 @ thread.b)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (8, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology('cta', 64),), layout=(4, 8), names=('a', 'b'))), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 64), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameNumberingOnCtasRmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', ((4 @ thread.a, 8 @ thread.b), (0, 0)), 'rmem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (0, 0)), attrs=(S(0), S(1)), mesh=Mesh((Topology('cta', 64),), layout=(4, 8), names=('a', 'b'))), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 64), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameNumberingOnCtasSmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', (4 @ thread.a, 8 @ thread.b), 'smem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (8, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology('cta', 64),), layout=(4, 8), names=('a', 'b'))), storage='smem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsReorderedGmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', (4 @ thread.a, 8 @ thread.b)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (8, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology('thread', 64),), layout=Layout((4, 8), (1, 4)), names=('a', 'b'))), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsReorderedRmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', ((4 @ thread.a, 8 @ thread.b), (0, 0)), 'rmem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (0, 0)), attrs=(S(0), S(1)), mesh=Mesh((Topology('thread', 64),), layout=Layout((4, 8), (1, 4)), names=('a', 'b'))), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsReorderedSmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', (4 @ thread.a, 8 @ thread.b), 'smem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (8, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology('thread', 64),), layout=Layout((4, 8), (1, 4)), names=('a', 'b'))), storage='smem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsWithAZeroOffsetGmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', (4 @ thread.a, 8 @ thread.b)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (8, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology('thread', 64),), layout=ComposedLayout(inner=None, offset=0, outer=Layout((4, 8), (8, 1))), names=('a', 'b'))), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsWithAZeroOffsetRmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', ((4 @ thread.a, 8 @ thread.b), (0, 0)), 'rmem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (0, 0)), attrs=(S(0), S(1)), mesh=Mesh((Topology('thread', 64),), layout=ComposedLayout(inner=None, offset=0, outer=Layout((4, 8), (8, 1))), names=('a', 'b'))), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 64)))
class TestRegistersAliasOnlyWhereEachElementKeepsItsThreadTheSameThreadsWithAZeroOffsetSmem0:
    thread = Mesh((Topology('thread', 64),), layout=(4, 8), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', (4 @ thread.a, 8 @ thread.b), 'smem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 8), (8, 1)), attrs=(S(0), S(1)), mesh=Mesh((Topology('thread', 64),), layout=ComposedLayout(inner=None, offset=0, outer=Layout((4, 8), (8, 1))), names=('a', 'b'))), storage='smem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 16)))
class TestRegistersMoveWhenTheMeshAxesTradeModes0:
    thread = Mesh((Topology('thread', 16),), layout=(4, 4), names=('a', 'b'))

    @func
    def run(x0: Tensor[(32,), 'f32', (4 @ thread.a, 4 @ thread.b, 2), 'rmem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 4, 2), (8, 2, 1)), attrs=(S(1), S(0)), mesh=Mesh((Topology('thread', 16),), layout=(4, 4), names=('a', 'b'))), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1), Topology('thread', 4)))
class TestRegistersMoveWithinAThread0:
    thread = Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))

    @func
    def run(x0: Tensor[(16,), 'f32', (4 @ thread.unit, 2, 2), 'rmem']):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((4, 2, 2), (4, 1, 2)), attrs=(S(0),), mesh=Mesh((Topology('thread', 4),), layout=(4,), names=('unit',))), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 8),))
class TestRepartitionFollowsIndependentSplitCoordinatesGmem0:
    cta = Mesh((Topology('cta', 4),), layout=(4,), names=('tile',))

    @func
    def run(x0: Tensor[(64,), 'f32', (4 @ cta.tile, 16)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8, 8), (8, 1)), attrs=(S(0),), mesh=Mesh((Topology('cta', 8),), layout=(8,), names=('tile',))), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class TestReshardTransposeRequiresDataMovementGmem0:

    @func
    def run(x0: Tensor[(4, 4), 'f32']):
        result = tf.reshard(x0, layout=Layout((4, 4), (1, 4)), storage='gmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class TestReshardTransposeRequiresDataMovementRmem0:

    @func
    def run(x0: Tensor[(4, 4), 'f32', 'rmem']):
        result = tf.reshard(x0, layout=Layout((4, 4), (1, 4)), storage='rmem')
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'), topologies=(Topology('cta', 1),))
class TestReshardTransposeRequiresDataMovementSmem0:

    @func
    def run(x0: Tensor[(4, 4), 'f32', 'smem']):
        result = tf.reshard(x0, layout=Layout((4, 4), (1, 4)), storage='smem')
        return result
