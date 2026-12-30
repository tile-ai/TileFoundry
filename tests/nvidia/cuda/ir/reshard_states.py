# RUN: roundtrip %s:TestBitcastKeepingTheLayoutKeepsASourceOffsetOffsetStatedAgain0
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutKeepsASourceOffsetOffsetStatedAgain0 | filecheck %s --check-prefix=STATE0
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore0After00 | filecheck %s --check-prefix=STATE1
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore1After10 | filecheck %s --check-prefix=STATE2
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore12After120 | filecheck %s --check-prefix=STATE3
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore18After180 | filecheck %s --check-prefix=STATE4
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore24After240 | filecheck %s --check-prefix=STATE5
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore5After50 | filecheck %s --check-prefix=STATE6
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore6After60 | filecheck %s --check-prefix=STATE7
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore8After80 | filecheck %s --check-prefix=STATE8
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore9After90 | filecheck %s --check-prefix=STATE9
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutReadsAPlainEndAsBroadcastPlainSourceToVarying0 | filecheck %s --check-prefix=STATE10
# RUN: tilefoundry analyze %s:TestBitcastKeepingTheLayoutReadsAPlainEndAsBroadcastVaryingSourceToPlain0 | filecheck %s --check-prefix=STATE11
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore0After0Cta40 | filecheck %s --check-prefix=STATE12
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore0After0Gpu10 | filecheck %s --check-prefix=STATE13
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore0After0Gpu40 | filecheck %s --check-prefix=STATE14
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore1After1Cta40 | filecheck %s --check-prefix=STATE15
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore1After1Gpu10 | filecheck %s --check-prefix=STATE16
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore1After1Gpu40 | filecheck %s --check-prefix=STATE17
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore10After10Cta40 | filecheck %s --check-prefix=STATE18
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore10After10Gpu10 | filecheck %s --check-prefix=STATE19
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore10After10Gpu40 | filecheck %s --check-prefix=STATE20
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore11After11Cta40 | filecheck %s --check-prefix=STATE21
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore11After11Gpu10 | filecheck %s --check-prefix=STATE22
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore11After11Gpu40 | filecheck %s --check-prefix=STATE23
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore12After12Cta40 | filecheck %s --check-prefix=STATE24
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore12After12Gpu10 | filecheck %s --check-prefix=STATE25
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore12After12Gpu40 | filecheck %s --check-prefix=STATE26
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore15After15Cta40 | filecheck %s --check-prefix=STATE27
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore15After15Gpu10 | filecheck %s --check-prefix=STATE28
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore15After15Gpu40 | filecheck %s --check-prefix=STATE29
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore16After16Cta40 | filecheck %s --check-prefix=STATE30
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore16After16Gpu10 | filecheck %s --check-prefix=STATE31
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore16After16Gpu40 | filecheck %s --check-prefix=STATE32
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore17After17Cta40 | filecheck %s --check-prefix=STATE33
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore17After17Gpu10 | filecheck %s --check-prefix=STATE34
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore17After17Gpu40 | filecheck %s --check-prefix=STATE35
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore18After18Cta40 | filecheck %s --check-prefix=STATE36
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore18After18Gpu10 | filecheck %s --check-prefix=STATE37
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore18After18Gpu40 | filecheck %s --check-prefix=STATE38
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore2After2Cta40 | filecheck %s --check-prefix=STATE39
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore2After2Gpu10 | filecheck %s --check-prefix=STATE40
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore2After2Gpu40 | filecheck %s --check-prefix=STATE41
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore20After20Cta40 | filecheck %s --check-prefix=STATE42
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore20After20Gpu10 | filecheck %s --check-prefix=STATE43
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore20After20Gpu40 | filecheck %s --check-prefix=STATE44
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore21After21Cta40 | filecheck %s --check-prefix=STATE45
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore21After21Gpu10 | filecheck %s --check-prefix=STATE46
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore21After21Gpu40 | filecheck %s --check-prefix=STATE47
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore22After22Cta40 | filecheck %s --check-prefix=STATE48
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore22After22Gpu10 | filecheck %s --check-prefix=STATE49
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore22After22Gpu40 | filecheck %s --check-prefix=STATE50
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore24After24Cta40 | filecheck %s --check-prefix=STATE51
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore24After24Gpu10 | filecheck %s --check-prefix=STATE52
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore24After24Gpu40 | filecheck %s --check-prefix=STATE53
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore5After5Cta40 | filecheck %s --check-prefix=STATE54
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore5After5Gpu10 | filecheck %s --check-prefix=STATE55
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore6After6Cta40 | filecheck %s --check-prefix=STATE56
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore6After6Gpu10 | filecheck %s --check-prefix=STATE57
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore6After6Gpu40 | filecheck %s --check-prefix=STATE58
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore7After7Cta40 | filecheck %s --check-prefix=STATE59
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore7After7Gpu10 | filecheck %s --check-prefix=STATE60
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore7After7Gpu40 | filecheck %s --check-prefix=STATE61
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore8After8Gpu10 | filecheck %s --check-prefix=STATE62
# RUN: tilefoundry analyze %s:TestReshardPartialAdmissionBefore9After9Gpu10 | filecheck %s --check-prefix=STATE63

# STATE0: result =
# STATE0: # {{Tensor\[.*?, "[^"\n]+", \(8,\)\ \+\ 4(?:, "[^"\n]+")?\]}}{{$}}
# STATE0-NEXT: return result
# STATE1: result =
# STATE1: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE1-NEXT: return result
# STATE2: result =
# STATE2: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE2-NEXT: return result
# STATE3: result =
# STATE3: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE3-NEXT: return result
# STATE4: result =
# STATE4: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("sum"\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE4-NEXT: return result
# STATE5: result =
# STATE5: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("max"\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE5-NEXT: return result
# STATE6: result =
# STATE6: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE6-NEXT: return result
# STATE7: result =
# STATE7: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE7-NEXT: return result
# STATE8: result =
# STATE8: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("sum"\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE8-NEXT: return result
# STATE9: result =
# STATE9: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("max"\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE9-NEXT: return result
# STATE10: result =
# STATE10: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE10-NEXT: return result
# STATE11: result =
# STATE11: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE11-NEXT: return result
# STATE12: result =
# STATE12: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE12-NEXT: return result
# STATE13: result =
# STATE13: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE13-NEXT: return result
# STATE14: result =
# STATE14: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE14-NEXT: return result
# STATE15: result =
# STATE15: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE15-NEXT: return result
# STATE16: result =
# STATE16: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE16-NEXT: return result
# STATE17: result =
# STATE17: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE17-NEXT: return result
# STATE18: result =
# STATE18: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE18-NEXT: return result
# STATE19: result =
# STATE19: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE19-NEXT: return result
# STATE20: result =
# STATE20: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE20-NEXT: return result
# STATE21: result =
# STATE21: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE21-NEXT: return result
# STATE22: result =
# STATE22: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE22-NEXT: return result
# STATE23: result =
# STATE23: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE23-NEXT: return result
# STATE24: result =
# STATE24: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE24-NEXT: return result
# STATE25: result =
# STATE25: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE25-NEXT: return result
# STATE26: result =
# STATE26: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE26-NEXT: return result
# STATE27: result =
# STATE27: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE27-NEXT: return result
# STATE28: result =
# STATE28: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE28-NEXT: return result
# STATE29: result =
# STATE29: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE29-NEXT: return result
# STATE30: result =
# STATE30: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE30-NEXT: return result
# STATE31: result =
# STATE31: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE31-NEXT: return result
# STATE32: result =
# STATE32: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE32-NEXT: return result
# STATE33: result =
# STATE33: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE33-NEXT: return result
# STATE34: result =
# STATE34: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE34-NEXT: return result
# STATE35: result =
# STATE35: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE35-NEXT: return result
# STATE36: result =
# STATE36: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("sum"\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE36-NEXT: return result
# STATE37: result =
# STATE37: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("sum"\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE37-NEXT: return result
# STATE38: result =
# STATE38: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("sum"\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE38-NEXT: return result
# STATE39: result =
# STATE39: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE39-NEXT: return result
# STATE40: result =
# STATE40: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE40-NEXT: return result
# STATE41: result =
# STATE41: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE41-NEXT: return result
# STATE42: result =
# STATE42: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE42-NEXT: return result
# STATE43: result =
# STATE43: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE43-NEXT: return result
# STATE44: result =
# STATE44: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE44-NEXT: return result
# STATE45: result =
# STATE45: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE45-NEXT: return result
# STATE46: result =
# STATE46: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE46-NEXT: return result
# STATE47: result =
# STATE47: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE47-NEXT: return result
# STATE48: result =
# STATE48: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE48-NEXT: return result
# STATE49: result =
# STATE49: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE49-NEXT: return result
# STATE50: result =
# STATE50: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE50-NEXT: return result
# STATE51: result =
# STATE51: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("max"\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE51-NEXT: return result
# STATE52: result =
# STATE52: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("max"\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE52-NEXT: return result
# STATE53: result =
# STATE53: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("max"\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE53-NEXT: return result
# STATE54: result =
# STATE54: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE54-NEXT: return result
# STATE55: result =
# STATE55: # {{(?:Tensor\[\(8,\), "[^"\n]+"(?:, "[^"\n]+")?\]|Tensor\[.*?, "[^"\n]+", \(8,\)(?:, "[^"\n]+")?\])}}{{$}}
# STATE55-NEXT: return result
# STATE56: result =
# STATE56: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE56-NEXT: return result
# STATE57: result =
# STATE57: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE57-NEXT: return result
# STATE58: result =
# STATE58: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(V\(\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE58-NEXT: return result
# STATE59: result =
# STATE59: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("cta",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE59-NEXT: return result
# STATE60: result =
# STATE60: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE60-NEXT: return result
# STATE61: result =
# STATE61: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(S\(0\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 4\),\),\ layout=\(4,\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE61-NEXT: return result
# STATE62: result =
# STATE62: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("sum"\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE62-NEXT: return result
# STATE63: result =
# STATE63: # {{Tensor\[.*?, "[^"\n]+", ShardLayout\(\ layout=Layout\(\(8,\),\ \(1,\)\),\ attrs=\(P\("max"\),\),\ mesh=Mesh\(\(Topology\("gpu",\ 1\),\),\ layout=Layout\(\(1,\),\ \(1,\)\)\),\ \)(?:, "[^"\n]+")?\]}}{{$}}
# STATE63-NEXT: return result

# RUN: not as_script %s:TestBitcastKeepingTheLayoutKeepsASourceOffsetOffsetDropped0 2>&1 | filecheck %s --check-prefix=API0
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore10After100 2>&1 | filecheck %s --check-prefix=API1
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore11After110 2>&1 | filecheck %s --check-prefix=API2
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore13After130 2>&1 | filecheck %s --check-prefix=API3
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore14After140 2>&1 | filecheck %s --check-prefix=API4
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore15After150 2>&1 | filecheck %s --check-prefix=API5
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore16After160 2>&1 | filecheck %s --check-prefix=API6
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore17After170 2>&1 | filecheck %s --check-prefix=API7
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore19After190 2>&1 | filecheck %s --check-prefix=API8
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore2After20 2>&1 | filecheck %s --check-prefix=API9
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore20After200 2>&1 | filecheck %s --check-prefix=API10
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore21After210 2>&1 | filecheck %s --check-prefix=API11
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore22After220 2>&1 | filecheck %s --check-prefix=API12
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore23After230 2>&1 | filecheck %s --check-prefix=API13
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore3After30 2>&1 | filecheck %s --check-prefix=API14
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore4After40 2>&1 | filecheck %s --check-prefix=API15
# RUN: not as_script %s:TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore7After70 2>&1 | filecheck %s --check-prefix=API16
# RUN: not as_script %s:TestBitcastKeepingTheLayoutReadsAPlainEndAsBroadcastOtherAddressLayout0 2>&1 | filecheck %s --check-prefix=API17
# RUN: not as_script %s:TestBitcastKeepingTheLayoutReadsAPlainEndAsBroadcastOtherMesh0 2>&1 | filecheck %s --check-prefix=API18
# RUN: not as_script %s:TestReshardPartialAdmissionBefore13After13Cta40 2>&1 | filecheck %s --check-prefix=API19
# RUN: not as_script %s:TestReshardPartialAdmissionBefore13After13Gpu10 2>&1 | filecheck %s --check-prefix=API20
# RUN: not as_script %s:TestReshardPartialAdmissionBefore13After13Gpu40 2>&1 | filecheck %s --check-prefix=API21
# RUN: not as_script %s:TestReshardPartialAdmissionBefore14After14Cta40 2>&1 | filecheck %s --check-prefix=API22
# RUN: not as_script %s:TestReshardPartialAdmissionBefore14After14Gpu10 2>&1 | filecheck %s --check-prefix=API23
# RUN: not as_script %s:TestReshardPartialAdmissionBefore14After14Gpu40 2>&1 | filecheck %s --check-prefix=API24
# RUN: not as_script %s:TestReshardPartialAdmissionBefore19After19Cta40 2>&1 | filecheck %s --check-prefix=API25
# RUN: not as_script %s:TestReshardPartialAdmissionBefore19After19Gpu10 2>&1 | filecheck %s --check-prefix=API26
# RUN: not as_script %s:TestReshardPartialAdmissionBefore19After19Gpu40 2>&1 | filecheck %s --check-prefix=API27
# RUN: not as_script %s:TestReshardPartialAdmissionBefore23After23Cta40 2>&1 | filecheck %s --check-prefix=API28
# RUN: not as_script %s:TestReshardPartialAdmissionBefore23After23Gpu10 2>&1 | filecheck %s --check-prefix=API29
# RUN: not as_script %s:TestReshardPartialAdmissionBefore23After23Gpu40 2>&1 | filecheck %s --check-prefix=API30
# RUN: not as_script %s:TestReshardPartialAdmissionBefore3After3Cta40 2>&1 | filecheck %s --check-prefix=API31
# RUN: not as_script %s:TestReshardPartialAdmissionBefore3After3Gpu10 2>&1 | filecheck %s --check-prefix=API32
# RUN: not as_script %s:TestReshardPartialAdmissionBefore3After3Gpu40 2>&1 | filecheck %s --check-prefix=API33
# RUN: not as_script %s:TestReshardPartialAdmissionBefore4After4Cta40 2>&1 | filecheck %s --check-prefix=API34
# RUN: not as_script %s:TestReshardPartialAdmissionBefore4After4Gpu10 2>&1 | filecheck %s --check-prefix=API35
# RUN: not as_script %s:TestReshardPartialAdmissionBefore4After4Gpu40 2>&1 | filecheck %s --check-prefix=API36
# RUN: not as_script %s:TestReshardPartialAdmissionBefore5After5Gpu40 2>&1 | filecheck %s --check-prefix=API37
# RUN: not as_script %s:TestReshardPartialAdmissionBefore8After8Cta40 2>&1 | filecheck %s --check-prefix=API38
# RUN: not as_script %s:TestReshardPartialAdmissionBefore8After8Gpu40 2>&1 | filecheck %s --check-prefix=API39
# RUN: not as_script %s:TestReshardPartialAdmissionBefore9After9Cta40 2>&1 | filecheck %s --check-prefix=API40
# RUN: not as_script %s:TestReshardPartialAdmissionBefore9After9Gpu40 2>&1 | filecheck %s --check-prefix=API41

# API0: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API1: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API2: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API3: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API4: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API5: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API6: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API7: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API8: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API9: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API10: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API11: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API12: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API13: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API14: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API15: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API16: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API17: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API18: {{^}}VerifyError: {{.*}}Bitcast: sharded bitcast requires rmem storage
# API19: {{^}}VerifyError: {{.*}}{{cannot become}}
# API20: {{^}}VerifyError: {{.*}}{{cannot become}}
# API21: {{^}}VerifyError: {{.*}}{{cannot become}}
# API22: {{^}}VerifyError: {{.*}}{{cannot become}}
# API23: {{^}}VerifyError: {{.*}}{{cannot become}}
# API24: {{^}}VerifyError: {{.*}}{{cannot become}}
# API25: {{^}}VerifyError: {{.*}}{{cannot become}}
# API26: {{^}}VerifyError: {{.*}}{{cannot become}}
# API27: {{^}}VerifyError: {{.*}}{{cannot become}}
# API28: {{^}}VerifyError: {{.*}}{{cannot become}}
# API29: {{^}}VerifyError: {{.*}}{{cannot become}}
# API30: {{^}}VerifyError: {{.*}}{{cannot become}}
# API31: {{^}}VerifyError: {{.*}}{{cannot become}}
# API32: {{^}}VerifyError: {{.*}}{{cannot become}}
# API33: {{^}}VerifyError: {{.*}}{{cannot become}}
# API34: {{^}}VerifyError: {{.*}}{{cannot become}}
# API35: {{^}}VerifyError: {{.*}}{{cannot become}}
# API36: {{^}}VerifyError: {{.*}}{{cannot become}}
# API37: {{^}}VerifyError: {{.*}}{{cannot become}}
# API38: {{^}}VerifyError: {{.*}}{{cannot become}}
# API39: {{^}}VerifyError: {{.*}}{{cannot become}}
# API40: {{^}}VerifyError: {{.*}}{{cannot become}}
# API41: {{^}}VerifyError: {{.*}}{{cannot become}}

from __future__ import annotations

from tilefoundry.dsl import *
from tilefoundry_nvidia import cuda


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutKeepsASourceOffsetOffsetDropped0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ComposedLayout(inner=None, offset=4, outer=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore10After100:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore11After110:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore13After130:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore14After140:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore15After150:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore16After160:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore17After170:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore19After190:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore2After20:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore20After200:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore21After210:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore22After220:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore23After230:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore3After30:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore4After40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore7After70:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutReadsAPlainEndAsBroadcastOtherAddressLayout0:

    @func
    def run(x0: Tensor[(8,), 'f32', ((8,), (2,))]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=Mesh((Topology('gpu', 4),), layout=(4,))))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutReadsAPlainEndAsBroadcastOtherMesh0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=Mesh((Topology('gpu', 4),), layout=ComposedLayout(inner=None, offset=0, outer=Layout((2,), (1,)))))]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore13After13Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore13After13Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore13After13Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore14After14Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore14After14Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore14After14Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore19After19Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore19After19Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore19After19Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore23After23Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore23After23Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore23After23Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore3After3Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore3After3Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore3After3Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore4After4Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore4After4Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore4After4Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore5After5Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore8After8Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore8After8Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore9After9Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore9After9Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutKeepsASourceOffsetOffsetStatedAgain0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ComposedLayout(inner=None, offset=4, outer=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))]):
        result = tf.bitcast(x0, layout=ComposedLayout(inner=None, offset=4, outer=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore0After00:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore1After10:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore12After120:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore18After180:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore24After240:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore5After50:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore6After60:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore8After80:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutOnlyDeclaresVaryingCopiesBefore9After90:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutReadsAPlainEndAsBroadcastPlainSourceToVarying0:

    @func
    def run(x0: Tensor[(8,), 'f32']):
        result = tf.bitcast(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=Mesh((Topology('gpu', 4),), layout=(4,))))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestBitcastKeepingTheLayoutReadsAPlainEndAsBroadcastVaryingSourceToPlain0:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.bitcast(x0, layout=(8,))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore0After0Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore0After0Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore0After0Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore1After1Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore1After1Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore1After1Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore10After10Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore10After10Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore10After10Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore11After11Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore11After11Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore11After11Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore12After12Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore12After12Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore12After12Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore15After15Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore15After15Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore15After15Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore16After16Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore16After16Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore16After16Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore17After17Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore17After17Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore17After17Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore18After18Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore18After18Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore18After18Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore2After2Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore2After2Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore2After2Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore20After20Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore20After20Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore20After20Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore21After21Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore21After21Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore21After21Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore22After22Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore22After22Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore22After22Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore24After24Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore24After24Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore24After24Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore5After5Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore5After5Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(B(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore6After6Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore6After6Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore6After6Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore7After7Cta40:
    cta = Mesh((Topology('cta', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=cta)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=cta))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore7After7Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore7After7Gpu40:
    gpu = Mesh((Topology('gpu', 4),), layout=(4,))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(S(0),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore8After8Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('sum'),), mesh=gpu))
        return result


@module(entry='run', target=cuda.Target('nvidia.h200_sxm'))
class TestReshardPartialAdmissionBefore9After9Gpu10:
    gpu = Mesh((Topology('gpu', 1),), layout=Layout((1,), (1,)))

    @func
    def run(x0: Tensor[(8,), 'f32', ShardLayout(layout=Layout((8,), (1,)), attrs=(V(),), mesh=gpu)]):
        result = tf.reshard(x0, layout=ShardLayout(layout=Layout((8,), (1,)), attrs=(P('max'),), mesh=gpu))
        return result
