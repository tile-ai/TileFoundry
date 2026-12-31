# RUN: roundtrip %s:GqaOnline.gqa_online_attend
# RUN: tilefoundry analyze %s:GqaOnline._ctx_combine %t.analysis1.json --compute-cost --memory --roofline --performance --json
# RUN: json_facts %t.analysis1.json | filecheck %s --check-prefix=CASE0 --match-full-lines
# RUN: tilefoundry analyze %s:GqaOnline._ctx_partials %t.analysis2.json --compute-cost --memory --roofline --performance --json --dim ctx_len=128
# RUN: json_facts %t.analysis2.json | filecheck %s --check-prefix=CASE1 --match-full-lines
# RUN: tilefoundry analyze %s:GqaOnline.gqa_online_attend %t.analysis3.json --compute-cost --memory --roofline --performance --json --dim ctx_len=128
# RUN: json_facts %t.analysis3.json | filecheck %s --check-prefix=CASE2 --match-full-lines
# RUN: tilefoundry analyze %s:GqaOnline.gqa_online_attend --dim ctx_len=4104 > %t.py
# RUN: filecheck %s --check-prefix=SPLIT --input-file %t.py
# RUN: filecheck %s --check-prefix=CONCRETE --input-file %t.py
# RUN: tilefoundry analyze %s:GqaOnline.gqa_online_attend --dim ctx_len=8 | filecheck %s --check-prefix=CARRY

# CARRY-NOT: m_new = tf.max(m, score)
# CARRY: for i in range(8):
# CARRY-NOT: m_new = tf.max(m, score)
# CARRY: m_new = tf.max(m, score)
# CARRY-NEXT: {{[a-zA-Z_][a-zA-Z0-9_]*}} = tf.sub(m, m_new)
# CARRY-NOT: m_new = tf.max(m, score)
# CARRY: l = {{l_[0-9]+}}
# CARRY-NEXT: o = {{o_[0-9]+}}
# CARRY-NEXT: m = m_new
# CARRY-NEXT: k_n = tf.cast(k_new, dtype="f32")
# CARRY-NOT: m_new = tf.max(m, score)

# SPLIT: def gqa_online_attend(
# SPLIT-NEXT: q: Tensor[(1, 1, 32, 128), "bf16"],
# SPLIT-NEXT: k_cache: Tensor[(1, 4104, 4, 128), "bf16"],
# SPLIT-NEXT: v_cache: Tensor[(1, 4104, 4, 128), "bf16"],
# SPLIT-NEXT: k_new: Tensor[(1, 1, 4, 128), "bf16"],
# SPLIT-NEXT: v_new: Tensor[(1, 1, 4, 128), "bf16"]
# SPLIT-NEXT: ) -> Tensor[(1, 1, 32, 128), "bf16"]:
# SPLIT: def _ctx_partials(
# SPLIT: tf.reshape(k_cache, new_shape=(1, 8, 513, 4, 128))
# CONCRETE-NOT: DimVar(
# CONCRETE-NOT: ctx_len

# CASE0: $.functions[0].function_records.memory.peaks length = 1
# CASE0: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE0: $.functions[0].function_records.memory.peaks[0].peak_bytes = 291968

# CASE1: $.functions[0].function_records.memory.peaks length = 1
# CASE1: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE1: $.functions[0].function_records.memory.peaks[0].peak_bytes = 4483072

# CASE2: $.functions[0].function_records.memory.peaks length = 2
# CASE2: $.functions[0].function_records.memory.peaks[0].memory_level = "gmem"
# CASE2: $.functions[0].function_records.memory.peaks[0].peak_bytes = 282688
# CASE2: $.functions[0].function_records.memory.peaks[1].memory_level = "rmem"
# CASE2: $.functions[0].function_records.memory.peaks[1].peak_bytes = 0

"""The GQA decode Module from the core IR tests, declared for a CUDA target."""

from dataclasses import replace

from tests.core.ir.core.Inputs.gqa_decode import GqaOnline
from tilefoundry_nvidia import cuda

GqaOnline = replace(GqaOnline, target=cuda.Target("nvidia.h200_sxm"))
