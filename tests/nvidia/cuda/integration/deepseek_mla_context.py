# RUN: roundtrip %s:DeepseekV4Attention | filecheck %s --check-prefix=INVENTORY
# RUN: tilefoundry analyze %s:DeepseekV4Attention.mla_attend --dim ctx_len=96 | filecheck %s --check-prefix=WINDOW
# RUN: not tilefoundry analyze %s:DeepseekV4Attention.mla_attend --dim ctx_len=1024 2>&1 | filecheck %s --check-prefix=REFUSED

# INVENTORY-NOT: {{^ +def }}
# INVENTORY: def mla_kv_update(
# INVENTORY-NOT: {{^ +def }}
# INVENTORY: @mla_kv_update.converter('w_kv')
# INVENTORY-NEXT: def _mla_kv_update_converter_w_kv(
# INVENTORY-NOT: {{^ +def }}
# INVENTORY: def mla_attend(
# INVENTORY-NOT: {{^ +def }}
# INVENTORY: @mla_attend.converter('w_q_a')
# INVENTORY-NEXT: def _mla_attend_converter_w_q_a(
# INVENTORY-NOT: {{^ +def }}
# INVENTORY: @mla_attend.converter('w_q_b')
# INVENTORY-NEXT: def _mla_attend_converter_w_q_b(
# INVENTORY-NOT: {{^ +def }}
# INVENTORY: @mla_attend.converter('attn_sink')
# INVENTORY-NEXT: def _mla_attend_converter_attn_sink(
# INVENTORY-NOT: {{^ +def }}
# INVENTORY: @mla_attend.converter('w_o_a')
# INVENTORY-NEXT: def _mla_attend_converter_w_o_a(
# INVENTORY-NOT: {{^ +def }}
# INVENTORY: @mla_attend.converter('w_o_b')
# INVENTORY-NEXT: def _mla_attend_converter_w_o_b(
# INVENTORY-NOT: {{^ +def }}
# WINDOW: kv_cache: Tensor[(1, 96, 1, 512),
# REFUSED: declared over [0, 127] and cannot take 1024

"""MLA's supported context envelope is set by its sliding window."""

from tilefoundry_nvidia.cuda.models.deepseek_v4_flash import model

DeepseekV4Attention = model.DeepseekV4Attention
