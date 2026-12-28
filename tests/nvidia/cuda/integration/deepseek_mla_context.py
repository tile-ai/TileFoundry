# RUN: as_script %s:DeepseekV4Attention | filecheck %s --check-prefix=INVENTORY
# RUN: tilefoundry analyze %s:DeepseekV4Attention.mla_attend --dim ctx_len=96 | filecheck %s --check-prefix=WINDOW
# RUN: not tilefoundry analyze %s:DeepseekV4Attention.mla_attend --dim ctx_len=1024 2>&1 | filecheck %s --check-prefix=REFUSED

# INVENTORY-NOT: {{^ +def }}
# INVENTORY: def mla_kv_update(
# INVENTORY-NOT: {{^ +def }}
# INVENTORY: def mla_attend(
# INVENTORY-NOT: {{^ +def }}
# WINDOW: kv_cache: Tensor[(1, 96, 1, 512),
# REFUSED: declared over [0, 127] and cannot take 1024

"""MLA's supported context envelope is set by its sliding window."""

from tilefoundry_nvidia.cuda.models.deepseek_v4_flash import model

DeepseekV4Attention = model.DeepseekV4Attention
