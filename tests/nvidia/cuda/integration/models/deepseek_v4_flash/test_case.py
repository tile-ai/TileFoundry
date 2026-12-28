"""The DeepSeek attention corpus case names both published MLA kernels."""

from tests.nvidia.cuda.models.deepseek_v4_flash.case import ANALYZED_AT, CASE
from tilefoundry_nvidia.cuda.models.deepseek_v4_flash.model import REAL


def test_case_selects_both_mla_kernels():
    assert CASE.selected("analyze") == ("mla_kv_update", "mla_attend")
    assert ANALYZED_AT["ctx_len"] == 96
    assert ANALYZED_AT["ctx_len"] < REAL.max_ctx < REAL.window
