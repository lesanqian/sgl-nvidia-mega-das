# SPDX-License-Identifier: Apache-2.0
"""Check dispatch and weight lifetime on CPU, without compiling GPU code."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def runtime(monkeypatch):
    torch = MagicMock()
    torch.no_grad.return_value = lambda f: f
    torch.cuda.is_current_stream_capturing.return_value = False
    props = NS(gcnArchName="gfx936:sramecc+", multi_processor_count=80)
    torch.cuda.get_device_properties.return_value = props
    gemm = MagicMock()
    gemm.is_prepacked_wo_a.return_value = True
    env = MagicMock()
    env.envs.SGLANG_DSV41_INT8_SERVICE_OPT.get.return_value = False
    quant = MagicMock()
    quant.opt_into_int8_operand.return_value = True
    for name, module in {
        "torch": torch,
        "triton": MagicMock(),
        "triton.language": MagicMock(),
        "triton.language.extra": MagicMock(),
        "sglang.srt.environ": env,
        "sglang.srt.layers.fused_rms_quant": quant,
        "sglang.kernels.ops.gemm.dsv41_int8": gemm,
        "sglang.kernels.ops.attention.deepseek_v4_rope": MagicMock(),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = (
        Path(__file__).resolve().parents[2]
        / "sgl_nvidia_mega/deepseek_v41/gfx936/wo6.py"
    )
    spec = importlib.util.spec_from_file_location("wo6_under_test", path)
    wo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wo)
    w = NS(
        is_cuda=True,
        shape=(8192, 4096),
        device="cuda:0",
        dtype=torch.int8,
        is_contiguous=lambda: True,
        is_inference=lambda: False,
        data_ptr=lambda: 256,
        _version=1,
    )
    attn = NS(
        wo_a=NS(weight=w, weight_scale=None),
        wo_b=NS(input_is_parallel=True),
        freqs_cis=None,
        is_dsv41=True,
        wo_a_int8=True,
        wo_a_fp8=False,
        attn_tp_size=1,
        n_local_groups=8,
        n_local_heads=64,
        head_dim=512,
        qk_rope_head_dim=64,
        o_lora_rank=1024,
        fuse_int8_small_ops=False,
    )
    return wo, attn, torch, gemm


def test_eligibility(runtime):
    wo, attn, torch, _ = runtime
    assert wo.setup(attn, "AB", 27) == (True, True, 27)
    attn.attn_tp_size = 2
    assert wo.setup(attn, "AB", 27) is None
    attn.attn_tp_size = 1
    torch.cuda.get_device_properties.return_value.multi_processor_count = 64
    assert wo.setup(attn, "AB", 27) is None
    with pytest.raises(ValueError):
        wo.setup(attn, "AB", -1)


def test_canonical_alias_and_invalidation(runtime, monkeypatch):
    wo, attn, torch, gemm = runtime
    monkeypatch.setenv("SGLANG_MAGE_GFX936_WO6_SINGLE", "1")
    monkeypatch.setenv("SGLANG_MAGE_GFX936_VERIFY_MULTI", "1")
    w = attn.wo_a.weight
    wo.prepare_weight(attn)
    assert attn._wo6_pack[1] is w
    gemm.prepack_wo_a_weight.assert_not_called()
    gemm.backend().prepare.assert_any_call(
        w, 6, 8, 1024, 4096, 8, 1024, 4325376, 4096, False, "9d22" + "00" * 14
    )
    assert wo.project(attn, NS(shape=(18, 64, 512)), None, (True, True, 27)) is None
    w._version += 1
    assert wo.project(attn, None, None, (True, True, 27)) is None
    wo.prepare_weight(attn)
    assert attn._wo6_pack[3] == 2
    assert gemm.backend().prepare.call_count == 5
    assert set(attn._wo6_pack[2]) == {6, 12, 24, 48, 96}
    for m in (48, 96):
        gemm.backend().prepare.assert_any_call(
            w, m, 8, 1024, 4096, 8, 1024, 4325376, 4096, False, "7922" + "00" * 14
        )
    torch.cuda.is_current_stream_capturing.return_value = True
    with pytest.raises(RuntimeError, match="capture"):
        wo.prepare_weight(attn)
    torch.cuda.is_current_stream_capturing.return_value = False
    gemm.is_prepacked_wo_a.return_value = False
    with pytest.raises(RuntimeError, match="canonical"):
        wo.prepare_weight(attn)


def test_multi_is_opt_in(runtime, monkeypatch):
    wo, attn, _, gemm = runtime
    monkeypatch.delenv("SGLANG_MAGE_GFX936_VERIFY_MULTI", raising=False)
    wo.prepare_weight(attn)
    assert set(attn._wo6_pack[2]) == {6}
    assert wo.project(attn, NS(shape=(12, 64, 512)), None, (True, True, 27)) is None
    gemm.backend().prepare.assert_called_once()


def test_service_requires_single_ab(runtime, monkeypatch):
    wo, attn, _, _ = runtime
    env = sys.modules["sglang.srt.environ"].envs
    env.SGLANG_DSV41_INT8_SERVICE_OPT.get.return_value = True
    attn.fuse_int8_small_ops = True
    attn.fuse_wo_b_int8 = True
    monkeypatch.setenv("SGLANG_MAGE_GFX936_WO6_PACK", "1")
    monkeypatch.setenv("SGLANG_MAGE_GFX936_WO6_SINGLE", "0")
    assert wo.setup(attn, "AB", 27) is None
    monkeypatch.setenv("SGLANG_MAGE_GFX936_WO6_SINGLE", "1")
    assert wo.setup(attn, "AB", 27) == (True, True, 27)
    assert wo.setup(attn, "A", 27) is None
    attn.wo_b.input_is_parallel = False
    assert wo.setup(attn, "AB", 27) is None
