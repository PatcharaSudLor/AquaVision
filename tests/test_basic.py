import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from color_correction import gray_world, red_channel_compensation, white_patch
from enhancement import clahe_lab, gamma_correction
from evaluation import evaluate_all, psnr_ssim
from filters import denoise, unsharp_mask
from image_processing import METHODS, PipelineConfig, run_pipeline


@pytest.fixture
def underwater():
    """ภาพจำลองใต้น้ำ: ช่องแดงต่ำมาก ติดโทนเขียวน้ำเงิน"""
    rng = np.random.default_rng(0)
    base = rng.integers(60, 200, (96, 128, 1)).astype(np.float32)
    img = np.concatenate([base * 0.9, base * 0.8, base * 0.15], axis=2)  # B, G, R
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("fn", [gray_world, white_patch, red_channel_compensation,
                                clahe_lab, gamma_correction, denoise, unsharp_mask])
def test_functions_keep_shape_and_dtype(fn, underwater):
    out = fn(underwater)
    assert out.shape == underwater.shape and out.dtype == np.uint8


def test_gray_world_reduces_channel_gap(underwater):
    def gap(im):
        m = im.reshape(-1, 3).mean(axis=0)
        return m.max() - m.min()
    assert gap(gray_world(underwater)) < gap(underwater)


def test_gamma_below_one_brightens(underwater):
    assert gamma_correction(underwater, 0.6).mean() > underwater.mean()


def test_input_not_modified(underwater):
    before = underwater.copy()
    for fn in METHODS.values():
        fn(underwater)
    assert np.array_equal(before, underwater)


def test_pipeline_steps(underwater):
    steps = run_pipeline(underwater, PipelineConfig())
    assert len(steps) == 6 and steps[0][0] == "Original"
    assert all(im.shape == underwater.shape for _, im in steps)


def test_metrics_keys_and_ranges(underwater):
    m = evaluate_all(underwater)
    for k in ("Brightness", "Contrast", "Sharpness", "Entropy", "UCIQE", "UIQM"):
        assert k in m and np.isfinite(m[k])
    assert 0 <= m["Entropy"] <= 8


def test_psnr_ssim_identical(underwater):
    r = psnr_ssim(underwater, underwater)
    assert r["SSIM"] == pytest.approx(1.0)


def test_default_keeps_color(underwater):
    """ค่าเริ่มต้นต้องไม่ปรับสมดุลสี: ค่าเฉลี่ย a,b ใน LAB (ตัวแทนของสี) ต้องแทบไม่เปลี่ยน"""
    import cv2
    assert PipelineConfig().color_method == "none"
    out = run_pipeline(underwater, PipelineConfig())[-1][1]

    def ab(im):
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float64)
        return lab[..., 1].mean() - 128, lab[..., 2].mean() - 128

    (a0, b0), (a1, b1) = ab(underwater), ab(out)
    assert abs(a1 - a0) < 3 and abs(b1 - b0) < 3


def test_explain_pipeline_aligned():
    from descriptions import explain_pipeline
    info = explain_pipeline(PipelineConfig())
    assert len(info) == 6 and info[1]["active"] is False
    assert explain_pipeline(PipelineConfig(color_method="gray_world"))[1]["active"] is True
