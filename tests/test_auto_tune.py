import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auto_tune import estimate_noise, recommend
from image_processing import enhance
from evaluation import brightness


def make(mean, spread, noise=0.0, tint=(1.0, 1.0, 1.0), size=(180, 240), seed=0):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.normal(0, 1, size).astype(np.float32), (0, 0), 8)
    base = (base - base.min()) / (base.max() - base.min())
    gray = mean - spread / 2 + base * spread
    img = np.stack([gray * tint[0], gray * tint[1], gray * tint[2]], axis=-1)
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_dark_image_gets_gamma_below_one_and_gets_brighter():
    img = make(45, 70)
    r = recommend(img)
    assert r.cfg.gamma < 1.0
    assert brightness(enhance(img, r.cfg)) > brightness(img)


def test_bright_image_gets_gamma_at_or_above_one():
    assert recommend(make(215, 60)).cfg.gamma >= 1.0


def test_low_contrast_gets_stronger_clahe_than_high_contrast():
    assert recommend(make(120, 60)).cfg.clahe_clip > recommend(make(120, 230)).cfg.clahe_clip


def test_noisy_gets_stronger_denoise_than_clean():
    clean, noisy = recommend(make(120, 150, noise=0.0)), recommend(make(120, 150, noise=14.0))
    assert estimate_noise(cv2.cvtColor(make(120, 150, noise=14.0), cv2.COLOR_BGR2GRAY)) > 6
    assert noisy.cfg.denoise_strength > clean.cfg.denoise_strength or clean.cfg.denoise_method == "none"
    assert noisy.cfg.sharpen_amount <= 0.4


def test_color_kept_by_default_but_hint_given_for_strong_cast():
    img = make(120, 150, tint=(0.9, 0.8, 0.1))
    r = recommend(img)
    assert r.cfg.color_method == "none" and r.color_hint
    assert recommend(img, include_color=True).cfg.color_method != "none"


def test_neutral_image_has_no_color_hint():
    r = recommend(make(120, 150))
    assert r.cfg.color_method == "none" and r.color_hint is None


def test_values_fit_ui_sliders():
    for img in (make(30, 40), make(230, 40), make(120, 200, noise=20), make(120, 200, tint=(0.9, 0.7, 0.05))):
        c = recommend(img, include_color=True).cfg
        assert 1 <= c.denoise_strength <= 3 and 0 <= c.clahe_clip <= 6 and c.clahe_tile in range(4, 17, 2)
        assert 0.4 <= c.gamma <= 2.0 and 0 <= c.sharpen_amount <= 2 and 0.5 <= c.sharpen_sigma <= 4
        assert abs(c.clahe_clip * 2 - round(c.clahe_clip * 2)) < 1e-6
        assert abs(c.sharpen_sigma * 2 - round(c.sharpen_sigma * 2)) < 1e-6


def test_extreme_images_do_not_crash():
    for v in (0, 255):
        recommend(np.full((64, 64, 3), v, np.uint8))
    recommend(np.zeros((2, 2, 3), np.uint8))


def test_auto_color_is_partial_and_keeps_blue_water_blue():
    """ภาพน้ำสีฟ้าเด่น: ค่าแนะนำต้องแก้สีแค่บางส่วน และน้ำต้องยังเป็นโทนน้ำเงิน (ไม่เทา/ม่วง)"""
    img = make(120, 150, tint=(1.0, 0.55, 0.15))
    c = recommend(img, include_color=True).cfg
    assert c.color_method != "none" and 0 < c.color_strength < 1
    out = enhance(img, c)
    b, g, r = out.reshape(-1, 3).mean(axis=0)
    assert b > r * 1.3


def test_color_strength_blend():
    from color_correction import apply_color_correction, gray_world
    img = make(120, 150, tint=(1.0, 0.55, 0.15))
    assert np.array_equal(apply_color_correction(img, "gray_world", 1.0), gray_world(img))
    assert np.array_equal(apply_color_correction(img, "gray_world", 0.0), img)
    half = apply_color_correction(img, "gray_world", 0.5).astype(float)
    mid = (img.astype(float) + gray_world(img).astype(float)) / 2
    assert np.abs(half - mid).max() <= 1.5


def test_guard_limits_amplified_jpeg_blocking():
    """ภาพน้ำเรียบที่เป็น JPEG มีรอยบล็อกจาง: ค่าเริ่มต้นจะขยายรอยบล็อก ระบบตรวจกันต้องลดลงมาให้อยู่ในเกณฑ์"""
    from auto_tune import MAX_ROUGHNESS_GAIN
    rng = np.random.default_rng(3)
    h, w = 192, 256
    g = np.linspace(40, 140, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    g += cv2.resize(rng.normal(0, 1.2, (h // 8, w // 8)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    img = np.stack([g * 1.6, g * 0.9, g * 0.2], axis=-1).clip(0, 255).astype(np.uint8)
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR)
    r = recommend(img)
    assert r.findings["roughness_gain_before_guard"] > MAX_ROUGHNESS_GAIN   # เงื่อนไขตั้งต้น: ระบบตรวจกันต้องได้ทำงานจริง
    assert r.findings["roughness_gain"] <= MAX_ROUGHNESS_GAIN + 0.3
    assert r.cfg.sharpen_amount <= 0.5 and r.cfg.denoise_method == "bilateral"


def test_blurry_image_does_not_get_aggressive_sharpen():
    blurry = cv2.GaussianBlur(make(120, 150), (0, 0), 6)
    assert recommend(blurry).cfg.sharpen_amount <= 0.8


# ---------- Calibration ----------
def test_tuneparams_roundtrip_and_clamping():
    from auto_tune import PARAM_RANGES, TuneParams
    p = TuneParams.from_dict({"target_l": 999, "clahe_scale": -5, "bogus": 1})
    assert p.target_l == PARAM_RANGES["target_l"][1] and p.clahe_scale == PARAM_RANGES["clahe_scale"][0]
    assert TuneParams.from_dict(TuneParams().to_dict()) == TuneParams()


def test_default_params_do_not_change_behavior():
    from auto_tune import TuneParams
    img = make(60, 80, noise=3.0)
    assert recommend(img).cfg == recommend(img, params=TuneParams()).cfg


def test_each_knob_moves_the_output():
    from auto_tune import TuneParams
    dark = make(45, 70)
    assert recommend(dark, params=TuneParams(target_l=138)).cfg.gamma < recommend(dark, params=TuneParams(target_l=102)).cfg.gamma
    assert recommend(make(120, 60), params=TuneParams(clahe_scale=0.5)).cfg.clahe_clip < recommend(make(120, 60)).cfg.clahe_clip
    assert recommend(make(120, 150), params=TuneParams(sharpen_scale=0.4)).cfg.sharpen_amount < recommend(make(120, 150)).cfg.sharpen_amount
    noisy = make(120, 150, noise=6.0)
    assert recommend(noisy, params=TuneParams(noise_scale=2.0)).cfg.denoise_strength >= recommend(noisy).cfg.denoise_strength


def test_load_params_handles_missing_and_broken_files(tmp_path):
    from auto_tune import load_params
    assert load_params(tmp_path / "nope.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert load_params(bad) is None
    good = tmp_path / "good.json"
    good.write_text('{"params": {"target_l": 125}}', encoding="utf-8")
    assert load_params(good).target_l == 125.0


def _make_pairs(tmp_path, n=14):
    raw_dir, ref_dir = tmp_path / "raw", tmp_path / "ref"
    raw_dir.mkdir(); ref_dir.mkdir()
    for i in range(n):
        ref = make(130, 150, seed=i, size=(96, 128))
        rng = np.random.default_rng(100 + i)
        raw = np.clip(ref.astype(np.float32) * np.array([0.9, 0.7, 0.35]) * 0.6 + rng.normal(0, 2, ref.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(raw_dir / f"img{i:02d}.jpg"), raw)       # นามสกุลต่างกันโดยตั้งใจ: ต้องจับคู่ตามชื่อได้
        cv2.imwrite(str(ref_dir / f"IMG{i:02d}.png"), ref)       # ตัวพิมพ์ต่างกันด้วย
    return raw_dir, ref_dir


def test_calibrate_end_to_end_on_synthetic_pairs(tmp_path):
    import calibrate
    from auto_tune import PARAM_RANGES, load_params
    raw_dir, ref_dir = _make_pairs(tmp_path)
    assert len(calibrate.find_pairs(str(raw_dir), str(ref_dir))) == 14
    out = tmp_path / "res"
    res = calibrate.main(["--raw", str(raw_dir), "--ref", str(ref_dir), "--out", str(out), "--trials", "4", "--train-size", "6",
                          "--top-k", "2", "--max-side", "128", "--workers", "1"])
    for f in ("best_params.json", "calibration_log.csv", "calibration_test.csv", "split.json"):
        assert (out / f).exists(), f
    tuned = load_params(out / "best_params.json")
    assert tuned is not None
    for k, (lo, hi) in PARAM_RANGES.items():
        assert lo <= getattr(tuned, k) <= hi
    log = __import__("pandas").read_csv(out / "calibration_log.csv")
    assert len(log) == 5 and log.loc[0, "target_l"] == 118.0          # แถวแรก = ค่าเดิมเสมอ
    split = __import__("json").loads((out / "split.json").read_text(encoding="utf-8"))
    assert not (set(split["train"]) & set(split["test"])) and not (set(split["val"]) & set(split["test"]))
    assert {"Original (ไม่ปรับ)", "Auto: ค่าเดิม", "Auto: ค่าที่จูน"} <= set(res["table"]["method"])


def test_calibrate_is_reproducible(tmp_path):
    import calibrate
    raw_dir, ref_dir = _make_pairs(tmp_path)
    args = ["--raw", str(raw_dir), "--ref", str(ref_dir), "--trials", "3", "--train-size", "6", "--top-k", "2", "--max-side", "128", "--workers", "1"]
    a = calibrate.main(args + ["--out", str(tmp_path / "a")])["params"]
    b = calibrate.main(args + ["--out", str(tmp_path / "b")])["params"]
    assert a == b
