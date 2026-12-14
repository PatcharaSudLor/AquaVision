"""วิเคราะห์ภาพแล้วแนะนำค่า Pipeline ที่เหมาะกับภาพนั้น (Rule-based ไม่ใช้ AI)

หลักการ: ไล่ตามลำดับเดียวกับ Pipeline และ 'จำลองผลจริง' ทีละขั้น เพื่อให้ขั้นถัดไปวัดจากภาพที่ผ่านขั้นก่อนแล้ว
  1. (ถ้าเปิดใช้) ปรับสมดุลสี   2. ลด Noise ตามระดับ Noise ที่ประมาณได้
  3. CLAHE ตามช่วงความสว่างของภาพ (Contrast ต่ำ -> ใช้แรงขึ้น)
  4. Gamma ตามความสว่างเฉลี่ยหลังขั้น 3 (ให้เข้าใกล้ค่ากลางที่พอเหมาะ โดยไม่ให้ส่วนสว่างไหม้)
  5. Sharpen ตามความคมของภาพและ Noise

ข้อจำกัด: 'ภาพที่สวยที่สุด' เป็นเรื่องความชอบ ค่าที่ได้เป็นจุดเริ่มต้นที่สมเหตุสมผล ไม่ใช่คำตอบสัมบูรณ์
"""
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import cv2
import numpy as np

from color_correction import apply_color_correction
from enhancement import clahe_lab, gamma_luminance
from filters import denoise
from image_processing import PipelineConfig, run_pipeline

TARGET_L = 118.0   # ความสว่างเฉลี่ย (ช่อง L แบบ 8 บิต) ที่ถือว่าพอเหมาะ
RED_STRONG = 0.35  # สัดส่วน R/(ค่าเฉลี่ย G,B) ต่ำกว่านี้ = ช่องแดงหายไปมาก
RED_MILD = 0.60
MAX_ROUGHNESS_GAIN = 2.0  # ยอมให้บริเวณเรียบ 'หยาบขึ้น' ได้ไม่เกินกี่เท่า (Noise/รอยบล็อก JPEG ที่ถูกขยาย)


# ---------- พารามิเตอร์ที่ใช้จูน (Calibration) ----------
@dataclass
class TuneParams:
    """ตัวเลขในกฎที่ calibrate.py จูนจาก Dataset ค่าเริ่มต้นคือค่าที่ผมตั้งไว้เองตอนแรก (พฤติกรรมเดิมทุกอย่าง)"""
    target_l: float = TARGET_L              # ความสว่างเป้าหมาย (ช่อง L 8 บิต)
    gamma_damping: float = 0.85             # ใช้ Gamma ที่คำนวณได้กี่ส่วน (1 = เต็ม, ต่ำ = เบาลง)
    clahe_scale: float = 1.0                # ตัวคูณความแรง CLAHE
    contrast_bias: float = 0.0              # บวกเพิ่มให้ช่วงความสว่างก่อนเลือก CLAHE (+ = มองว่า Contrast ดีขึ้น -> CLAHE เบาลง)
    sharpen_scale: float = 1.0              # ตัวคูณความแรง Sharpen
    noise_scale: float = 1.0                # ความไวต่อ Noise (สูง = ถือว่า Noise มากขึ้น -> ลด Noise แรงขึ้น)
    max_roughness_gain: float = MAX_ROUGHNESS_GAIN  # เกณฑ์ตรวจกัน Noise/รอยบล็อก

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TuneParams":
        """สร้างจาก dict (ข้ามคีย์ที่ไม่รู้จัก และบังคับค่าให้อยู่ในช่วงที่อนุญาต)"""
        known = {f.name for f in fields(cls)}
        out = {}
        for k, v in d.items():
            if k in known:
                lo, hi = PARAM_RANGES[k]
                out[k] = float(min(max(float(v), lo), hi))
        return cls(**out)


# ช่วงค่าที่ calibrate.py จะสุ่มลอง (ต่ำสุด, สูงสุด)
PARAM_RANGES = {
    "target_l": (100.0, 140.0),
    "gamma_damping": (0.4, 1.0),
    "clahe_scale": (0.4, 1.6),
    "contrast_bias": (-40.0, 40.0),
    "sharpen_scale": (0.3, 1.6),
    "noise_scale": (0.5, 2.0),
    "max_roughness_gain": (1.4, 3.0),
}

DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent / "results" / "best_params.json"


def load_params(path=None) -> "TuneParams | None":
    """โหลดพารามิเตอร์ที่จูนแล้วจาก results/best_params.json คืน None ถ้าไม่มีหรืออ่านไม่ได้"""
    path = Path(path) if path else DEFAULT_PARAMS_PATH
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return TuneParams.from_dict(data.get("params", data))
    except (ValueError, OSError, TypeError, KeyError):
        return None


@dataclass
class Recommendation:
    cfg: PipelineConfig
    findings: dict
    reasons: list[str] = field(default_factory=list)
    color_hint: str | None = None


def _round(x: float, step: float) -> float:
    return round(round(x / step) * step, 6)


def _luminance(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]


def estimate_noise(gray: np.ndarray) -> float:
    """ประมาณ Noise (σ, สเกล 0-255) ด้วยวิธีของ Immerkaer (ภาพที่มีลายละเอียดมากอาจได้ค่าสูงกว่าจริงเล็กน้อย)"""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2.0) / 6.0 * np.abs(conv).mean())


def sharpness_norm(gray: np.ndarray, side: int = 640) -> float:
    """Variance of Laplacian บนภาพที่ย่อให้ด้านยาว = side เพื่อไม่ให้ขึ้นกับขนาดภาพ"""
    h, w = gray.shape
    s = side / max(h, w)
    if s < 1.0:
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def flat_mask(gray: np.ndarray) -> np.ndarray:
    """บริเวณเรียบของภาพ (Gradient ต่ำสุด 40%) เช่น น้ำลึก/ท้องฟ้า ซึ่ง Noise และรอยบล็อก JPEG เห็นชัดที่สุด"""
    sm = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    grad = cv2.magnitude(cv2.Sobel(sm, cv2.CV_32F, 1, 0), cv2.Sobel(sm, cv2.CV_32F, 0, 1))
    return grad < np.percentile(grad, 40)


def roughness(gray: np.ndarray, mask: np.ndarray) -> float:
    """ความหยาบละเอียดในบริเวณเรียบ = ส่วนเบี่ยงเบนมาตรฐานของ (ภาพ - ภาพเบลอ)"""
    g = gray.astype(np.float32)
    return float((g - cv2.GaussianBlur(g, (0, 0), 2.0))[mask].std())


def red_ratio(img: np.ndarray) -> float:
    b, g, r = img.reshape(-1, 3).mean(axis=0)
    return float(r / max((g + b) / 2.0, 1e-6))


def recommend(img: np.ndarray, include_color: bool = False, params: TuneParams | None = None) -> Recommendation:
    """วิเคราะห์ภาพ BGR uint8 แล้วคืนค่า PipelineConfig ที่แนะนำ พร้อมเหตุผลเป็นภาษาไทย

    include_color=False (ค่าเริ่มต้น): คงสีเดิมเสมอ แต่จะแจ้งคำแนะนำถ้าภาพติดโทนสีจัด
    include_color=True: เลือกวิธีปรับสมดุลสีให้ด้วยเมื่อช่องแดงหายไปมาก
    params: ตัวเลขในกฎ (ไม่ระบุ = ค่าเริ่มต้นเดิม) ใช้ load_params() เพื่อใช้ค่าที่จูนแล้ว
    """
    P = params or TuneParams()
    reasons: list[str] = []
    cfg = PipelineConfig()
    rr = red_ratio(img)
    findings = {"red_ratio": rr, "brightness": float(_luminance(img).mean())}

    # ---- 1. สี ----
    # ใช้ Gray World แบบผสมบางส่วนเท่านั้น: ภาพใต้น้ำมักมีน้ำสีฟ้าเป็นพื้นที่ส่วนใหญ่ ถ้าแก้เต็มแรงน้ำจะเพี้ยน
    # (ทดสอบกับภาพวาฬฉลามแล้ว Red compensation + Gray World เต็มแรงให้น้ำเทา/ม่วงและมีโทนเหลือง)
    severity = "strong" if rr < RED_STRONG else "mild" if rr < RED_MILD else "none"
    color_hint = None
    if include_color and severity != "none":
        cfg.color_method = "gray_world"
        cfg.color_strength = 0.5 if severity == "strong" else 0.4
        reasons.append(f"ภาพติดโทนเขียว/ฟ้า (แดงเหลือ {rr:.2f} เท่าของเขียว-น้ำเงิน) → แก้สีด้วย Gray World "
                       f"แค่ {cfg.color_strength:.0%} เพื่อให้เนื้อวัตถุอุ่นขึ้นโดยน้ำยังเป็นสีฟ้าธรรมชาติ")
    else:
        cfg.color_method, cfg.color_strength = "none", 1.0
        if severity != "none":
            color_hint = (f"ภาพมีสีน้ำเงิน/เขียวเด่น (แดงเหลือ {rr:.2f} เท่าของเขียว-น้ำเงิน) ค่าแนะนำจึงคงสีเดิมไว้ "
                          f"ถ้าอยากให้วัตถุดูอุ่นขึ้น ติ๊ก “รวมการแก้สีในค่าแนะนำ” หรือเลือก Gray World แล้วลดความแรงลง "
                          f"(ถ้าแก้เต็มแรง น้ำอาจกลายเป็นเทา/ม่วง)")
        else:
            reasons.append("สีของภาพไม่เอนเอียงมาก → คงสีเดิม")
    cur = apply_color_correction(img, cfg.color_method, cfg.color_strength)

    # ---- 2. Noise ----
    gray = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
    sigma = estimate_noise(gray)
    findings["noise"] = sigma
    sigma_eff = sigma * P.noise_scale  # ใช้ตัดสินใจ (แสดงผลยังใช้ σ จริง)
    if sigma_eff < 1.5:
        cfg.denoise_method, cfg.denoise_strength = "none", 1
        reasons.append(f"Noise น้อยมาก (σ≈{sigma:.1f}) → ไม่ลด Noise เพื่อรักษารายละเอียด")
    else:
        cfg.denoise_method = "bilateral"
        cfg.denoise_strength = 1 if sigma_eff < 4 else 2 if sigma_eff < 8 else 3
        level = {1: "เล็กน้อย", 2: "ปานกลาง", 3: "มาก"}[cfg.denoise_strength]
        reasons.append(f"มี Noise {level} (σ≈{sigma:.1f}) → Bilateral ความแรง {cfg.denoise_strength}")
    cur = denoise(cur, cfg.denoise_method, cfg.denoise_strength)

    # ---- 3. CLAHE ----
    lum = _luminance(cur)
    p1, p99 = np.percentile(lum, [1, 99])
    dr = float(p99 - p1)
    findings["dynamic_range"] = dr
    dr_b = dr + P.contrast_bias
    clip = 3.5 if dr_b < 110 else 3.0 if dr_b < 150 else 2.0 if dr_b < 190 else 1.0 if dr_b < 225 else 0.5
    cap = 2.0 if sigma_eff >= 6 else 3.0 if sigma_eff >= 4 else 6.0
    clip = min(clip * P.clahe_scale, cap, 6.0)
    cfg.clahe_clip, cfg.clahe_tile = _round(clip, 0.5), 8
    desc = "ต่ำมาก" if dr < 110 else "ต่ำ" if dr < 150 else "ปานกลาง" if dr < 190 else "ดี"
    note = " (จำกัดไว้เพราะภาพมี Noise)" if clip == cap and cap < 6 else ""
    reasons.append(f"Contrast {desc} (ช่วงความสว่าง {dr:.0f}/255) → CLAHE clip {cfg.clahe_clip:g}{note}")
    cur = clahe_lab(cur, cfg.clahe_clip, cfg.clahe_tile)

    # ---- 4. Gamma ----
    mean_l = float(np.clip(_luminance(cur).mean(), 5.0, 250.0))
    findings["brightness_after_clahe"] = mean_l
    raw = np.log(P.target_l / 255.0) / np.log(mean_l / 255.0)
    gamma = 1.0 + P.gamma_damping * (float(np.clip(raw, 0.55, 1.5)) - 1.0)
    gamma = _round(gamma, 0.05)
    if gamma < 1.0:  # กันส่วนสว่างไหม้
        lum_after = _luminance(cur)
        while gamma < 1.0:
            lut = 255.0 * (lum_after / 255.0) ** gamma
            if (lut >= 250).mean() <= 0.02:
                break
            gamma = _round(gamma + 0.05, 0.05)
    if abs(gamma - 1.0) < 0.1:  # ต่างจากค่ากลางไม่มาก ไม่ต้องปรับ
        gamma = 1.0
    cfg.gamma = gamma
    if gamma < 1.0:
        reasons.append(f"ภาพมืดกว่าที่ควร (ความสว่างเฉลี่ย {mean_l:.0f}/255) → Gamma {gamma:.2f} ดึงส่วนมืดขึ้น")
    elif gamma > 1.0:
        reasons.append(f"ภาพสว่างกว่าที่ควร (ความสว่างเฉลี่ย {mean_l:.0f}/255) → Gamma {gamma:.2f} กดให้พอดี")
    else:
        reasons.append(f"ความสว่างพอเหมาะ ({mean_l:.0f}/255) → ไม่ปรับ Gamma")
    cur = gamma_luminance(cur, gamma) if gamma != 1.0 else cur

    # ---- 5. Sharpen ----
    sharp = sharpness_norm(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    findings["sharpness"] = sharp
    amount = (0.8 if sharp < 250 else 0.5 if sharp < 800 else 0.3) * P.sharpen_scale
    if sigma_eff >= 6:
        amount = min(amount, 0.4)
    cfg.sharpen_amount = _round(float(np.clip(amount, 0.0, 2.0)), 0.1)
    cfg.sharpen_sigma = float(np.clip(_round(1.5 * max(img.shape[:2]) / 1024.0, 0.5), 1.0, 3.0))
    sdesc = "ค่อนข้างเบลอ" if sharp < 60 else "คมปานกลาง" if sharp < 250 else "คมอยู่แล้ว"
    reasons.append(f"ภาพ{sdesc} → Sharpen {cfg.sharpen_amount:g}"
                   + (" (ไม่เร่งแรง เพราะภาพเบลอมักเป็นภาพความละเอียดต่ำ การเร่งจะขยายรอยบล็อก)" if sharp < 60 else ""))

    # ---- 6. ตรวจกัน Noise/รอยบล็อก JPEG ถูกขยายเกินไป (ลองใช้ค่าจริงแล้ววัดผล) ----
    mask = flat_mask(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    base = max(roughness(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), mask), 1.0)

    def gain(c):
        out = run_pipeline(img, c)[-1][1]
        return roughness(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), mask) / base

    g0 = g = gain(cfg)
    findings["roughness_gain_before_guard"] = g0
    moves: list[str] = []
    for _ in range(10):
        if g <= P.max_roughness_gain:
            break
        if cfg.sharpen_amount > 0.5:
            cfg.sharpen_amount, m = 0.5, "ลด Sharpen เหลือ 0.5"
        elif cfg.denoise_method == "none":
            cfg.denoise_method, cfg.denoise_strength, m = "bilateral", 1, "เปิด Bilateral ความแรง 1"
        elif cfg.denoise_strength < 2:
            cfg.denoise_strength, m = 2, "เพิ่ม Bilateral เป็นความแรง 2"
        elif cfg.clahe_clip > 1.0:
            cfg.clahe_clip, m = cfg.clahe_clip - 0.5, f"ลด CLAHE เหลือ {cfg.clahe_clip - 0.5:g}"
        elif cfg.sharpen_amount > 0.2:
            cfg.sharpen_amount, m = 0.2, "ลด Sharpen เหลือ 0.2"
        elif cfg.sharpen_amount > 0:
            cfg.sharpen_amount, m = 0.0, "ปิด Sharpen"
        elif cfg.clahe_clip > 0.5:
            cfg.clahe_clip, m = cfg.clahe_clip - 0.5, f"ลด CLAHE เหลือ {cfg.clahe_clip - 0.5:g}"
        else:
            break
        moves.append(m)
        g = gain(cfg)
    findings["roughness_gain"] = g
    if moves:
        reasons.append(f"ตรวจพบว่าค่าเริ่มต้นทำให้บริเวณเรียบ (เช่น น้ำลึก) หยาบขึ้น {g0:.1f} เท่า "
                       f"ซึ่งมักเป็น Noise หรือรอยบล็อก JPEG ที่ถูกขยาย → {', '.join(moves)} "
                       f"(เหลือ {g:.1f} เท่า)")
    return Recommendation(cfg=cfg, findings=findings, reasons=reasons, color_hint=color_hint)
