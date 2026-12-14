"""วิเคราะห์ภาพแล้วแนะนำค่า Pipeline ที่เหมาะกับภาพนั้น (Rule-based ไม่ใช้ AI)

หลักการ: ไล่ตามลำดับเดียวกับ Pipeline และ 'จำลองผลจริง' ทีละขั้น เพื่อให้ขั้นถัดไปวัดจากภาพที่ผ่านขั้นก่อนแล้ว
  1. (ถ้าเปิดใช้) ปรับสมดุลสี   2. ลด Noise ตามระดับ Noise ที่ประมาณได้
  3. CLAHE ตามช่วงความสว่างของภาพ (Contrast ต่ำ -> ใช้แรงขึ้น)
  4. Gamma ตามความสว่างเฉลี่ยหลังขั้น 3 (ให้เข้าใกล้ค่ากลางที่พอเหมาะ โดยไม่ให้ส่วนสว่างไหม้)
  5. Sharpen ตามความคมของภาพและ Noise

ข้อจำกัด: 'ภาพที่สวยที่สุด' เป็นเรื่องความชอบ ค่าที่ได้เป็นจุดเริ่มต้นที่สมเหตุสมผล ไม่ใช่คำตอบสัมบูรณ์
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from color_correction import apply_color_correction
from enhancement import clahe_lab, gamma_luminance
from filters import denoise
from image_processing import PipelineConfig

TARGET_L = 118.0   # ความสว่างเฉลี่ย (ช่อง L แบบ 8 บิต) ที่ถือว่าพอเหมาะ
RED_STRONG = 0.35  # สัดส่วน R/(ค่าเฉลี่ย G,B) ต่ำกว่านี้ = ช่องแดงหายไปมาก
RED_MILD = 0.60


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


def red_ratio(img: np.ndarray) -> float:
    b, g, r = img.reshape(-1, 3).mean(axis=0)
    return float(r / max((g + b) / 2.0, 1e-6))


def recommend(img: np.ndarray, include_color: bool = False) -> Recommendation:
    """วิเคราะห์ภาพ BGR uint8 แล้วคืนค่า PipelineConfig ที่แนะนำ พร้อมเหตุผลเป็นภาษาไทย

    include_color=False (ค่าเริ่มต้น): คงสีเดิมเสมอ แต่จะแจ้งคำแนะนำถ้าภาพติดโทนสีจัด
    include_color=True: เลือกวิธีปรับสมดุลสีให้ด้วยเมื่อช่องแดงหายไปมาก
    """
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
    if sigma < 1.5:
        cfg.denoise_method, cfg.denoise_strength = "none", 1
        reasons.append(f"Noise น้อยมาก (σ≈{sigma:.1f}) → ไม่ลด Noise เพื่อรักษารายละเอียด")
    else:
        cfg.denoise_method = "bilateral"
        cfg.denoise_strength = 1 if sigma < 4 else 2 if sigma < 8 else 3
        level = {1: "เล็กน้อย", 2: "ปานกลาง", 3: "มาก"}[cfg.denoise_strength]
        reasons.append(f"มี Noise {level} (σ≈{sigma:.1f}) → Bilateral ความแรง {cfg.denoise_strength}")
    cur = denoise(cur, cfg.denoise_method, cfg.denoise_strength)

    # ---- 3. CLAHE ----
    lum = _luminance(cur)
    p1, p99 = np.percentile(lum, [1, 99])
    dr = float(p99 - p1)
    findings["dynamic_range"] = dr
    clip = 3.5 if dr < 110 else 3.0 if dr < 150 else 2.0 if dr < 190 else 1.0 if dr < 225 else 0.5
    cap = 2.0 if sigma >= 6 else 3.0 if sigma >= 4 else 6.0
    clip = min(clip, cap)
    cfg.clahe_clip, cfg.clahe_tile = _round(clip, 0.5), 8
    desc = "ต่ำมาก" if dr < 110 else "ต่ำ" if dr < 150 else "ปานกลาง" if dr < 190 else "ดี"
    note = " (จำกัดไว้เพราะภาพมี Noise)" if clip == cap and cap < 6 else ""
    reasons.append(f"Contrast {desc} (ช่วงความสว่าง {dr:.0f}/255) → CLAHE clip {cfg.clahe_clip:g}{note}")
    cur = clahe_lab(cur, cfg.clahe_clip, cfg.clahe_tile)

    # ---- 4. Gamma ----
    mean_l = float(np.clip(_luminance(cur).mean(), 5.0, 250.0))
    findings["brightness_after_clahe"] = mean_l
    raw = np.log(TARGET_L / 255.0) / np.log(mean_l / 255.0)
    gamma = 1.0 + 0.85 * (float(np.clip(raw, 0.55, 1.5)) - 1.0)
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
    amount = 1.2 if sharp < 60 else 0.8 if sharp < 250 else 0.5 if sharp < 800 else 0.3
    if sigma >= 6:
        amount = min(amount, 0.4)
    cfg.sharpen_amount = _round(amount, 0.1)
    cfg.sharpen_sigma = float(np.clip(_round(1.5 * max(img.shape[:2]) / 1024.0, 0.5), 1.0, 3.0))
    sdesc = "ค่อนข้างเบลอ" if sharp < 60 else "คมปานกลาง" if sharp < 250 else "คมอยู่แล้ว"
    reasons.append(f"ภาพ{sdesc} → Sharpen {cfg.sharpen_amount:g}")
    return Recommendation(cfg=cfg, findings=findings, reasons=reasons, color_hint=color_hint)
