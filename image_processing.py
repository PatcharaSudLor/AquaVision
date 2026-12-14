"""Pipeline หลัก, ตัวช่วยโหลด/แปลงภาพ และรายการวิธีสำหรับ Battle Mode"""
from dataclasses import dataclass, asdict

import cv2
import numpy as np

from color_correction import apply_color_correction, gray_world, white_patch, red_comp_gray_world
from enhancement import clahe_lab, gamma_correction, gamma_luminance
from filters import denoise, unsharp_mask


# ---------- โหลด/แปลงภาพ ----------
def load_image_bytes(data: bytes, max_side: int = 1280) -> np.ndarray:
    """ถอดรหัสไฟล์ภาพ (JPG/PNG) เป็น BGR uint8 แล้วย่อให้ด้านยาวสุดไม่เกิน max_side"""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # แปลงภาพ Grayscale/Alpha เป็น 3 ช่องให้อัตโนมัติ
    if img is None:
        raise ValueError("เปิดไฟล์ภาพไม่ได้ กรุณาใช้ไฟล์ JPG, JPEG หรือ PNG ที่ไม่เสียหาย")
    return resize_max_side(img, max_side)


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def bgr2rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("เข้ารหัสภาพเป็น PNG ไม่สำเร็จ")
    return buf.tobytes()


# ---------- Pipeline ----------
@dataclass
class PipelineConfig:
    color_method: str = "none"                 # none = คงสีเดิม | gray_world | white_patch | red_comp_gray_world
    color_strength: float = 1.0                # 0-1 ผสมผลการแก้สีกับภาพเดิม (1 = เต็มแรง)
    denoise_method: str = "bilateral"          # none | bilateral | median | gaussian
    denoise_strength: int = 1
    clahe_clip: float = 2.0                    # 0 = ปิด
    clahe_tile: int = 8
    gamma: float = 0.9                         # 1.0 = ปิด
    sharpen_amount: float = 0.8                # 0 = ปิด
    sharpen_sigma: float = 1.5

    def as_dict(self) -> dict:
        return asdict(self)


def run_pipeline(img: np.ndarray, cfg: PipelineConfig) -> list[tuple[str, np.ndarray]]:
    """รัน Pipeline และคืนภาพของ 'ทุกขั้น' (ใช้ทั้ง Step-by-Step และผลลัพธ์สุดท้าย = ภาพสุดท้ายในลิสต์)

    ลำดับ: Color Correction -> Denoise -> CLAHE (ช่อง L) -> Gamma -> Unsharp Mask
    ลด Noise ก่อน CLAHE เพราะ CLAHE ขยาย Noise
    """
    steps = [("Original", img.copy())]
    cur = apply_color_correction(img, cfg.color_method, cfg.color_strength)
    steps.append(("Color Correction", cur))
    cur = denoise(cur, cfg.denoise_method, cfg.denoise_strength)
    steps.append(("Noise Reduced", cur))
    cur = clahe_lab(cur, cfg.clahe_clip, cfg.clahe_tile) if cfg.clahe_clip > 0 else cur
    steps.append(("Contrast Enhanced (CLAHE)", cur))
    cur = gamma_luminance(cur, cfg.gamma) if cfg.gamma != 1.0 else cur
    steps.append(("Brightness Adjusted (Gamma)", cur))
    cur = unsharp_mask(cur, cfg.sharpen_sigma, cfg.sharpen_amount)
    steps.append(("Final (Sharpened)", cur))
    return steps


def enhance(img: np.ndarray, cfg: PipelineConfig | None = None) -> np.ndarray:
    return run_pipeline(img, cfg or PipelineConfig())[-1][1]


# ---------- Battle Mode ----------
def _combined(img: np.ndarray) -> np.ndarray:
    return enhance(img, PipelineConfig())


def _combined_color_fix(img: np.ndarray) -> np.ndarray:
    return enhance(img, PipelineConfig(color_method="red_comp_gray_world"))


METHODS = {
    "A: Gray World": gray_world,
    "B: White Patch": white_patch,
    "C: Red Comp + Gray World": red_comp_gray_world,
    "D: CLAHE only": lambda im: clahe_lab(im, 2.0, 8),
    "E: Gamma only": lambda im: gamma_correction(im, 0.8),
    "F: Combined (คงสีเดิม)": _combined,
    "G: Combined + แก้สี": _combined_color_fix,
}


def run_battle(img: np.ndarray, names: list[str] | None = None) -> dict[str, np.ndarray]:
    """รันหลายวิธีบนภาพเดียวกัน คืน {ชื่อวิธี: ภาพผลลัพธ์}"""
    names = names or list(METHODS)
    return {n: METHODS[n](img) for n in names}
