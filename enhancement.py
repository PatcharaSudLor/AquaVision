"""ปรับ Contrast และความสว่าง"""
import cv2
import numpy as np


def clahe_lab(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """CLAHE บนช่อง L ของ LAB (ไม่แตะช่องสี จึงไม่ทำให้สีเพี้ยนเพิ่ม)"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)


def gamma_correction(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """I_out = 255 * (I_in / 255) ^ gamma

    gamma < 1 ทำให้ภาพสว่างขึ้น, gamma > 1 ทำให้ภาพมืดลง
    """
    if gamma <= 0:
        raise ValueError("gamma ต้องมากกว่า 0")
    lut = (255.0 * (np.arange(256) / 255.0) ** gamma).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def gamma_luminance(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Gamma เฉพาะช่องความสว่าง (L ของ LAB) ไม่แตะช่องสี จึงไม่ทำให้สีของภาพเปลี่ยน

    ใช้ใน Pipeline หลัก ส่วน gamma_correction (ทำทีละช่อง RGB) ใช้เป็นวิธีเปรียบเทียบใน Battle Mode
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    return cv2.cvtColor(cv2.merge([gamma_correction(l, gamma), a, b]), cv2.COLOR_LAB2BGR)
