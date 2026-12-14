"""ลด Noise และเพิ่มความคมชัด"""
import cv2
import numpy as np


def denoise(img: np.ndarray, method: str = "bilateral", strength: int = 1) -> np.ndarray:
    """method: 'bilateral' | 'median' | 'gaussian' | 'none'
    strength: 1-3 (ยิ่งมากยิ่งเนียน แต่รายละเอียดยิ่งหาย)
    """
    s = int(np.clip(strength, 1, 3))
    if method == "none":
        return img.copy()
    if method == "bilateral":
        return cv2.bilateralFilter(img, d=5 + 2 * s, sigmaColor=25 * s, sigmaSpace=25 * s)
    if method == "median":
        return cv2.medianBlur(img, 2 * s + 1)
    if method == "gaussian":
        k = 2 * s + 1
        return cv2.GaussianBlur(img, (k, k), 0)
    raise ValueError(f"ไม่รู้จัก method: {method}")


def unsharp_mask(img: np.ndarray, sigma: float = 1.5, amount: float = 0.8) -> np.ndarray:
    """Unsharp Masking: out = img + amount * (img - blur(img))"""
    if amount <= 0:
        return img.copy()
    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma))
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
