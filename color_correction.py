"""อัลกอริทึมปรับสมดุลสี (Color Correction / White Balance)

ข้อตกลงของทั้งโปรเจกต์: ภาพเป็น numpy array รูปแบบ BGR, dtype uint8 (ตามมาตรฐาน OpenCV)
ทุกฟังก์ชันรับภาพเข้า 1 ภาพและคืนภาพใหม่ขนาดเท่าเดิม ไม่แก้ภาพต้นฉบับ
"""
import cv2
import numpy as np


def _clip_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


def gray_world(img: np.ndarray, max_gain: float = 5.0) -> np.ndarray:
    """Gray World: สมมติว่าค่าเฉลี่ยของ B, G, R ควรเท่ากัน แล้วปรับสเกลแต่ละช่อง

    max_gain จำกัดตัวคูณสูงสุด ป้องกันการดึงช่องแดงที่แทบหายไปจนเกิด Noise รุนแรง
    """
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)  # [B, G, R]
    target = means.mean()
    gain = np.clip(target / np.maximum(means, 1e-6), 1.0 / max_gain, max_gain)
    return _clip_u8(f * gain)


def white_patch(img: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    """White Patch (Max-RGB): ให้พิกเซลสว่างสุดของแต่ละช่องเป็นสีขาว

    ใช้ Percentile แทน Max จริง เพื่อลดผลจากพิกเซลสว่างผิดปกติ
    """
    f = img.astype(np.float32)
    ref = np.percentile(f.reshape(-1, 3), percentile, axis=0)
    return _clip_u8(f * (255.0 / np.maximum(ref, 1.0)))


def red_channel_compensation(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """ชดเชยช่องแดงที่ถูกน้ำดูดกลืน โดยยืมข้อมูลจากช่องเขียว (แนวคิดจาก Ancuti et al.)

    R' = R + alpha * (mean(G) - mean(R)) * (1 - R) * G   (ค่าอยู่ในช่วง 0-1)
    เทอม (1 - R) ทำให้ชดเชยเฉพาะบริเวณที่แดงน้อย ส่วน G ทำให้ไม่ไปขยายบริเวณที่ไม่มีข้อมูล
    """
    f = img.astype(np.float32) / 255.0
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    r_new = r + alpha * (g.mean() - r.mean()) * (1.0 - r) * g
    out = np.stack([b, g, r_new], axis=-1) * 255.0
    return _clip_u8(out)


def red_comp_gray_world(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """ชดเชยช่องแดงก่อน แล้วค่อยทำ Gray World (ผลมักดีกว่า Gray World เดี่ยวๆ ในภาพใต้น้ำ)"""
    return gray_world(red_channel_compensation(img, alpha=alpha))


COLOR_METHODS = {
    "none": lambda img: img.copy(),
    "gray_world": gray_world,
    "white_patch": white_patch,
    "red_comp_gray_world": red_comp_gray_world,
}


def apply_color_correction(img: np.ndarray, method: str = "none", strength: float = 1.0) -> np.ndarray:
    """ปรับสมดุลสีแล้วผสมกับภาพเดิมตาม strength (0 = ไม่เปลี่ยน, 1 = เต็มแรง)

    ภาพถ่ายใต้น้ำที่มีน้ำสีฟ้าเป็นพื้นที่ส่วนใหญ่ ทำให้ Gray World ที่สมมติว่า 'ค่าเฉลี่ยทั้งภาพเป็นสีเทา'
    ผิดสมมติฐาน การแก้เต็มแรงจะทำให้น้ำกลายเป็นเทา/ม่วงและบริเวณสว่างเป็นเหลือง จึงควรผสมแค่บางส่วน
    """
    out = COLOR_METHODS[method](img)
    strength = float(np.clip(strength, 0.0, 1.0))
    if method == "none" or strength >= 1.0:
        return out
    return cv2.addWeighted(img, 1.0 - strength, out, strength, 0)
