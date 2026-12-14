"""ตัวชี้วัดคุณภาพภาพ

หมายเหตุสำคัญสำหรับรายงาน:
- Brightness/Contrast/Sharpness/Entropy เป็นตัวชี้วัดพื้นฐาน ค่าสูงไม่ได้แปลว่าภาพดีเสมอไป
  (เช่น Noise มากขึ้นก็ทำให้ Sharpness สูงขึ้น)
- UCIQE และ UIQM ในไฟล์นี้เป็นการ 'ประมาณ' ตามสูตรในงานวิจัย ใช้เปรียบเทียบระหว่างวิธีในโปรเจกต์นี้ได้
  แต่ไม่ควรนำค่าไปเทียบตรงๆ กับตัวเลขในเปเปอร์ (ดูรายละเอียดใน docstring ของแต่ละฟังก์ชัน)
"""
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# ---------- ตัวชี้วัดพื้นฐาน ----------
def brightness(img: np.ndarray) -> float:
    return float(_gray(img).mean())


def contrast(img: np.ndarray) -> float:
    """ส่วนเบี่ยงเบนมาตรฐานของความเข้ม"""
    return float(_gray(img).std())


def sharpness(img: np.ndarray) -> float:
    """Variance of Laplacian"""
    return float(cv2.Laplacian(_gray(img), cv2.CV_64F).var())


def entropy(img: np.ndarray) -> float:
    """Shannon Entropy ของฮิสโตแกรมระดับเทา (หน่วย bit, สูงสุด 8)"""
    hist = np.bincount(_gray(img).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def channel_means(img: np.ndarray) -> dict:
    """ค่าเฉลี่ยแต่ละช่องสี (ใช้ดูการเอนเอียงของสี เช่น แดงต่ำกว่าเขียว/น้ำเงินมาก)"""
    b, g, r = img.reshape(-1, 3).mean(axis=0)
    return {"mean_R": float(r), "mean_G": float(g), "mean_B": float(b)}


# ---------- ตัวชี้วัดเฉพาะภาพใต้น้ำ ----------
def uciqe(img: np.ndarray) -> float:
    """UCIQE (Yang & Sowmya, 2015) แบบประมาณ

    UCIQE = c1*sigma_c + c2*con_l + c3*mu_s   (c1=0.4680, c2=0.2745, c3=0.2576)
    sigma_c: ส่วนเบี่ยงเบนมาตรฐานของ Chroma, con_l: ช่วง Luminance (เปอร์เซนไทล์ 1-99),
    mu_s: ค่าเฉลี่ย Saturation ใน CIELab (Normalize ให้อยู่ราว 0-1)
    """
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    L = lab[..., 0] / 100.0
    a = lab[..., 1] / 128.0
    b = lab[..., 2] / 128.0
    chroma = np.sqrt(a * a + b * b)
    sigma_c = float(chroma.std())
    con_l = float(np.percentile(L, 99) - np.percentile(L, 1))
    sat = chroma / np.sqrt(chroma ** 2 + L ** 2 + 1e-12)
    mu_s = float(sat.mean())
    return 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * mu_s


def _alpha_trimmed_mean(x: np.ndarray, alpha: float = 0.1) -> float:
    x = np.sort(x.ravel())
    k = x.size
    lo, hi = int(np.ceil(alpha * k)), k - int(np.floor(alpha * k))
    return float(x[lo:hi].mean())


def _block_minmax(x: np.ndarray, w: int):
    h, wd = x.shape
    h2, w2 = (h // w) * w, (wd // w) * w
    blocks = x[:h2, :w2].reshape(h2 // w, w, w2 // w, w)
    return blocks.max(axis=(1, 3)), blocks.min(axis=(1, 3))


def _eme(x: np.ndarray, w: int = 8) -> float:
    mx, mn = _block_minmax(x, w)
    valid = (mx > 0) & (mn > 0)
    if not valid.any():
        return 0.0
    return float(2.0 * np.log(mx[valid] / mn[valid]).sum() / mx.size)


def uiqm(img: np.ndarray) -> float:
    """UIQM (Panetta et al., 2016) แบบประมาณ

    UIQM = 0.0282*UICM + 0.2953*UISM + 3.5753*UIConM
    - UICM: วัดสี (Alpha-trimmed ของ RG และ YB)  - ทำตามสูตรเดิม
    - UISM: วัดความคมชัด (Sobel + EME ต่อช่องสี) - ทำตามสูตรเดิม
    - UIConM: ในสูตรเดิมใช้ PLIP/logAMEE แต่ในที่นี้ประมาณด้วย Michelson Contrast ของแต่ละบล็อก 8x8
      จึงต้องใช้เปรียบเทียบเฉพาะระหว่างวิธีในโปรเจกต์นี้ ไม่ใช่ค่าตรงตามเปเปอร์
    """
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    # UICM
    rg, yb = R - G, (R + G) / 2.0 - B
    mu_rg, mu_yb = _alpha_trimmed_mean(rg), _alpha_trimmed_mean(yb)
    var_rg, var_yb = float(np.mean((rg - mu_rg) ** 2)), float(np.mean((yb - mu_yb) ** 2))
    uicm = -0.0268 * np.sqrt(mu_rg ** 2 + mu_yb ** 2) + 0.1586 * np.sqrt(var_rg + var_yb)

    # UISM
    def edge_eme(ch):
        gx, gy = cv2.Sobel(ch, cv2.CV_64F, 1, 0), cv2.Sobel(ch, cv2.CV_64F, 0, 1)
        mag = np.hypot(gx, gy)
        if mag.max() > 0:
            mag *= 255.0 / mag.max()
        return _eme(mag * ch)

    uism = 0.299 * edge_eme(R) + 0.587 * edge_eme(G) + 0.114 * edge_eme(B)

    # UIConM (ประมาณ)
    gray = _gray(img).astype(np.float64)
    mx, mn = _block_minmax(gray, 8)
    den = mx + mn
    uiconm = float(np.mean(np.where(den > 0, (mx - mn) / np.maximum(den, 1e-12), 0.0)))

    return float(0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm)


# ---------- เทียบกับภาพอ้างอิง ----------
def psnr_ssim(ref: np.ndarray, img: np.ndarray) -> dict:
    """PSNR/SSIM ระหว่างภาพผลลัพธ์กับภาพอ้างอิง (ปรับขนาดภาพผลลัพธ์ให้เท่าภาพอ้างอิงก่อน)"""
    if img.shape != ref.shape:
        img = cv2.resize(img, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    return {
        "PSNR": float(peak_signal_noise_ratio(ref, img, data_range=255)),
        "SSIM": float(structural_similarity(ref, img, channel_axis=2, data_range=255)),
    }


def evaluate_all(img: np.ndarray, ref: np.ndarray | None = None) -> dict:
    """รวมทุกตัวชี้วัดเป็น dict เดียว (ถ้ามี ref จะเพิ่ม PSNR/SSIM)"""
    out = {
        "Brightness": brightness(img),
        "Contrast": contrast(img),
        "Sharpness": sharpness(img),
        "Entropy": entropy(img),
        "UCIQE": uciqe(img),
        "UIQM": uiqm(img),
        **channel_means(img),
    }
    if ref is not None:
        out.update(psnr_ssim(ref, img))
    return out
