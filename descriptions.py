"""คำอธิบายสั้นๆ ของแต่ละขั้นตอน (แสดงใน Sidebar, แท็บ Enhance และ Step by step)"""

COLOR_LABELS = {
    "none": "ไม่ปรับสี (คงสีเดิม)",
    "gray_world": "Gray World",
    "white_patch": "White Patch",
    "red_comp_gray_world": "Red compensation + Gray World",
}

COLOR_INFO = {
    "none": "คงสีเดิมของภาพ ปรับเฉพาะความสว่างและความคม เหมาะกับภาพที่สีดูโอเคอยู่แล้ว",
    "gray_world": "ทำให้ค่าเฉลี่ยของสีแดง เขียว น้ำเงินเท่ากัน ช่วยลดโทนเขียว/ฟ้าที่ครอบภาพ แต่สีทั้งภาพจะเปลี่ยน",
    "white_patch": "ใช้จุดที่สว่างที่สุดเป็นสีขาวอ้างอิง ภาพจะสว่างขึ้นและสีเปลี่ยนตามจุดนั้น",
    "red_comp_gray_world": "เติมสีแดงที่น้ำดูดกลืนไป แล้วปรับสมดุลสี เหมาะกับภาพที่ติดฟ้า/เขียวหนัก สีจะเปลี่ยนมาก",
}

DENOISE_INFO = {
    "none": "ไม่ลด Noise",
    "bilateral": "ลดเม็ด Noise แต่ยังรักษาขอบวัตถุให้คม",
    "median": "กำจัดจุดรบกวนเล็กๆ ได้ดี แต่ภาพอาจดูนุ่มลง",
    "gaussian": "เบลอเบาๆ ให้ภาพเนียน แต่ขอบจะนุ่มลงด้วย",
}

COLOR_STRENGTH_INFO = "ผสมผลการแก้สีกับภาพเดิม 1.0 = แก้เต็มที่ ค่าต่ำ = แก้เบาๆ เหมาะกับภาพที่มีน้ำสีฟ้าเป็นส่วนใหญ่"
CLAHE_INFO = "ดึงรายละเอียดในส่วนมืดให้ชัดขึ้นทีละบริเวณ โดยไม่เปลี่ยนสี ยิ่งค่าสูงยิ่งจัด แต่ Noise อาจเพิ่ม"
GAMMA_INFO = "ปรับความสว่างโดยรวม ต่ำกว่า 1 = สว่างขึ้น, สูงกว่า 1 = มืดลง"
SHARPEN_INFO = "เน้นขอบวัตถุให้คมขึ้น ยิ่งค่าสูงยิ่งคม แต่มากเกินไปจะเกิดขอบขาวและ Noise"


def explain_pipeline(cfg) -> list[dict]:
    """คืนคำอธิบาย 6 รายการ เรียงตรงกับขั้นใน run_pipeline (cfg คือ PipelineConfig)"""
    g = cfg.gamma
    if g < 1.0:
        gamma_text = f"Gamma {g:.2f}: ภาพสว่างขึ้น ส่วนมืดถูกดึงขึ้นมา"
    else:
        gamma_text = f"Gamma {g:.2f}: ภาพมืดลง ส่วนสว่างถูกกดลง"
    return [
        dict(title="ต้นฉบับ", active=True,
             text="ภาพที่อัปโหลด (ย่อขนาดเพื่อให้ประมวลผลเร็ว)"),
        dict(title="ปรับสมดุลสี", active=cfg.color_method != "none",
             text=COLOR_INFO[cfg.color_method] + (f" (ใช้ {cfg.color_strength:.0%})" if cfg.color_strength < 1 else "")
             if cfg.color_method != "none" else "ข้ามขั้นนี้: สีของภาพไม่เปลี่ยน"),
        dict(title="ลด Noise", active=cfg.denoise_method != "none",
             text=f"{DENOISE_INFO[cfg.denoise_method]} (ความแรง {cfg.denoise_strength})"
             if cfg.denoise_method != "none" else "ข้ามขั้นนี้: ไม่ลด Noise"),
        dict(title="เพิ่ม Contrast (CLAHE)", active=cfg.clahe_clip > 0,
             text=f"{CLAHE_INFO} (clip {cfg.clahe_clip:g})" if cfg.clahe_clip > 0
             else "ข้ามขั้นนี้: Contrast ไม่เปลี่ยน"),
        dict(title="ปรับความสว่าง (Gamma)", active=cfg.gamma != 1.0,
             text=gamma_text if cfg.gamma != 1.0 else "ข้ามขั้นนี้: ความสว่างไม่เปลี่ยน"),
        dict(title="เพิ่มความคม (Sharpen)", active=cfg.sharpen_amount > 0,
             text=f"{SHARPEN_INFO} (amount {cfg.sharpen_amount:g})" if cfg.sharpen_amount > 0
             else "ข้ามขั้นนี้: ความคมไม่เปลี่ยน"),
    ]
