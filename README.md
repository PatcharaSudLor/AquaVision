# AquaVision

ระบบปรับปรุงและวิเคราะห์คุณภาพภาพถ่ายใต้น้ำ (Digital Image Processing) ด้วย Python, OpenCV และ Streamlit

## ติดตั้ง (VSCode)

1. เปิดโฟลเดอร์ `AquaVision` ด้วย VSCode (File > Open Folder)
2. เปิด Terminal (Ctrl+`) แล้วสร้าง Virtual Environment

   ```bash
   python -m venv .venv
   # Windows (PowerShell):  .venv\Scripts\Activate.ps1
   # macOS/Linux:           source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. กด Ctrl+Shift+P > `Python: Select Interpreter` แล้วเลือก `.venv`
4. ตั้งต้น Git (ถ้ายังไม่มี): `git init && git add . && git commit -m "scaffold"`

## ใช้งาน

```bash
streamlit run main.py                                   # เปิดเว็บแอป
pytest                                                  # รัน Unit test
python run_experiments.py --input dataset/raw --ref dataset/ref --out results   # ทดลองทั้ง Dataset -> CSV
```

ใน VSCode กด F5 แล้วเลือก `Streamlit: AquaVision` เพื่อดีบักได้

## ค่าแนะนำอัตโนมัติ

- อัปโหลดภาพใหม่ -> ระบบวิเคราะห์และตั้งค่าให้ทันที (ภาพแรกที่เห็นคือผลจากค่าแนะนำ)
- ปรับค่าเองต่อได้ แล้วกด **ใช้ค่าแนะนำสำหรับภาพนี้** เพื่อกลับไปค่าที่ระบบเลือก
- ค่าเริ่มต้นคงสีเดิมเสมอ ติ๊ก **รวมการแก้สีในค่าแนะนำ** ถ้าต้องการให้ระบบแก้สีให้ด้วย (แก้แค่บางส่วน ปรับได้ที่สไลเดอร์ **ความแรงของการแก้สี**)
- ข้อสังเกตจากการทดสอบกับภาพวาฬฉลาม: ภาพที่มีน้ำสีฟ้าเป็นพื้นที่ส่วนใหญ่ ถ้าแก้สีเต็มแรง น้ำจะกลายเป็นเทา/ม่วงและบริเวณสว่างออกเหลือง เพราะ Gray World สมมติว่าค่าเฉลี่ยทั้งภาพเป็นสีเทา ซึ่งไม่จริงกับฉากใต้น้ำ นำไปเขียนเป็นกรณีศึกษาข้อจำกัดในรายงานได้
- **ระบบตรวจกัน Noise:** หลังเลือกค่าแล้ว ระบบลองรันจริงและวัดว่าบริเวณเรียบ (เช่น น้ำลึก) หยาบขึ้นกี่เท่า ถ้าเกิน 2 เท่าจะลด Sharpen/CLAHE และเปิดลด Noise ให้ (แก้ปัญหา JPEG ความละเอียดต่ำที่รอยบล็อกถูกขยาย)
- เป็นกฎจากสถิติของภาพ (ไม่ใช้ AI) ดูกฎและค่าตัดสินทั้งหมดได้ใน `auto_tune.py`

## จูนพารามิเตอร์จาก Dataset (Calibration)

ให้โปรแกรมลองตัวเลขในกฎของ `auto_tune.py` หลายชุดบนภาพที่มีภาพอ้างอิง แล้วเลือกชุดที่ผลใกล้ภาพอ้างอิงที่สุด

1. วางภาพ UIEB: Raw ที่ `dataset/raw/` และ Reference ที่ `dataset/ref/` (ชื่อไฟล์ตรงกัน)
2. ลองเร็วๆ ก่อน: `python calibrate.py --raw dataset/raw --ref dataset/ref --trials 10 --train-size 30`
3. รันจริง: `python calibrate.py --raw dataset/raw --ref dataset/ref --trials 60`
4. ได้ไฟล์ใน `results/`: `best_params.json` (แอปโหลดไปใช้เองอัตโนมัติ), `calibration_log.csv` (ทุกชุดที่ลอง), `calibration_test.csv` (ตารางผลบนภาพสอบ), `split.json` (ภาพไหนอยู่กลุ่มไหน)
5. ในแอปจะมีช่อง **ใช้พารามิเตอร์ที่จูนจาก Dataset** ให้ติ๊กเปิด/ปิดเพื่อเทียบกับกฎตั้งต้น

หลักการ: แบ่งภาพ 70% เรียน / 15% เลือก / 15% สอบ (seed 42 ทำซ้ำได้) ให้คะแนนด้วย SSIM ของช่องความสว่าง
ภาพสอบถูกใช้ครั้งเดียวตอนท้าย รายงานผลเทียบ: ภาพเดิม, ค่าเดิม, ค่าที่จูน และวิธี A-G
ตัวเลือกที่ใช้บ่อย: `--max-side` (ด้านยาวสุดของภาพ ค่าเริ่มต้น 640), `--workers` (จำนวน Process), `--seed`

## โครงสร้าง

| ไฟล์ | หน้าที่ |
|---|---|
| `main.py` | หน้าจอ Streamlit (Enhance / Battle mode / Quality dashboard / Step by step) |
| `image_processing.py` | โหลดภาพ, `PipelineConfig`, `run_pipeline`, รายการวิธีของ Battle Mode |
| `color_correction.py` | Gray World, White Patch, Red Channel Compensation |
| `enhancement.py` | CLAHE และ Gamma (ทำบนช่อง L ของ LAB เพื่อไม่ให้สีเปลี่ยน) |
| `filters.py` | Bilateral/Median/Gaussian, Unsharp Mask |
| `evaluation.py` | Brightness, Contrast, Sharpness, Entropy, UCIQE, UIQM, PSNR, SSIM |
| `visualization.py` | กราฟ RGB Histogram |
| `calibrate.py` | จูนพารามิเตอร์ของ auto_tune จาก Dataset ที่มีภาพอ้างอิง (UIEB) |
| `auto_tune.py` | วิเคราะห์ภาพ (ความสว่าง, ช่วง Contrast, Noise, ความคม, โทนสี) แล้วแนะนำค่า Pipeline พร้อมเหตุผล |
| `descriptions.py` | คำอธิบายสั้นๆ ของแต่ละขั้นตอน (แก้ข้อความที่แสดงในแอปได้ที่นี่) |
| `run_experiments.py` | รันทดลองแบบ Batch แล้วสร้าง `results/metrics.csv` และ `summary.csv` |
| `tests/` | Unit test พื้นฐาน |
| `dataset/ input/ output/ results/ notebooks/` | ข้อมูล, ภาพผลลัพธ์, ตาราง CSV, สมุดทดลอง |

## ข้อตกลงในโค้ด

- ภาพทุกภาพเป็น **BGR, uint8** (มาตรฐาน OpenCV) แปลงเป็น RGB เฉพาะตอนแสดงผล (`bgr2rgb`)
- ทุกฟังก์ชันรับภาพ 1 ภาพ คืนภาพใหม่ ไม่แก้ภาพต้นฉบับ
- ลำดับ Pipeline: Color Correction -> Denoise -> CLAHE (L) -> Gamma (L) -> Unsharp Mask
- **ค่าเริ่มต้นคงสีเดิม** (`color_method = none`) ถ้าต้องการแก้สีให้เลือกจาก Dropdown ในแถบด้านซ้าย

## ข้อจำกัดที่ต้องเขียนในรายงาน

- ภาพอ้างอิงของ UIEB คือผลที่อาสาสมัครโหวตเลือกจาก 12 วิธี ไม่ใช่ความจริงสัมบูรณ์ ผลจูนจึงแปลว่า "ใกล้ภาพที่คนส่วนใหญ่เลือกมากขึ้น"
- UIEB ใช้เพื่องานวิชาการเท่านั้น ห้ามแจกจ่ายซ้ำ (อย่านำภาพขึ้น Repository สาธารณะ) และต้องอ้างอิง Li et al., IEEE TIP 2020
- UCIQE และ UIQM เป็นสูตรประมาณ (UIConM ใน UIQM ใช้ Michelson Contrast แทน PLIP/logAMEE) ใช้เทียบระหว่างวิธีในโปรเจกต์นี้เท่านั้น
- UCIQE ให้คะแนนความอิ่มสีสูง ภาพที่ติดโทนสีจัดอาจได้คะแนนสูงโดยไม่ได้ดีขึ้น ต้องดูภาพประกอบเสมอ
- ไลบรารี `streamlit-image-comparison` อาจแสดงคำเตือนเรื่อง `st.components.v1.html` ใน Terminal ถือว่าไม่กระทบการใช้งาน (ถ้าใช้ไม่ได้ แอปจะแสดงภาพ Before/After แบบ 2 คอลัมน์แทน)
- ตอน Deploy บน Streamlit Cloud ให้เปลี่ยน `opencv-python` เป็น `opencv-python-headless`
