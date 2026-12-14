"""รันทุกวิธีบนทุกภาพใน Dataset แล้วบันทึกตัวชี้วัดเป็น CSV (ใช้ในสัปดาห์ที่ 3 และ 5)

ตัวอย่าง:
  python run_experiments.py --input dataset/raw --ref dataset/ref --out results
ภาพอ้างอิง (--ref) ไม่บังคับ ชื่อไฟล์ต้องตรงกับภาพใน --input
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd

from auto_tune import load_params, recommend
from evaluation import evaluate_all
from image_processing import METHODS, enhance, resize_max_side

EXTS = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="โฟลเดอร์ภาพต้นฉบับ")
    ap.add_argument("--ref", default=None, help="โฟลเดอร์ภาพอ้างอิง (ไม่บังคับ)")
    ap.add_argument("--out", default="results", help="โฟลเดอร์เก็บ metrics.csv")
    ap.add_argument("--save-images", action="store_true", help="บันทึกภาพผลลัพธ์ลง output/<วิธี>/")
    ap.add_argument("--max-side", type=int, default=1024)
    args = ap.parse_args()

    files = sorted(p for p in Path(args.input).rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"ไม่พบไฟล์ภาพใน {args.input}")

    tuned = load_params()
    rows = []
    for i, path in enumerate(files, 1):
        img = cv2.imread(str(path))
        if img is None:
            print(f"ข้าม (เปิดไม่ได้): {path}")
            continue
        img = resize_max_side(img, args.max_side)
        ref = None
        if args.ref:
            rp = next((Path(args.ref) / (path.stem + e) for e in (".png", ".jpg", ".jpeg")
                       if (Path(args.ref) / (path.stem + e)).exists()), None)
            if rp is not None:
                ref = cv2.resize(cv2.imread(str(rp)), (img.shape[1], img.shape[0]))
        rows.append({"image": path.name, "method": "Original", **evaluate_all(img, ref)})
        for name, fn in METHODS.items():
            out = fn(img)
            rows.append({"image": path.name, "method": name, **evaluate_all(out, ref)})
            if args.save_images:
                d = Path("output") / name.split(":")[0]
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{path.stem}.png"), out)
        auto = enhance(img, recommend(img).cfg)  # ค่าแนะนำอัตโนมัติ (คงสีเดิม)
        rows.append({"image": path.name, "method": "Auto (ค่าแนะนำ)", **evaluate_all(auto, ref)})
        if tuned is not None:
            auto_t = enhance(img, recommend(img, params=tuned).cfg)
            rows.append({"image": path.name, "method": "Auto (จูนแล้ว)", **evaluate_all(auto_t, ref)})
        if args.save_images:
            d = Path("output") / "Auto"
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{path.stem}.png"), auto)
        print(f"[{i}/{len(files)}] {path.name}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)
    summary = df.drop(columns="image").groupby("method").mean().round(3)
    summary.to_csv(out_dir / "summary.csv")
    print("\nค่าเฉลี่ยต่อวิธี:\n", summary.to_string())


if __name__ == "__main__":
    main()
