"""Parameter Calibration: จูนตัวเลขในกฎของ auto_tune.py จาก Dataset ที่มีภาพอ้างอิง (เช่น UIEB)

ขั้นตอน (ทุกอย่างทำอัตโนมัติ)
  1. จับคู่ภาพ raw กับ ref ตามชื่อไฟล์ แล้วแบ่ง 70% เรียน / 15% เลือก / 15% สอบ (สุ่มแบบกำหนด seed ไว้ ทำซ้ำได้)
  2. ลองชุดพารามิเตอร์หลายชุดบนภาพ 'เรียน' (ชุดแรกคือค่าเดิม ถัดไปสุ่ม แล้วค่อยๆ ปรับรอบค่าที่ดีที่สุด)
     คะแนน = SSIM ของช่องความสว่างระหว่างภาพที่ปรับกับภาพอ้างอิง
  3. เอาชุดที่ดีที่สุดบางส่วนไปให้คะแนนบนภาพ 'เลือก' แล้วเลือกชุดที่ดีที่สุด
  4. ให้คะแนนครั้งเดียวบนภาพ 'สอบ' เทียบ: ภาพเดิม / ค่าเดิม / ค่าที่จูน / วิธีคงที่ A-G

ทำไมใช้ SSIM ช่องความสว่างอย่างเดียว: ภาพอ้างอิงของ UIEB ถูกแก้สีแล้ว แต่ระบบเราคงสีเดิมเป็นค่าเริ่มต้น
ถ้าใช้ PSNR แบบสีเต็ม คะแนนจะดันให้ระบบแก้สีหนักๆ ซึ่งไม่ใช่เป้าหมาย

ตัวอย่าง:
  python calibrate.py --raw dataset/raw --ref dataset/ref --trials 60
  python calibrate.py --raw dataset/raw --ref dataset/ref --trials 10 --train-size 30   # ลองเร็วๆ ก่อน
"""
import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from auto_tune import PARAM_RANGES, TuneParams, recommend
from evaluation import uciqe, uiqm
from image_processing import METHODS, enhance, resize_max_side

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------- ข้อมูล ----------
def find_pairs(raw_dir: str, ref_dir: str) -> list[tuple[str, str]]:
    """จับคู่ไฟล์ตามชื่อ (ไม่สนนามสกุล/ตัวพิมพ์เล็กใหญ่)"""
    refs = {p.stem.lower(): p for p in Path(ref_dir).iterdir() if p.suffix.lower() in EXTS}
    pairs = [(str(p), str(refs[p.stem.lower()])) for p in sorted(Path(raw_dir).iterdir())
             if p.suffix.lower() in EXTS and p.stem.lower() in refs]
    return pairs


def split_pairs(pairs, seed: int):
    rng = random.Random(seed)
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    n = len(idx)
    n_train, n_val = int(n * 0.70), int(n * 0.15)
    pick = lambda ids: [pairs[i] for i in ids]
    return pick(idx[:n_train]), pick(idx[n_train:n_train + n_val]), pick(idx[n_train + n_val:])


def load_pair(raw_path: str, ref_path: str, max_side: int):
    raw, ref = cv2.imread(raw_path), cv2.imread(ref_path)
    if raw is None or ref is None:
        return None
    raw = resize_max_side(raw, max_side)
    ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    return raw, ref


# ---------- การให้คะแนน ----------
def luma_scores(out: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    g1, g2 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    ssim = structural_similarity(g1, g2, data_range=255)
    mse = float(np.mean((g1.astype(np.float64) - g2.astype(np.float64)) ** 2))
    psnr = 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    return float(ssim), float(psnr)


def apply_mode(mode: str, raw: np.ndarray, params: dict) -> np.ndarray:
    if mode == "original":
        return raw
    if mode == "auto":
        return enhance(raw, recommend(raw, False, TuneParams.from_dict(params)).cfg)
    return METHODS[mode](raw)


def score_task(args):
    """ทำงานใน Process ลูก: โหลดคู่ภาพ -> ปรับ -> ให้คะแนน (คืน None ถ้าไฟล์เสีย)"""
    raw_path, ref_path, max_side, mode, params, full = args
    pair = load_pair(raw_path, ref_path, max_side)
    if pair is None:
        return None
    raw, ref = pair
    out = apply_mode(mode, raw, params)
    ssim, psnr = luma_scores(out, ref)
    res = {"ssim": ssim, "psnr": psnr}
    if full:
        res.update(uciqe=uciqe(out), uiqm=uiqm(out))
    return res


class Runner:
    def __init__(self, workers: int, max_side: int):
        self.max_side = max_side
        self.pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None

    def run(self, pairs, mode, params=None, full=False):
        tasks = [(r, f, self.max_side, mode, params or {}, full) for r, f in pairs]
        if self.pool:
            return list(self.pool.map(score_task, tasks, chunksize=4))
        return [score_task(t) for t in tasks]

    def mean_ssim(self, pairs, params: dict) -> float:
        res = [r for r in self.run(pairs, "auto", params) if r is not None]
        return float(np.mean([r["ssim"] for r in res])) if res else float("nan")

    def close(self):
        if self.pool:
            self.pool.shutdown()


# ---------- การค้นหา ----------
def sample_params(rng: random.Random, best: dict | None = None, spread: float = 0.15) -> dict:
    out = {}
    for k, (lo, hi) in PARAM_RANGES.items():
        v = rng.uniform(lo, hi) if best is None else rng.gauss(best[k], spread * (hi - lo))
        out[k] = round(min(max(v, lo), hi), 3)
    return out


def search(runner: Runner, train, trials: int, seed: int, log_path: Path):
    rng = random.Random(seed)
    default = TuneParams().to_dict()
    history = []  # (score, params)
    best_params, best_score = None, -1.0
    n_random = max(1, int(trials * 0.6))
    t0 = time.time()
    for t in range(trials + 1):  # trial 0 = ค่าเดิม
        if t == 0:
            params = default
        elif t <= n_random:
            params = sample_params(rng)
        else:
            params = sample_params(rng, best_params)
        score = runner.mean_ssim(train, params)
        history.append((score, params))
        if score > best_score:
            best_score, best_params = score, params
        mark = " <- ดีที่สุดตอนนี้" if best_params is params else ""
        print(f"[{t:>3}/{trials}] train SSIM = {score:.4f}{mark}   ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame([{"trial": i, "train_ssim": s, **p} for i, (s, p) in enumerate(history)]).to_csv(log_path, index=False)
    return history


# ---------- รายงานผลบนภาพสอบ ----------
def final_report(runner: Runner, test, tuned: dict, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    default = TuneParams().to_dict()
    modes = [("Original (ไม่ปรับ)", "original", {}), ("Auto: ค่าเดิม", "auto", default), ("Auto: ค่าที่จูน", "auto", tuned)]
    modes += [(name, name, {}) for name in METHODS]
    rows, per_image = [], {}
    for label, mode, params in modes:
        print(f"  ให้คะแนนบนภาพสอบ: {label}", flush=True)
        res = runner.run(test, mode, params, full=True)
        per_image[label] = res
    ok = [i for i in range(len(test)) if all(per_image[l][i] is not None for l, _, _ in modes)]
    for label, _, _ in modes:
        r = [per_image[label][i] for i in ok]
        rows.append({"method": label, "SSIM_luma": np.mean([x["ssim"] for x in r]), "PSNR_luma": np.mean([x["psnr"] for x in r]),
                     "UCIQE": np.mean([x["uciqe"] for x in r]), "UIQM": np.mean([x["uiqm"] for x in r])})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "calibration_test.csv", index=False)

    a = np.array([per_image["Auto: ค่าที่จูน"][i]["ssim"] for i in ok])
    b = np.array([per_image["Auto: ค่าเดิม"][i]["ssim"] for i in ok])
    d = a - b
    stats = {"n_test": len(ok), "mean_delta_ssim": float(d.mean()),
             "ci95": float(1.96 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0,
             "win_rate": float((d > 0).mean())}
    return df, stats


# ---------- โปรแกรมหลัก ----------
def run(args) -> dict:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = find_pairs(args.raw, args.ref)
    if len(pairs) < 10:
        raise SystemExit(f"พบคู่ภาพแค่ {len(pairs)} คู่ (ต้องมีอย่างน้อย 10) ตรวจชื่อไฟล์ใน {args.raw} กับ {args.ref} ว่าตรงกัน")
    if args.max_images:
        random.Random(args.seed).shuffle(pairs)
        pairs = pairs[:args.max_images]
    train, val, test = split_pairs(pairs, args.seed)
    train_sub = train[:args.train_size]
    print(f"พบ {len(pairs)} คู่ -> เรียน {len(train)} (ใช้จูน {len(train_sub)}) / เลือก {len(val)} / สอบ {len(test)}")
    (out_dir / "split.json").write_text(json.dumps(
        {"seed": args.seed, "train": [Path(r).stem for r, _ in train], "val": [Path(r).stem for r, _ in val],
         "test": [Path(r).stem for r, _ in test]}, ensure_ascii=False, indent=1), encoding="utf-8")

    runner = Runner(args.workers, args.max_side)
    try:
        print("\n[1/3] ค้นหาพารามิเตอร์บนภาพเรียน")
        history = search(runner, train_sub, args.trials, args.seed, out_dir / "calibration_log.csv")

        print("\n[2/3] เลือกจากชุดที่ดีที่สุดโดยใช้ภาพเลือก")
        ranked, seen = sorted(history, key=lambda x: -x[0]), set()
        cands = []
        for s, p in ranked:
            key = tuple(sorted(p.items()))
            if key not in seen:
                seen.add(key)
                cands.append((s, p))
            if len(cands) >= args.top_k:
                break
        default = TuneParams().to_dict()
        if tuple(sorted(default.items())) not in seen:  # เทียบกับค่าเดิมเสมอ
            cands.append((history[0][0], default))
        scored = [(runner.mean_ssim(val, p), p) for _, p in cands]
        for (vs, p), (ts, _) in zip(scored, cands):
            print(f"  train {ts:.4f} | val {vs:.4f} {'(ค่าเดิม)' if p == default else ''}")
        val_best, tuned = max(scored, key=lambda x: x[0])
        val_default = next(vs for vs, p in scored if p == default)

        print("\n[3/3] ให้คะแนนบนภาพสอบ (ครั้งเดียว)")
        table, stats = final_report(runner, test, tuned, out_dir)
    finally:
        runner.close()

    meta = {"created": datetime.now().isoformat(timespec="seconds"), "dataset_pairs": len(pairs), "seed": args.seed,
            "max_side": args.max_side, "trials": args.trials, "val_ssim_tuned": val_best, "val_ssim_default": val_default, **stats}
    (out_dir / "best_params.json").write_text(json.dumps({"params": tuned, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== ผลบนภาพสอบ =====")
    print(table.round(4).to_string(index=False))
    print(f"\nค่าที่จูนเทียบค่าเดิม (SSIM ช่องความสว่าง): ต่างเฉลี่ย {stats['mean_delta_ssim']:+.4f} ± {stats['ci95']:.4f} (95%) "
          f"| ชนะ {stats['win_rate']:.0%} ของ {stats['n_test']} ภาพ")
    print(f"บันทึกแล้ว: {out_dir / 'best_params.json'}  (แอปจะโหลดไปใช้อัตโนมัติ)")
    print("ค่าที่ได้:", tuned)
    return {"params": tuned, "meta": meta, "table": table}


def main(argv=None):
    ap = argparse.ArgumentParser(description="จูนพารามิเตอร์ของ auto_tune จาก Dataset ที่มีภาพอ้างอิง")
    ap.add_argument("--raw", required=True, help="โฟลเดอร์ภาพ raw")
    ap.add_argument("--ref", required=True, help="โฟลเดอร์ภาพอ้างอิง (ชื่อไฟล์ตรงกับ raw)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--trials", type=int, default=60, help="จำนวนชุดพารามิเตอร์ที่สุ่มลอง (ไม่รวมค่าเดิม)")
    ap.add_argument("--train-size", type=int, default=150, help="จำนวนภาพเรียนที่ใช้ให้คะแนนในแต่ละรอบ")
    ap.add_argument("--top-k", type=int, default=5, help="จำนวนชุดที่ดีที่สุดที่จะเอาไปเลือกบนภาพเลือก")
    ap.add_argument("--max-side", type=int, default=640, help="ย่อภาพด้านยาวสุดเท่านี้ก่อนประมวลผล (เล็ก = เร็ว)")
    ap.add_argument("--max-images", type=int, default=None, help="ใช้แค่ N คู่ (สำหรับทดลองเร็วๆ)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="จำนวน Process ที่รันขนานกัน")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
