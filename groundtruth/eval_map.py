"""Person-detection mAP of YOLO models on our videos, against the tracking GT (gt.txt, conf 0 rows = ignore regions).

    python eval_map.py --videos /media/.../51_203_20261201_184542_184642.mp4 ... \
        --run yolo26m.pt:1920 --run yolov8s.pt:1920 --run yolo26m.pt:genio --run yolov8s.pt:genio

Each --run is <weights>:<input>:
  1920   ultralytics letterbox to imgsz 1920 (3840x1920 -> 1920x960), as on the AMD machine (integrate/config.yaml)
  640    ultralytics letterbox to imgsz 640 (-> 640x320)
  genio  as on the Genio 720: resize to 1920x960, then stretch to 640x640 (no letterbox, aspect not kept)
The GT for <video>.mp4 is groundtruth/<video>/gt/gt.txt; every decoded frame n (from 1) is scored against its rows.
Detections are cached in --cache-dir (re-running only re-scores).

Metric = COCO AP for one class: detections sorted by score, greedily matched to the unmatched GT box with the highest
IoU >= t; a detection that matches no GT but lies on an ignore region (intersection / detection area >= t) is neither
TP nor FP; 101-point interpolated precision. AP50 at t = 0.5, AP = mean over t = 0.50:0.05:0.95. Also precision and
recall at --deploy-conf (0.55, the pipeline's threshold) and IoU 0.5.
Note: the GT was made from yolo26x boxes (people yolo26x never found are missing), so it favours models like yolo26x;
use the numbers to compare models / inputs, not as absolute accuracy. Box edges are not hand-drawn: trust AP50 most.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from eval_idf1 import load

HERE = Path(__file__).resolve().parent
THRESHOLDS = np.arange(0.5, 0.96, 0.05)


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """IoU (n, m) and intersection / area of a (n, m)."""
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    area_b = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None]
    return inter / (area_a + area_b - inter + 1e-9), inter / (area_a + 1e-9)


def load_gt(path: Path) -> tuple[dict, dict]:
    gt, ign = defaultdict(list), defaultdict(list)
    for f, _, x, y, w, h, c in load(str(path)):
        (gt if c != 0 else ign)[f].append((x, y, x + w, y + h))
    return gt, ign


def detect_video(video: str, weights: str, mode: str, cache: Path) -> dict[int, np.ndarray]:
    """frame -> (n, 5) x1 y1 x2 y2 score in source pixels."""
    if cache.exists():
        z = np.load(cache)
        return {int(k[1:]): z[k] for k in z.files}
    from ultralytics import YOLO

    model = YOLO(weights)
    cap = cv2.VideoCapture(video)
    out, f = {}, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        f += 1
        H, W = img.shape[:2]
        if mode == "genio":
            sq = cv2.resize(cv2.resize(img, (1920, 960), interpolation=cv2.INTER_LINEAR), (640, 640),
                            interpolation=cv2.INTER_LINEAR)
            r = model(sq, imgsz=640, conf=0.001, classes=[0], quantize=16, verbose=False)[0]
            scale = np.array([W / 640, H / 640, W / 640, H / 640], np.float32)
        else:
            r = model(img, imgsz=int(mode), conf=0.001, classes=[0], quantize=16, verbose=False)[0]
            scale = np.ones(4, np.float32)
        b = r.boxes
        out[f] = np.c_[b.xyxy.cpu().numpy() * scale, b.conf.cpu().numpy()].astype(np.float32)
        if f % 300 == 0:
            print(f"  {Path(video).stem} {Path(weights).stem}:{mode} frame {f}", flush=True)
    cap.release()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"f{k}": v for k, v in out.items()})
    return out


def score(dets: dict, gt: dict, ign: dict, deploy_conf: float) -> dict:
    """AP50, AP50:95, and P/R at deploy_conf, pooled over all frames given."""
    records = {t: [] for t in THRESHOLDS}  # (score, 1 = TP / 0 = FP)
    n_gt = sum(len(v) for v in gt.values())
    for f in set(dets) | set(gt):
        d = dets.get(f, np.zeros((0, 5), np.float32))
        d = d[np.argsort(-d[:, 4], kind="stable")]
        g = np.array(gt.get(f, []), np.float32).reshape(-1, 4)
        ig = np.array(ign.get(f, []), np.float32).reshape(-1, 4)
        ious = iou_xyxy(d[:, :4], g)[0] if len(d) and len(g) else np.zeros((len(d), len(g)))
        on_ign = iou_xyxy(d[:, :4], ig)[1].max(1) if len(d) and len(ig) else np.zeros(len(d))
        for t in THRESHOLDS:
            used = np.zeros(len(g), bool)
            for i in range(len(d)):
                cand = np.where(~used & (ious[i] >= t), ious[i], -1)
                j = int(cand.argmax()) if len(g) else -1
                if j >= 0 and cand[j] >= 0:
                    used[j] = True
                    records[t].append((d[i, 4], 1))
                elif on_ign[i] < t:
                    records[t].append((d[i, 4], 0))
    res = {}
    aps = []
    for t in THRESHOLDS:
        r = np.array(records[t], np.float64).reshape(-1, 2)
        r = r[np.argsort(-r[:, 0], kind="stable")]
        tp = np.cumsum(r[:, 1])
        fp = np.cumsum(1 - r[:, 1])
        rec = tp / max(n_gt, 1)
        prec = tp / np.maximum(tp + fp, 1e-9)
        prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec  # precision envelope
        pts = np.linspace(0, 1, 101)
        idx = np.searchsorted(rec, pts, side="left")
        ap = np.mean([prec[i] if i < len(prec) else 0.0 for i in idx])
        aps.append(ap)
        if abs(t - 0.5) < 1e-6:
            k = r[:, 0] >= deploy_conf
            tp_d = r[k, 1].sum()
            res["P"] = tp_d / max(k.sum(), 1)
            res["R"] = tp_d / max(n_gt, 1)
    res["AP50"], res["AP"] = aps[0], float(np.mean(aps))
    res["n_gt"] = n_gt
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", nargs="+", required=True)
    p.add_argument("--run", action="append", required=True, help="<weights>:<1920|640|genio>, repeatable")
    p.add_argument("--cache-dir", default=str(HERE / "_map_cache"))
    p.add_argument("--deploy-conf", type=float, default=0.55)
    args = p.parse_args()

    runs = [r.rsplit(":", 1) for r in args.run]
    table = defaultdict(dict)  # run -> video -> result
    pooled = {tuple(r): ({}, {}, {}) for r in runs}
    for vi, video in enumerate(args.videos):
        stem = Path(video).stem
        gt, ign = load_gt(HERE / stem / "gt" / "gt.txt")
        for weights, mode in runs:
            dets = detect_video(video, weights, mode, Path(args.cache_dir) / f"{stem}__{Path(weights).stem}_{mode}.npz")
            table[f"{Path(weights).stem}:{mode}"][stem] = score(dets, gt, ign, args.deploy_conf)
            pd, pg, pi = pooled[(weights, mode)]  # frames of every video in one pool: key (video, frame)
            pd.update({(vi, f): v for f, v in dets.items()})
            pg.update({(vi, f): v for f, v in gt.items()})
            pi.update({(vi, f): v for f, v in ign.items()})

    print(f"\nperson detection, IoU 0.5 for P / R; P and R at conf >= {args.deploy_conf}")
    for run, per_video in table.items():
        print(f"\n{run}")
        print(f"  {'video':34} {'GT boxes':>8} {'AP50':>6} {'AP50:95':>8} {'P':>6} {'R':>6}")
        for stem, r in per_video.items():
            print(f"  {stem:34} {r['n_gt']:>8} {r['AP50']:>6.3f} {r['AP']:>8.3f} {r['P']:>6.3f} {r['R']:>6.3f}")
    print(f"\nall videos pooled")
    print(f"  {'run':22} {'AP50':>6} {'AP50:95':>8} {'P':>6} {'R':>6}")
    for (weights, mode), (pd, pg, pi) in pooled.items():
        r = score(pd, pg, pi, args.deploy_conf)
        print(f"  {Path(weights).stem + ':' + mode:22} {r['AP50']:>6.3f} {r['AP']:>8.3f} {r['P']:>6.3f} {r['R']:>6.3f}")


if __name__ == "__main__":
    main()
