"""Detection ground truth (for mAP) from a tracking gt.txt: every frame of the video becomes one image.

    python make_det_gt.py --gt 51_203_20261201_184542_184642/gt/gt.txt \
        --video /path/51_203_20261201_184542_184642.mp4 --out-dir 51_203_20261201_184542_184642/det

Writes two files to --out-dir, named after the video:
  <video>_coco.json        COCO detection format, one category "person" (id 1). Image id = frame number (from 1, as in
                           gt.txt); file_name = <video>_<frame:06d>.jpg. gt.txt rows with conf 0 (ignore regions:
                           tiny seated heads etc.) become iscrowd=1 boxes, so pycocotools counts detections on them
                           neither as true nor as false positives. Frames without people are listed as images too.
  <video>_yolo_labels.zip  labels/<video>_<frame:06d>.txt, YOLO format "0 cx cy w h" (normalised), one file per frame,
                           empty for frames without people. YOLO format has no ignore regions: those boxes are left out.
Frame n is the n-th decoded frame (cv2.VideoCapture / ffmpeg -vsync 0 ... %06d.jpg with -start_number 1).
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import cv2

from eval_idf1 import load


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    stem = Path(args.video).stem
    rows = load(args.gt)
    n_frames = max(n_frames, max(r[0] for r in rows))

    by_frame: dict[int, list] = {f: [] for f in range(1, n_frames + 1)}
    for f, _, x, y, w, h, c in rows:  # clip to the image (a few prelabel boxes touch the border)
        x1, y1, x2, y2 = max(x, 0.0), max(y, 0.0), min(x + w, W), min(y + h, H)
        if x2 > x1 and y2 > y1:
            by_frame[f].append((x1, y1, x2 - x1, y2 - y1, c == 0))

    images, anns = [], []
    for f, boxes in by_frame.items():
        images.append({"id": f, "file_name": f"{stem}_{f:06d}.jpg", "width": W, "height": H, "frame": f})
        for x, y, w, h, ignore in boxes:
            anns.append({"id": len(anns) + 1, "image_id": f, "category_id": 1, "bbox": [round(v, 2) for v in (x, y, w, h)],
                         "area": round(w * h, 2), "iscrowd": int(ignore)})
    coco = {"info": {"description": f"person detection GT for {stem}, from {Path(args.gt).name}"},
            "images": images, "annotations": anns, "categories": [{"id": 1, "name": "person"}]}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}_coco.json").write_text(json.dumps(coco))
    with zipfile.ZipFile(out / f"{stem}_yolo_labels.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f, boxes in by_frame.items():
            lines = [f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}"
                     for x, y, w, h, ignore in boxes if not ignore]
            z.writestr(f"labels/{stem}_{f:06d}.txt", "\n".join(lines) + ("\n" if lines else ""))
    n_ign = sum(a["iscrowd"] for a in anns)
    print(f"{stem}: {n_frames} frames ({sum(1 for b in by_frame.values() if any(not i for *_, i in b))} with people), "
          f"{len(anns) - n_ign} person boxes, {n_ign} ignore boxes -> {out}")


if __name__ == "__main__":
    main()
