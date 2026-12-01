---
title: "TrackTrack's lost-track buffer counts frames, so scale it with the camera's fps"
author: HenryLiang
date: 2026-11-26
branch: main
cost: { minutes: 1, tokens: 1659 }
id: l-4334c770
scope: repo
status: active
src: agent
touches:
  - integrate/config.yaml
  - expirement/detection/detect.py
  - groundtruth/eval_idf1.py
---

## Decided
- `track_buffer` is a number of processed frames, not seconds. At 30 fps, 30 frames keep a lost track for only 1 s; at 15 fps the same value keeps it for 2 s. Set it to fps × the seconds you want to survive a detection gap (e.g. 60 at 30 fps, 30 at 15 fps for 2 s).
- Measured on cam1 51_203_20261126_104149_104223 (4 people, ID ground truth built from yolo26x boxes plus manual identity merge), yolo26s conf 0.55, no Re-ID:
  - 30 fps, buffer 30: IDF1 0.443, 20 predicted IDs. Each seated person was split once, always after a 34–50 frame (1.1–1.7 s) detection gap.
  - Same video with every 2nd frame (15 fps), buffer 30: IDF1 0.714. The same gaps are 17–25 frames, under the buffer, so no seated split.
  - 30 fps, buffer 60: IDF1 0.683, seated people back to one ID each.
- Detection accuracy does NOT change with fps: every-2nd-frame mAP50 / recall match the 30 fps set within 0.01 for yolo26s/m/l.

## Watch out
- The walking person's IDF1 stays 0.37–0.49 whatever the buffer: his splits come after short gaps from box-shape jumps (matching cost > match_thresh), not from the buffer.
- IDR is capped by detection recall (yolo26s at conf 0.55 misses ~30% here), so improving recall (yolo26m, lower conf) also shortens the gaps.

In the code: `integrate/config.yaml` tracker.track_buffer; `expirement/detection/detect.py --use_tracker --save_mot` writes MOT tracks; GT and preds in `groundtruth/51_203_20261126_104149_104223{,_every2}/`; score with `groundtruth/eval_idf1.py`. The 15 fps video is `cut/output/51_203_20261126_104149_104223_every2.mkv` (FFV1 lossless, even frames).
