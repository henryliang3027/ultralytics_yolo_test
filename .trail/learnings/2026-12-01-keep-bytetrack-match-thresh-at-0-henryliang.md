---
title: "Keep ByteTrack match_thresh at 0.8: lowering it to stop one ID switch fragments seated people"
author: HenryLiang
date: 2026-12-01
branch: main
cost: { minutes: 1, tokens: 1365 }
id: l-3549e0ec
scope: repo
status: active
src: agent
touches:
  - integrate/config.yaml
---

## Decided
- ByteTrack with `match_thresh: 0.8` (yolo26m, conf 0.55, track_buffer 30) is the setting to keep. On the only clip with ID ground truth, 51_203_20261126_104149_104223 (30 fps, 4 people), it scores IDF1 0.909 with 9 predicted IDs.

## Tried and ruled out
- `match_thresh: 0.75`. It was picked to stop one ID switch: in 20261123_124935_125035 (51_203, 12:49:53) a woman carrying a box crossed in front of a man, ByteTrack at 0.8 moved his track to her, and the mixed track made the shared-gallery service keep him as two global IDs (same-camera co-occurrence blocks the merge). At 0.75 his track breaks instead of switching. But on the ground-truth clip IDF1 fell to 0.733 with 16 IDs: seated people's boxes shift slightly and their tracks break. One crossing case is not worth that.
- Even at 0.75 the crossing was only half fixed: the new tracks started on the wrong person for a few frames.

## Watch out
- Judge tracker settings with IDF1 on a labelled clip (`detect.py --use_tracker --save_mot`, then `groundtruth/eval_idf1.py`), not on one hand-picked event.
- `detect.py --output` with a dot in a folder name (e.g. `idf_0.8`) is treated as a file path.

In the code: integrate/config.yaml tracker.match_thresh / tracker.tracker_type; expirement/detection/detect.py --save_mot; groundtruth/eval_idf1.py.
