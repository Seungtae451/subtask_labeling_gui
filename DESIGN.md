# Subtask label GUI — design (planning stage, nothing built yet)

## Intent
Label subtask segments on the **head/body camera** video of RB-Y1 teleoperation data (LeRobot format), with optional
AI-drafted segments from an open-source vision model on one RTX 4090 (24 GB). Fully offline, one Python file.

## Goals
- Load a LeRobot dataset from a local folder, play the head-camera video, edit/save subtask segments.
- Draft segments with a local VLM, then a human checks and accepts.

## Non-goals / anti-goals
- No network access of any kind (no HF Hub, AWS, GCP, no downloads at runtime). Failing safe beats convenience.
- No wrist camera in the UI. No dataset export / parquet rewriting (v1). No multi-user, no auth.
- Never modify LeRobot's own files; labels go to a separate JSON.

## Layout
```
Gui/
  subtask_label_gui.py      # the whole app
  models/<model-name>/      # user downloads on the GPU machine; code only reads it
```

## Decisions (my calls unless noted)
- **Run mode** (user chose Python): `python subtask_label_gui.py --dataset <dir> [--model models/<name>]`;
  stdlib `http.server` bound to 127.0.0.1 serves an embedded HTML/JS page; open in browser.
- **Offline guarantee**: set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` before any import; load the model only from the
  local path (`local_files_only=True`); no `requests`/`urllib` use; server bound to loopback only.
- **Dataset**: read `meta/info.json`; support v2.1 (one mp4 per episode) and v3 (many episodes per mp4, cut by
  `from_timestamp`/`to_timestamp` from `meta/episodes`). Camera list = video features, `wrist`/`hand` keys hidden,
  first remaining key is the default; a dropdown can override (RB-Y1 key names not yet seen).
- **Playback**: serve the mp4 with Range requests; the page seeks to `offset + t`, so no re-encoding for v3.
  Risk: browser cannot decode AV1 -> fall back to a cached H.264 transcode via PyAV (only if needed).
- **Labels**: user-defined ordered template; segments `{label,start,end}` in episode seconds. Checks reuse the earlier
  rules: missing / unknown / repeated label, 0<=start<end<=duration, no overlap, template order. Gaps allowed.
  Saved to `<dataset>/meta/subtask_annotations.json` atomically (temp file + replace), with an approved flag per episode.
- **AI draft**: sample <=24 frames of the head camera with timestamps, send to the local VLM, ask for JSON
  `{"segments":[{"step":1,"start":..,"end":..}]}`, validate, show for human review. Model loaded lazily on first click.
- **Model pick**: Qwen2.5-VL-7B-Instruct (bf16, ~16 GB) or Qwen3-VL-8B via `transformers`. PaliGemma is not
  recommended: single-image, weak at multi-frame temporal reasoning. Model name is one constant/CLI flag.

## Left to the builder
Exact RB-Y1 camera keys, frame count/resolution tuning for 24 GB, transformers version specifics, UI polish.

## Open risks
Unverified on real RB-Y1 data and on the 4090 machine (no access from here); AV1 playback; VLM temporal accuracy
is the weakest part, hence mandatory human review.
