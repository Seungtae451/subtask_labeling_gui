# Subtask label GUI — design

Developer notes on why the tool works the way it does. For usage see [docs/MANUAL.md](docs/MANUAL.md).

## Intent
Label subtask segments on the **head/body camera** video of RB-Y1 teleoperation data (LeRobot format), with optional
AI-drafted segments from an open-source vision model on one RTX 4090 (24 GB). Fully offline, one Python file.

## Goals
- Load a LeRobot dataset from a local folder, play the head-camera video, edit/save subtask segments.
- Draft segments with a local VLM, then a human checks and accepts.

## Non-goals / anti-goals
- No network access of any kind (no HF Hub, AWS, GCP, no downloads at runtime). Failing safe beats convenience.
- No wrist camera in the UI. No multi-user, no auth.
- Never touch videos. Dataset files (data/*.parquet, meta/info.json) change only on Accept/Sync, atomically,
  with a first-touch backup in `<dataset>/.subtask_label_backup/`.

## Layout
```
subtask_labeling_gui/
  subtask_label_gui.py      # the whole app (server + embedded page + selftest)
  models/<model-name>/      # user downloads on the GPU machine; code only reads it (git-ignored)
  docs/MANUAL.md            # Korean user manual
  AGENTS.md                 # install/run steps for AI coding agents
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
  rules: missing / unknown / repeated label, 0<=start<end<=duration, no overlap, template order, and no gaps
  (user rule: every moment belongs to a subtask; tolerance 0.05 s). Editing keeps neighbouring boundaries linked, so a
  drag/S/E/delete moves the adjacent segment too and can never open a gap; this link cannot be turned off.
  Working store: `<dataset>/meta/subtask_annotations.json` atomically (temp file + replace), with an approved flag per
  episode (drafts, AI/human source, templates have no home in the official format).
- **Official output** (user asked for the official LeRobot format): on Accept, the episode's subtasks go into the
  `language_persistent` column of data/*.parquet exactly as `lerobot-annotate` writes it (lerobot 0.7.0,
  `datasets/language.py`, `annotations/steerable_pipeline/writer.py`): one row per subtask
  `{role: assistant, content: label, style: subtask, timestamp: start snapped to a frame, camera: null, tool_calls: null}`,
  the episode's full list repeated on every frame, `language_events` added empty, both declared in info.json features
  as dtype `language`. Start-only rows mean the format itself has no gaps. Un-accepting (Save draft) or **Clear labels** (drops the
  episode from the JSON too) clears the episode's subtask rows; rows from other tools (plan/memory, episodes this tool never labelled) are kept. The older
  `subtask_index` + `meta/subtasks.parquet` form is dropped by lerobot's own writer, so it is not written.
- **AI draft**: sample <=24 frames of the head camera with timestamps, send to the local VLM, ask for JSON
  `{"segments":[{"step":1,"start":..,"end":..}]}`, validate, fill to full coverage, show for human review.
  Model loaded lazily on first click. Batch mode drafts every unlabeled episode (optionally redoing untouched
  `source: ai` drafts) and never overwrites human-saved or approved episodes.
- **Learning from corrections** (user decision): in-context few-shot, not fine-tuning. Each draft prompt carries up to
  `--examples` (default 2) approved episodes with the same label list, preferring the same task then similar length,
  shown as ~10 frames plus frames 0.4 s either side of each human boundary, and per-step median durations. LoRA only
  if few-shot proves insufficient, to be discussed first.
- **Model pick**: default `Qwen3-VL-8B-Instruct` (bf16, ~17 GB) via `transformers`; any folder under `models/` with a
  `config.json` is selectable (GPTQ via gptqmodel/optimum, `--load-4bit` via bitsandbytes). `enable_thinking` is passed
  only to chat templates that use it. PaliGemma is not recommended: single-image, weak at multi-frame temporal reasoning.

## Open risks
Unverified on real RB-Y1 data and on the 4090 machine (no access from here); AV1 playback; VLM temporal accuracy
is the weakest part, hence mandatory human review.
