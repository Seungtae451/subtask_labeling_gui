#!/usr/bin/env python3
"""Subtask labeling GUI for local LeRobot datasets (head camera + local vision-language model draft).

Run:   python subtask_label_gui.py --dataset /path/to/lerobot_dataset
Needs: pyarrow (LeRobot v3 episode table), av (frame sampling). For the AI draft also torch + transformers
(+ gptqmodel/optimum for a GPTQ model, or bitsandbytes with --load-4bit).
Fully offline: serves on 127.0.0.1 only, never calls the network, loads the model from a local folder only.
"""
import os

# Must be set before transformers / huggingface_hub are imported anywhere.
for _name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_name] = "1"

import argparse
import json
import math
import re
import shutil
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
DEFAULT_MODEL = MODELS_DIR / "Qwen3-VL-8B-Instruct"
GAP_TOL = 0.05  # seconds; edge-drag rounding must not count as a gap
HIDDEN_CAMERA = re.compile(r"wrist|hand", re.I)  # only the head/body camera is shown
LOCK = threading.RLock()
GPU_LOCK = threading.Lock()
BATCH = {"running": False, "stop": False, "done": 0, "total": 0, "current": None, "failed": [], "examples": []}
APP = {"ds": None, "model": None, "models": {}, "port": 0, "load_4bit": False, "examples": 2}


# ----------------------------------------------------------------------------- labels

def validate_segments(segments, labels, duration):
    """Return a list of human-readable problems; empty list means the segments are acceptable."""
    issues = []
    counts = {}
    for seg in segments:
        counts[seg["label"]] = counts.get(seg["label"], 0) + 1
    issues += [f"Missing label: {name}" for name in labels if name not in counts]
    issues += [f"Unknown label: {name}" for name in counts if name not in labels]
    issues += [f"Repeated label: {name}" for name, n in counts.items() if n > 1]
    if any(not (0 <= s["start"] < s["end"] <= duration + 0.0005) for s in segments):
        return issues + ["Each segment needs 0 <= start < end <= episode length."]
    ordered = sorted(segments, key=lambda s: s["start"])
    if any(a["end"] > b["start"] for a, b in zip(ordered, ordered[1:])):
        issues.append("Segments overlap.")
    if ordered:
        spans = [(0.0, ordered[0]["start"])] + [(a["end"], b["start"]) for a, b in zip(ordered, ordered[1:])] \
            + [(ordered[-1]["end"], duration)]
        holes = [f"{a:.2f}-{b:.2f}s" for a, b in spans if b - a > GAP_TOL]
        if holes:
            issues.append("Gaps - every moment must belong to a subtask: " + ", ".join(holes))
    order = [labels.index(s["label"]) for s in ordered if s["label"] in labels]
    if any(a > b for a, b in zip(order, order[1:])):
        issues.append("Labels are out of template order.")
    return issues


def clean_segments(raw):
    out = []
    for seg in raw or []:
        try:
            start, end = float(seg["start"]), float(seg["end"])
            label = str(seg["label"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("Malformed segment.")
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError("Malformed segment time.")
        out.append({"label": label, "start": round(start, 3), "end": round(end, 3)})
    return out


def parse_draft(text, labels, duration):
    """Turn the model's JSON answer into segments. Lenient: skips unusable entries, clamps times."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise ValueError("The model did not return JSON.")
    try:
        items = json.loads(match.group(0)).get("segments", [])
    except (ValueError, AttributeError) as exc:
        raise ValueError("The model returned unreadable JSON.") from exc
    out = []
    for item in items if isinstance(items, list) else []:
        try:
            step, start, end = int(item["step"]), float(item["start"]), float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        start, end = max(0.0, start), min(duration, end)
        if 1 <= step <= len(labels) and math.isfinite(start) and math.isfinite(end) and start < end:
            out.append({"label": labels[step - 1], "start": round(start, 2), "end": round(end, 2)})
    return fill_gaps(out, duration)


def fill_gaps(segs, duration):
    """Make the segments tile 0..duration: first starts at 0, last ends at duration, neighbours meet at the
    midpoint of their gap/overlap. A step the model skipped is not invented; it stays missing for the human."""
    segs = sorted(segs, key=lambda s: s["start"])
    if segs:
        segs[0]["start"], segs[-1]["end"] = 0.0, math.floor(duration * 100) / 100  # floor: rounding up would pass the video end
        for a, b in zip(segs, segs[1:]):
            a["end"] = b["start"] = round((a["end"] + b["start"]) / 2, 2)
    return [s for s in segs if s["start"] < s["end"]]


# ----------------------------------------------------------------------------- dataset

def write_json_atomic(path, data, indent=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", delete=False, encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        tmp = Path(f.name)
    tmp.replace(path)

# ----------------------------------------------------------------------------- official LeRobot format
# Same layout `lerobot-annotate` (lerobot >= 0.5, datasets/language.py) writes: a `language_persistent` column in
# data/*.parquet. Every frame of an episode carries the episode's full list of persistent rows; a subtask row is
# {"role": "assistant", "content": <label>, "style": "subtask", "timestamp": <start, snapped to a frame>,
#  "camera": None, "tool_calls": None}, active from its timestamp until the next subtask row (so no gaps by design).

LANG_PERSISTENT, LANG_EVENTS = "language_persistent", "language_events"
LANG_FEATURE = {"dtype": "language", "shape": [1], "names": None}
BACKUP_DIR = ".subtask_label_backup"  # first-touch copies of every file this tool rewrites, under the dataset root


def lang_row_type(with_timestamp):
    fields = [("role", "string"), ("content", "string"), ("style", "string")] + \
        ([("timestamp", "float32")] if with_timestamp else []) + [("camera", "string")]
    import pyarrow as pa
    return pa.struct([pa.field(n, getattr(pa, t)(), nullable=(n != "role" and n != "timestamp")) for n, t in fields]
                     + [pa.field("tool_calls", pa.list_(pa.string()), nullable=True)])


def snap(t, frame_ts):
    return min(frame_ts, key=lambda f: abs(f - t))


def subtask_rows(segments, frame_ts):
    """Persistent rows for one episode's segments, starts snapped to that episode's exact frame timestamps."""
    rows, last = [], None
    for seg in sorted(segments, key=lambda s: s["start"]):
        ts = snap(seg["start"], frame_ts)
        if last is not None and ts <= last:
            raise ValueError(f"Subtask '{seg['label']}' is shorter than one frame.")
        rows.append({"role": "assistant", "content": seg["label"], "style": "subtask", "timestamp": float(ts),
                     "camera": None, "tool_calls": None})
        last = ts
    return rows


def backup_once(root, path):
    dest = root / BACKUP_DIR / path.relative_to(root)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp")
        shutil.copy2(path, tmp)
        tmp.replace(dest)


def rewrite_parquet(path, table):
    """Atomic: write a sibling temp file (one row group per episode, like LeRobot), fsync, then rename over."""
    import pyarrow.parquet as pq
    eps = table.column("episode_index").to_pylist()
    tmp = path.with_name(f".{path.name}.tmp")
    writer = pq.ParquetWriter(str(tmp), table.schema, compression="snappy", use_dictionary=True)
    try:
        start = 0
        for i in range(1, len(eps) + 1):
            if i == len(eps) or eps[i] != eps[start]:
                writer.write_table(table.slice(start, i - start), row_group_size=i - start)
                start = i
    finally:
        writer.close()
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def write_language_file(root, path, updates):
    """Replace the subtask rows of the episodes in `updates` ({episode: [rows] (empty = clear)}) inside one data
    parquet. Other persistent styles (plan/memory/... from lerobot-annotate) and other episodes are kept as they are.
    Returns False when nothing had to change (no subtask column yet and nothing to add)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    names = table.column_names
    if LANG_PERSISTENT not in names and not any(updates.values()):
        return False
    eps = table.column("episode_index").to_pylist()
    old_p = table.column(LANG_PERSISTENT).to_pylist() if LANG_PERSISTENT in names else [[] for _ in eps]
    keys = [f.name for f in lang_row_type(True)]
    new_p = []
    for ep, rows in zip(eps, old_p):
        rows = [{k: r.get(k) for k in keys} for r in rows or []]
        if ep in updates:
            rows = [r for r in rows if r["style"] != "subtask"] + [dict(r) for r in updates[ep]]
            rows.sort(key=lambda r: (float(r["timestamp"]), r["style"] or "", r["role"] or ""))
        new_p.append(rows)
    p_type = table.schema.field(LANG_PERSISTENT).type if LANG_PERSISTENT in names else pa.list_(lang_row_type(True))
    events = table.column(LANG_EVENTS) if LANG_EVENTS in names else \
        pa.array([[] for _ in eps], type=pa.list_(lang_row_type(False)))
    keep = [n for n in names if n not in (LANG_PERSISTENT, LANG_EVENTS)]
    try:
        persistent = pa.array(new_p, type=p_type)
    except (pa.ArrowNotImplementedError, pa.ArrowInvalid, pa.ArrowTypeError):
        persistent = pa.array(new_p)  # existing column typed in a way pyarrow cannot build from Python: infer, as LeRobot does
    out = pa.Table.from_arrays([table.column(n) for n in keep] + [persistent, events],
                               names=keep + [LANG_PERSISTENT, LANG_EVENTS])
    backup_once(root, path)
    rewrite_parquet(path, out)
    return True


class Dataset:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise ValueError(f"No meta/info.json in {self.root}")
        self.info = json.loads(info_path.read_text(encoding="utf-8"))
        self.fps = float(self.info.get("fps") or 30)
        features = self.info.get("features", {})
        self.cams = [k for k, v in features.items() if v.get("dtype") == "video" and not HIDDEN_CAMERA.search(k)]
        if not self.cams:
            raise ValueError("No head/body camera video feature found (wrist/hand cameras are hidden).")
        self.v3 = str(self.info.get("codebase_version", "")).startswith("v3")
        self.episodes = {row["episode_index"]: row for row in self._read_episodes()}
        if not self.episodes:
            raise ValueError("No episodes found in meta/.")
        self.written = []  # dataset files the last save rewrote
        self.ann_path = self.root / "meta" / "subtask_annotations.json"
        self.ann = json.loads(self.ann_path.read_text(encoding="utf-8")) if self.ann_path.is_file() else {}
        self.ann.setdefault("templates", {})
        self.ann.setdefault("episodes", {})

    def _read_episodes(self):
        folder = self.root / "meta" / "episodes"
        files = sorted(folder.rglob("*.parquet")) if folder.is_dir() else []
        if files:
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise ValueError("pyarrow is required to read LeRobot v3 episode tables.") from exc
            rows = []
            for f in files:
                names = [n for n in pq.read_schema(f).names
                         if n in ("episode_index", "length", "tasks", "data/chunk_index", "data/file_index")
                         or n.startswith("videos/")]
                rows += pq.read_table(f, columns=names).to_pylist()
            return rows
        jsonl = self.root / "meta" / "episodes.jsonl"
        if jsonl.is_file():
            return [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        return []

    def video(self, ep, cam):
        """Return (mp4 path, offset seconds inside that file, duration seconds) for one episode and camera."""
        if cam not in self.cams or ep not in self.episodes:
            raise KeyError("Unknown episode or camera.")
        row = self.episodes[ep]
        template = self.info["video_path"]
        if self.v3:
            ci, fi = row[f"videos/{cam}/chunk_index"], row[f"videos/{cam}/file_index"]
            start, end = row[f"videos/{cam}/from_timestamp"], row[f"videos/{cam}/to_timestamp"]
            path = self.root / template.format(video_key=cam, chunk_index=ci, file_index=fi)
            return path, float(start), float(end) - float(start)
        chunk = ep // int(self.info.get("chunks_size", 1000))
        path = self.root / template.format(video_key=cam, episode_chunk=chunk, episode_index=ep)
        return path, 0.0, float(row["length"]) / self.fps

    def data_file(self, ep):
        """The data parquet that holds this episode's frames."""
        row, template = self.episodes[ep], self.info.get("data_path", "")
        if self.v3:
            path = template.format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
        else:
            path = template.format(episode_chunk=ep // int(self.info.get("chunks_size", 1000)), episode_index=ep)
        path = self.root / path
        if not path.is_file():
            raise FileNotFoundError(f"Data file for episode {ep} not found: {path}")
        return path

    def frame_times(self, ep):
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        table = pq.read_table(self.data_file(ep), columns=["episode_index", "timestamp"])
        ts = table.filter(pc.equal(table["episode_index"], ep))["timestamp"].to_pylist()
        if not ts:
            raise ValueError(f"Episode {ep} has no frames in {self.data_file(ep)}.")
        return sorted(float(t) for t in ts)

    def official_rows(self, ep):
        """What the official column should hold for `ep`: its subtasks if approved, nothing if it is only a draft here,
        None (leave as is) if this tool has no labels for it, e.g. rows another tool such as lerobot-annotate wrote."""
        a = self.ann["episodes"].get(str(ep))
        if not a:
            return None
        return subtask_rows(a["segments"], self.frame_times(ep)) if a.get("approved") else []

    def write_official(self, eps, rows=None):
        """Write the approved labels of `eps` into data/*.parquet (`language_persistent`, as LeRobot does).
        Unapproved episodes get their subtask rows removed, so the dataset only ever carries accepted labels.
        Originals are copied once to <dataset>/.subtask_label_backup/ before the first change. Returns files written."""
        rows = rows or {}
        by_file = {}
        for ep in eps:
            target = rows[ep] if ep in rows else self.official_rows(ep)
            if target is not None:
                by_file.setdefault(self.data_file(ep), {})[ep] = target
        written = []
        for path, updates in sorted(by_file.items()):
            if any(updates.values()):
                self.ensure_language_info()
            if write_language_file(self.root, path, updates):
                written.append(str(path.relative_to(self.root)))
        return written

    def ensure_language_info(self):
        """Declare the language columns in meta/info.json, exactly as lerobot-annotate does."""
        features = self.info.setdefault("features", {})
        if all(features.get(k) == LANG_FEATURE for k in (LANG_PERSISTENT, LANG_EVENTS)):
            return
        path = self.root / "meta" / "info.json"
        backup_once(self.root, path)
        for k in (LANG_PERSISTENT, LANG_EVENTS):
            features[k] = dict(LANG_FEATURE)
        write_json_atomic(path, self.info, indent=4)

    def duration(self, ep):
        return self.video(ep, self.cams[0])[2]

    def status(self, ep):
        a = self.ann["episodes"].get(str(ep))
        return "none" if not a else "approved" if a.get("approved") else "draft"

    def ai_draft(self, ep):
        """True for an unapproved draft the model wrote and the person has not saved since. Drafts saved before
        "source" existed came from the batch button, so they count as AI drafts."""
        a = self.ann["episodes"].get(str(ep))
        return bool(a) and not a.get("approved") and a.get("source", "ai") == "ai"

    def learn_from(self, ep, labels, cam, k):
        """Approved episodes with the same label list, as few-shot examples for drafting `ep`: the person's own
        corrected boundaries teach the model what each step looks like. Same task text first, then closest length.
        Also returns the typical share of the episode each step takes over ALL approved episodes (a timing prior)."""
        approved = []
        for key, a in self.ann["episodes"].items():
            i = int(key)
            if i != ep and i in self.episodes and a.get("approved") and a.get("labels") == labels and a.get("segments"):
                approved.append((i, a["segments"]))
        prior = step_prior([(segs, self.duration(i)) for i, segs in approved], labels)
        task = (self.episodes[ep].get("tasks") or [""])[0] if ep in self.episodes else ""
        dur = self.duration(ep) if ep in self.episodes else 0.0
        approved.sort(key=lambda x: ((self.episodes[x[0]].get("tasks") or [""])[0] != task,
                                     abs(self.duration(x[0]) - dur), x[0]))
        examples = []
        for i, segs in approved[:max(0, k)]:
            video, offset, duration = self.video(i, cam)
            examples.append({"ep": i, "video": video, "offset": offset, "duration": duration,
                             "segments": [dict(s) for s in segs]})
        return examples, prior

    def summary(self):
        eps = []
        for i in sorted(self.episodes):
            tasks = self.episodes[i].get("tasks") or []
            eps.append({"i": i, "dur": round(self.duration(i), 2), "task": tasks[0] if tasks else "",
                        "status": self.status(i), "ai": self.ai_draft(i), "n": len(self.ann["episodes"].get(str(i), {}).get("segments", []))})
        default = self.cams[0]
        return {"name": self.root.name, "root": str(self.root), "fps": self.fps, "cams": self.cams,
                "default_cam": default, "episodes": eps, "templates": self.ann["templates"]}

    def save_template(self, name, labels):
        name, labels = name.strip(), [str(x).strip() for x in labels]
        if not name or not labels or not all(labels) or len(set(labels)) != len(labels):
            raise ValueError("Give the template a name and distinct, non-empty labels.")
        self.ann["templates"][name] = labels
        write_json_atomic(self.ann_path, self.ann)

    def review(self, ep, template, segments):
        labels = self.ann["templates"].get(template)
        if not labels:
            raise ValueError("Select or create a label template first.")
        segments = clean_segments(segments)
        return labels, segments, validate_segments(segments, labels, self.duration(ep))

    def save(self, ep, template, segments, approve, source="human"):
        """source: "ai" for an untouched model draft, "human" once the person saved it (only "ai" drafts are redone)."""
        self.written = []
        labels, segments, issues = self.review(ep, template, segments)
        if approve and issues:
            return issues
        was_approved = self.status(ep) == "approved"
        if approve:  # dataset first: if the official write fails, the episode is not marked approved
            try:
                rows = subtask_rows(segments, self.frame_times(ep))
            except ValueError as exc:
                return [str(exc)]
            self.written = self.write_official([ep], {ep: rows})
        self.ann["episodes"][str(ep)] = {"template": template, "labels": labels, "segments": segments,
                                         "approved": approve, "source": source}
        write_json_atomic(self.ann_path, self.ann)
        if not approve and was_approved:  # un-accepted: take its labels back out of the dataset
            self.written = self.write_official([ep])
        return []

    def clear(self, ep):
        """Forget this tool's labels for `ep`: if it was accepted, take its subtask rows back out of data/*.parquet first,
        then drop it from the working JSON so it is unlabeled again. Rows other tools wrote (plan/memory, ...) stay."""
        self.written = []
        a = self.ann["episodes"].get(str(ep))
        if not a:
            return
        if a.get("approved"):
            self.written = self.write_official([ep], {ep: []})
        del self.ann["episodes"][str(ep)]
        write_json_atomic(self.ann_path, self.ann)

    def export_all(self):
        """Bring data/*.parquet in line with the JSON: approved episodes written, drafts cleared, others untouched."""
        return self.write_official(sorted(self.episodes))


# ----------------------------------------------------------------------------- AI draft (local Qwen3-VL)

def step_prior(labelled, labels):
    """[(label, median share of episode, median seconds, n)] from approved (segments, duration) pairs."""
    def median(xs):
        xs = sorted(xs)
        return (xs[len(xs) // 2] + xs[(len(xs) - 1) // 2]) / 2
    out = []
    for name in labels:
        spans = [(s["end"] - s["start"], d) for segs, d in labelled for s in segs if s["label"] == name and d > 0]
        if spans:
            out.append((name, median([a / d for a, d in spans]), median([a for a, _ in spans]), len(spans)))
    return out


def example_times(duration, segments, count=10, near=0.4, cap=16):
    """Frame times for a worked example: a uniform sweep plus one frame just before and just after every
    human-placed boundary, so the model sees exactly what the scene looks like when a step changes."""
    cuts = sorted(s["start"] for s in segments)[1:][:cap // 2]
    out = [round(t, 3) for c in cuts for t in (c - near, c + near) if 0 <= t < duration]
    for t in (duration * (i + 0.5) / count for i in range(count)):
        if all(abs(t - u) >= 0.1 for u in out):  # closer than ~1 frame would read the same image twice
            out.append(round(t, 3))
    return sorted(out)


def draft_prompt(duration, labels, prior=None, worked=False):
    steps = "\n".join(f"{i}. {name}" for i, name in enumerate(labels, 1))
    text = (
        f"You are annotating one robot demonstration filmed by its head camera. It lasts {duration:.1f} seconds. "
        "The frames below are in time order, each preceded by its timestamp in seconds.\n"
        f"Subtask steps, in the expected order:\n{steps}\n"
        "Split the WHOLE episode into these steps. Rules:\n"
        f"- The segments must cover the episode completely with no gaps: the first starts at 0.0, the last ends at {duration:.1f}, "
        "and each segment starts exactly where the previous one ends.\n"
        "- Idle, waiting or transition time belongs to the step in progress or the next step; never leave time unlabeled.\n"
        "- Use each step exactly once, in the order above, with no overlap.\n"
        "- Place each boundary where the visible action changes.\n"
    )
    if worked:
        text += ("- The earlier episodes in this conversation were labeled by a human expert. Place boundaries the same "
                 "way they did: match the visual moment at which each of their steps starts, not just the timing.\n")
    if prior:
        shares = "; ".join(f"{labels.index(name) + 1}. {name} ~{share * 100:.0f}% (~{secs:.1f}s)"
                           for name, share, secs, _n in prior)
        text += (f"- In {max(n for *_, n in prior)} human-checked episodes the typical length of each step was: {shares}. "
                 "Use this as a rough guide only; the frames decide.\n")
    return text + 'Answer with JSON only: {"segments":[{"step":1,"start":0.0,"end":4.2},{"step":2,"start":4.2,"end":9.0}]}'


def answer_json(segments, labels):
    ordered = sorted(segments, key=lambda s: s["start"])
    return json.dumps({"segments": [{"step": labels.index(s["label"]) + 1, "start": round(s["start"], 1),
                                     "end": round(s["end"], 1)} for s in ordered if s["label"] in labels]})


def frames_content(frames):
    content = []
    for t, image in frames:
        content += [{"type": "text", "text": f"t={t:.1f}s"}, {"type": "image", "image": image}]
    return content


def sample_frames(path, offset, duration, count=24, side=448, times=None):
    import av
    targets = sorted(times) if times else [duration * (i + 0.5) / count for i in range(count)]
    count = len(targets)
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        origin = (stream.start_time or 0) * tb
        container.seek(int((origin + offset) / tb), stream=stream)
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            t = frame.time - origin - offset
            if t >= duration:
                break
            if t >= targets[len(frames)]:
                image = frame.to_image()
                image.thumbnail((side, side))
                frames.append((t, image))
                if len(frames) == count:
                    break
    if not frames:
        raise ValueError("No video frames could be read for this episode.")
    return frames


class Drafter:
    def __init__(self, model_dir):
        self.dir = Path(model_dir).expanduser().resolve()
        self.name = self.dir.name
        self.model = self.processor = None
        self.example_cache = {}  # (video, offset, segments) -> frames; examples repeat across a whole batch

    def ready(self):
        return (self.dir / "config.json").is_file()

    def unload(self):
        with GPU_LOCK:
            self.model = self.processor = None
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass

    def _load(self):
        if not self.ready():
            raise ValueError(f"Model folder not found: {self.dir}")
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        args = {"local_files_only": True, "device_map": "auto", "dtype": torch.bfloat16}
        if "quantization_config" in cfg:  # already 4-bit (GPTQ/AWQ): keep the stored format
            args["dtype"] = "auto"
        elif APP["load_4bit"]:  # full-precision weights quantized on the fly (needs bitsandbytes)
            from transformers import BitsAndBytesConfig
            args["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
        self.processor = AutoProcessor.from_pretrained(self.dir, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(self.dir, **args)

    def template_kwargs(self):
        """enable_thinking=False only for chat templates that read it (Qwen3.5 / Qwen3 thinking models). Qwen3-VL
        Instruct's template does not, and transformers then forwards the unknown kwarg to processor.__call__ and
        warns on every draft ("Kwargs passed to processor.__call__ have to be in processor_kwargs")."""
        tpl = getattr(self.processor, "chat_template", None)
        text = json.dumps(tpl) if isinstance(tpl, dict) else str(tpl or "")
        return {"enable_thinking": False} if "enable_thinking" in text else {}

    def example_frames(self, ex, side=336):
        key = (str(ex["video"]), ex["offset"], json.dumps(ex["segments"]))
        if key not in self.example_cache:
            if len(self.example_cache) > 32:
                self.example_cache.clear()
            self.example_cache[key] = sample_frames(ex["video"], ex["offset"], ex["duration"], side=side,
                                                    times=example_times(ex["duration"], ex["segments"]))
        return self.example_cache[key]

    def messages(self, frames, duration, labels, examples=(), prior=None):
        """Chat for one draft. Each approved example is a finished question/answer pair (its frames, then the
        person's own segments as the assistant's reply), so the model copies how this person cuts steps."""
        msgs = []
        for ex in examples:
            msgs.append({"role": "user", "content": [{"type": "text", "text": draft_prompt(ex["duration"], labels)}]
                         + frames_content(self.example_frames(ex))})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer_json(ex["segments"], labels)}]})
        msgs.append({"role": "user", "content": [{"type": "text", "text": draft_prompt(duration, labels, prior, bool(examples))}]
                     + frames_content(frames)})
        return msgs

    def draft(self, path, offset, duration, labels, examples=(), prior=None):
        frames = sample_frames(path, offset, duration)
        msgs = self.messages(frames, duration, labels, examples, prior)
        with GPU_LOCK:
            if self.model is None:
                self._load()
            inputs = self.processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt", **self.template_kwargs()).to(self.model.device)
            out = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return parse_draft(text, labels, duration)


def redraftable(ds, ep, redo):
    return ds.status(ep) == "none" or (redo and ds.ai_draft(ep))


def run_batch(ds, template, labels, cam, redo=False):
    """Draft every unlabeled episode (and, with redo, every untouched AI draft) using the approved episodes as
    examples. Never touches approved work or drafts the person saved by hand."""
    with LOCK:
        todo = [ep for ep in sorted(ds.episodes) if redraftable(ds, ep, redo)]
    BATCH.update(running=True, stop=False, done=0, total=len(todo), current=None, failed=[], examples=[])
    try:
        for ep in todo:
            if BATCH["stop"]:
                break
            BATCH["current"] = ep
            try:
                with LOCK:  # re-read each time: episodes the person approves during the batch teach the rest
                    video, offset, duration = ds.video(ep, cam)
                    examples, prior = ds.learn_from(ep, labels, cam, APP["examples"])
                BATCH["examples"] = [ex["ep"] for ex in examples]
                segs = APP["model"].draft(video, offset, duration, labels, examples, prior)
                with LOCK:
                    if redraftable(ds, ep, redo):  # the user may have saved it meanwhile
                        ds.save(ep, template, segs, False, source="ai")
            except Exception as exc:  # keep going: one bad episode (OOM, unreadable video) must not stop the batch
                BATCH["failed"].append(f"Episode {ep}: {type(exc).__name__}: {exc}")
            BATCH["done"] += 1
    finally:
        BATCH["running"], BATCH["current"] = False, None


def find_models(extra=None):
    """name -> folder for every model under ./models (plus the --model folder)."""
    found = {p.name: p for p in sorted(MODELS_DIR.iterdir()) if (p / "config.json").is_file()} if MODELS_DIR.is_dir() else {}
    if extra:
        found[Path(extra).name] = Path(extra)
    return found


# ----------------------------------------------------------------------------- http

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def host_ok(self):
        # Blocks DNS-rebinding: only requests addressed to this machine's loopback are served.
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.host_ok():
            return self.reply({"error": "Forbidden"}, 403)
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == "/api/state":
                ds, model = APP["ds"], APP["model"]
                self.reply({"dataset": ds.summary() if ds else None, "port": APP["port"],
                            "model": {"ready": model.ready(), "path": str(model.dir), "name": model.name},
                            "models": list(APP["models"])})
            elif url.path == "/api/batch":
                self.reply(dict(BATCH))
            elif url.path == "/api/episode":
                ds, ep = APP["ds"], int(query["ep"])
                cams = {}
                for cam in ds.cams:
                    _, offset, duration = ds.video(ep, cam)
                    cams[cam] = {"url": f"/video?ep={ep}&cam={cam}", "offset": offset, "duration": duration}
                self.reply({"cams": cams, "annotation": ds.ann["episodes"].get(str(ep))})
            elif url.path == "/video":
                self.send_video(APP["ds"].video(int(query["ep"]), query["cam"])[0])
            else:
                self.reply({"error": "Not found"}, 404)
        except (KeyError, ValueError, AttributeError, TypeError, FileNotFoundError) as exc:
            self.reply({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def do_POST(self):
        if not self.host_ok() or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self.reply({"error": "Forbidden"}, 403)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            path = urlparse(self.path).path
            with LOCK:
                if path == "/api/load":
                    APP["ds"] = Dataset(req["path"])
                    return self.reply(APP["ds"].summary())
                if path == "/api/model":
                    if BATCH["running"]:
                        raise ValueError("Wait for the batch draft to finish before switching models.")
                    if req["name"] not in APP["models"]:
                        raise ValueError("Unknown model.")
                    if APP["model"].name != req["name"]:
                        APP["model"].unload()
                        APP["model"] = Drafter(APP["models"][req["name"]])
                    return self.reply({"ready": APP["model"].ready(), "name": APP["model"].name})
                ds = APP["ds"]
                if ds is None:
                    raise ValueError("Load a dataset first.")
                if path == "/api/template":
                    ds.save_template(req["name"], req["labels"])
                    return self.reply({"templates": ds.ann["templates"]})
                if path == "/api/export":
                    return self.reply({"written": ds.export_all()})
                if path == "/api/draftstop":
                    BATCH["stop"] = True
                    return self.reply(dict(BATCH))
                if path == "/api/draftall":
                    labels = ds.ann["templates"].get(req["template"])
                    if not labels:
                        raise ValueError("Select or create a label template first.")
                    if BATCH["running"]:
                        raise ValueError("A batch draft is already running.")
                    if not APP["model"].ready():
                        raise ValueError(f"Model folder not found: {APP['model'].dir}")
                    if req["cam"] not in ds.cams:
                        raise ValueError("Unknown camera.")
                    BATCH["running"] = True  # claim now so a double click cannot start two workers
                    threading.Thread(target=run_batch, args=(ds, req["template"], labels, req["cam"], bool(req.get("redo"))),
                                     daemon=True).start()
                    return self.reply(dict(BATCH))
                ep = int(req["ep"])
                if path == "/api/check":
                    return self.reply({"issues": ds.review(ep, req["template"], req["segments"])[2]})
                if path == "/api/save":
                    issues = ds.save(ep, req["template"], req["segments"], bool(req["approve"]))
                    return self.reply({"issues": issues, "status": ds.status(ep), "written": ds.written}, 422 if issues else 200)
                if path == "/api/clear":
                    ds.clear(ep)
                    return self.reply({"status": ds.status(ep), "written": ds.written})
                if path == "/api/draft":
                    labels = ds.ann["templates"].get(req["template"])
                    if not labels:
                        raise ValueError("Select or create a label template first.")
                    video, offset, duration = ds.video(ep, req["cam"])
                    examples, prior = ds.learn_from(ep, labels, req["cam"], APP["examples"])
            if path == "/api/draft":  # slow: run outside LOCK so the UI stays responsive
                segs = APP["model"].draft(video, offset, duration, labels, examples, prior)
                return self.reply({"segments": segs, "issues": validate_segments(segs, labels, duration),
                                   "examples": [ex["ep"] for ex in examples]})
            self.reply({"error": "Not found"}, 404)
        except (KeyError, ValueError, TypeError, OSError, ImportError, RuntimeError) as exc:
            self.reply({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def send_video(self, path):
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
        if match:
            a, b = match.groups()
            if a:
                start, end = int(a), min(int(b), size - 1) if b else size - 1
            elif b:
                start = max(0, size - int(b))
            status = 206
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                return self.end_headers()
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with path.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser closed or re-seeked the stream


def selftest():
    labels = ["reach", "grasp", "place"]
    seg = lambda n, a, b: {"label": n, "start": a, "end": b}
    assert validate_segments([seg("reach", 0, 1), seg("grasp", 1, 2), seg("place", 2, 3)], labels, 3) == []
    assert "Segments overlap." in validate_segments([seg("reach", 0, 2), seg("grasp", 1, 3), seg("place", 3, 4)], labels, 4)
    assert "Labels are out of template order." in validate_segments(
        [seg("grasp", 0, 1), seg("reach", 1, 2), seg("place", 2, 3)], labels, 3)
    assert "Missing label: place" in validate_segments([seg("reach", 0, 1), seg("grasp", 1, 2)], labels, 3)
    assert validate_segments([seg("reach", 0, 5), seg("grasp", 5, 6), seg("place", 6, 7)], labels, 3)[-1].startswith("Each")
    got = parse_draft('```json\n{"segments":[{"step":1,"start":0,"end":2},{"step":9,"start":0,"end":1},'
                      '{"step":2,"start":2.5,"end":99}]}\n```', labels, 10)
    assert got == [seg("reach", 0.0, 2.25), seg("grasp", 2.25, 10.0)], got
    d = parse_draft('{"segments":[{"step":1,"start":1,"end":3},{"step":2,"start":4,"end":9}]}', labels, 18.476)
    assert validate_segments(d, labels, 18.476) == [] or validate_segments(d, ["reach", "grasp"], 18.476) == [], d
    assert any("Gaps" in i for i in validate_segments([seg("reach", 0, 1), seg("grasp", 2, 3), seg("place", 3, 3.5)], labels, 4))
    assert not any("Gaps" in i for i in validate_segments([seg("reach", 0, 1), seg("grasp", 1, 2), seg("place", 2, 3)], labels, 3))
    ex = [seg("reach", 0, 2), seg("grasp", 2, 5), seg("place", 5, 10)]
    times = example_times(10, ex)
    assert {1.6, 2.4, 4.6, 5.4} <= set(times) and times == sorted(times) and all(0 <= t < 10 for t in times), times
    assert json.loads(answer_json(list(reversed(ex)), labels))["segments"][0] == {"step": 1, "start": 0, "end": 2}
    prior = step_prior([(ex, 10), ([seg("reach", 0, 4), seg("grasp", 4, 6), seg("place", 6, 20)], 20)], labels)
    assert [(n, round(f, 2), k) for n, f, _, k in prior] == [("reach", 0.2, 2), ("grasp", 0.2, 2), ("place", 0.6, 2)], prior
    assert "~20%" in draft_prompt(10, labels, prior, True) and "human expert" in draft_prompt(10, labels, prior, True)
    assert "human" not in draft_prompt(10, labels)
    rows = subtask_rows([seg("grasp", 1.234, 2.5), seg("reach", 0, 1.234), seg("place", 2.5, 3)], [i / 10 for i in range(30)])
    assert [(r["content"], r["timestamp"], r["style"]) for r in rows] == [("reach", 0.0, "subtask"), ("grasp", 1.2, "subtask"),
                                                                          ("place", 2.5, "subtask")], rows
    try:
        subtask_rows([seg("reach", 0, 0.03), seg("grasp", 0.03, 3)], [i / 10 for i in range(30)])
        raise AssertionError("a sub-frame subtask must be rejected")
    except ValueError:
        pass
    d = Drafter(HERE)
    d.processor = type("P", (), {"chat_template": "{% if enable_thinking is defined %}x{% endif %}"})()
    assert d.template_kwargs() == {"enable_thinking": False}
    d.processor.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    assert d.template_kwargs() == {}
    print("selftest ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", help="LeRobot dataset folder (can also be entered in the page)")
    parser.add_argument("--model", help="local model folder to start with (default: ./models/Qwen3-VL-8B-Instruct, else the first folder in ./models)")
    parser.add_argument("--load-4bit", action="store_true", help="quantize full-precision models to 4-bit on load (needs bitsandbytes)")
    parser.add_argument("--examples", type=int, default=2,
                        help="approved episodes shown to the model as worked examples per draft (0 = off; each costs ~2k tokens)")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--export", action="store_true",
                        help="write every approved episode into the dataset in the official LeRobot format, then exit")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.export:
        if not args.dataset:
            parser.error("--export needs --dataset")
        ds = Dataset(args.dataset)
        written = ds.export_all()
        n = sum(1 for i in ds.episodes if ds.status(i) == "approved")
        print(f"{n} approved episode(s) in language_persistent; rewrote: {', '.join(written) or 'nothing'}")
        return None
    APP["load_4bit"] = args.load_4bit
    APP["examples"] = max(0, args.examples)
    APP["models"] = find_models(args.model)
    start = Path(args.model).name if args.model else DEFAULT_MODEL.name if DEFAULT_MODEL.name in APP["models"] else next(iter(APP["models"]), None)
    APP["model"] = Drafter(APP["models"][start] if start else DEFAULT_MODEL)
    if args.dataset:
        APP["ds"] = Dataset(args.dataset)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    APP["port"] = server.server_address[1]
    url = f"http://127.0.0.1:{APP['port']}/"
    print(f"Subtask label GUI: {url}  (offline, loopback only)  model: {APP['model'].dir}")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


# ----------------------------------------------------------------------------- page

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Subtask Labeler</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0d1117;--panel:#141922;--panel2:#1a212c;--line:#252d3a;--text:#e7ebf1;--mute:#8793a6;--acc:#5b9dff;
--ok:#3fb68b;--warn:#e5a93d;--bad:#ef6a6a;--r:10px;color-scheme:dark}
*{box-sizing:border-box}
html,body{height:100%;margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
button,input,select,textarea{font:inherit;color:inherit}
button{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:7px 12px;cursor:pointer;transition:.12s}
button:hover:not(:disabled){border-color:#3a475a;background:#212a37}
button:disabled{opacity:.45;cursor:not-allowed}
button.primary{background:var(--acc);border-color:var(--acc);color:#06101f;font-weight:600}
button.primary:hover:not(:disabled){background:#7ab0ff;border-color:#7ab0ff}
button.ghost{background:transparent}
input,select,textarea{background:#0f141b;border:1px solid var(--line);border-radius:8px;padding:6px 9px;min-width:0}
input:focus,select:focus,textarea:focus,button:focus-visible{outline:2px solid var(--acc);outline-offset:-1px}
.mono{font-variant-numeric:tabular-nums;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
#app{display:grid;grid-template-rows:54px 1fr;height:100%}
header{display:flex;align-items:center;gap:12px;padding:0 16px;border-bottom:1px solid var(--line);background:var(--panel)}
header h1{font-size:15px;margin:0 6px 0 0;letter-spacing:.2px}
header h1 b{color:var(--acc)}
#path{flex:1;max-width:560px}
#modelsel{background:var(--panel2,#1b1f27);color:inherit;border:1px solid var(--line);border-radius:6px;padding:3px 6px;font-size:12px;max-width:240px}
.pill{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border:1px solid var(--line);border-radius:99px;color:var(--mute);font-size:12px;white-space:nowrap}
.pill i{width:7px;height:7px;border-radius:50%;background:var(--mute)}
.pill.ok i{background:var(--ok)}.pill.warn i{background:var(--warn)}
#toast{margin-left:auto;color:var(--mute);font-size:13px;max-width:34%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#toast.err{color:var(--bad)}#toast.good{color:var(--ok)}
main{display:grid;grid-template-columns:268px minmax(0,1fr) 352px;min-height:0}
aside,section.side{background:var(--panel);min-height:0;display:flex;flex-direction:column}
aside{border-right:1px solid var(--line)}section.side{border-left:1px solid var(--line);overflow:auto}
.h{padding:12px 14px 8px;font-size:11px;letter-spacing:.9px;text-transform:uppercase;color:var(--mute);display:flex;align-items:center;justify-content:space-between}
.chips{display:flex;gap:6px;padding:0 14px 10px}
.chip{padding:3px 10px;font-size:12px;border-radius:99px}
.batch{padding:0 14px 10px}.batch button{width:100%;font-size:12px}.batch label{display:flex;gap:6px;align-items:center;font-size:12px;color:var(--mute);margin-top:6px;cursor:pointer}#bprog{font-size:12px;color:var(--mute);margin-top:6px}#bprog .bad{color:#ff8f8f}
.chip.on{background:#233654;border-color:var(--acc);color:#cfe1ff}
#eps{overflow-y:auto;overflow-x:hidden;flex:1;padding:0 8px 10px}
.ep{display:grid;grid-template-columns:10px 1fr auto;gap:8px;align-items:center;padding:8px 10px;border-radius:8px;cursor:pointer;border:1px solid transparent}
.ep:hover{background:var(--panel2)}.ep.on{background:#1d2a41;border-color:#2c4a7a}
.dot{width:8px;height:8px;border-radius:50%;background:#394456}.dot.draft{background:var(--warn)}.dot.approved{background:var(--ok)}
.ep .t{font-size:12px;color:var(--mute);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ep .n{font-weight:600}
#center{display:flex;flex-direction:column;min-width:0;min-height:0;padding:14px 16px;gap:10px}
#stage{flex:1;min-height:0;background:#000;border-radius:var(--r);border:1px solid var(--line);display:grid;place-items:center;position:relative;overflow:hidden}
#vid{max-width:100%;max-height:100%;display:block}
#empty{position:absolute;inset:0;display:grid;place-items:center;text-align:center;color:var(--mute);padding:30px}
#empty h2{color:var(--text);font-weight:600;margin:0 0 6px}
.bar{display:flex;align-items:center;gap:10px}
.bar .time{margin-left:4px;color:var(--text)}.bar .time span{color:var(--mute)}
#cam{max-width:260px}
#tl{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:10px 12px 8px;user-select:none}
#ruler{position:relative;height:16px;color:var(--mute);font-size:11px}
#ruler span{position:absolute;transform:translateX(-50%)}
#ruler span:first-child{transform:none}
#track{position:relative;height:46px;background:#0f141b;border-radius:8px;border:1px solid var(--line);touch-action:none;cursor:text;overflow:hidden}
.seg{position:absolute;top:5px;bottom:5px;border-radius:6px;background:color-mix(in srgb,var(--c) 38%,#0f141b);border:1px solid var(--c);
display:flex;align-items:center;min-width:6px;cursor:pointer}
.seg.sel{box-shadow:0 0 0 2px #fff6;background:color-mix(in srgb,var(--c) 58%,#0f141b)}
.seg .name{flex:1;padding:0 8px;font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;pointer-events:none}
.seg .hd{position:absolute;top:0;bottom:0;width:8px;cursor:ew-resize}.seg .hd.l{left:-1px}.seg .hd.r{right:-1px}
.seg .hd::after{content:"";position:absolute;top:30%;bottom:30%;left:3px;width:2px;border-radius:2px;background:var(--c)}
#ph{position:absolute;top:0;bottom:0;width:2px;background:#fff;pointer-events:none;box-shadow:0 0 0 1px #0008}
#hint{margin-top:8px;color:var(--mute);font-size:12px}
kbd{background:var(--panel2);border:1px solid var(--line);border-bottom-width:2px;border-radius:5px;padding:0 5px;font-size:11px}
.box{padding:0 14px 14px;display:flex;flex-direction:column;gap:8px;border-bottom:1px solid var(--line)}
.box .row2{display:flex;gap:8px}.box .row2>*{flex:1}
textarea{resize:vertical;min-height:70px}
#segs{display:flex;flex-direction:column;gap:6px;padding:0 14px 8px}
.row select{grid-column:2/-1}.row::before{grid-row:1/3}
.row{display:grid;grid-template-columns:6px 1fr 1fr auto;gap:6px;align-items:center;padding:6px;border-radius:8px;border:1px solid var(--line);background:var(--panel2);cursor:pointer}
.row.sel{border-color:var(--acc)}
.row::before{content:"";align-self:stretch;border-radius:4px;background:var(--c)}
.row input{padding:4px 6px;width:100%}
.row .acts{display:flex;gap:2px}.row .acts button{padding:2px 7px;font-size:12px}
.segnone{padding:6px 16px 10px;color:var(--mute);font-size:13px}
#issues{margin:0 14px 10px;padding:9px 12px;border-radius:8px;font-size:13px;display:none;background:#2a1a1d;border:1px solid #5b2b32;color:#ffc9c9}
#issues.ok{background:#14261f;border-color:#235a45;color:#bff0dc}
#issues ul{margin:0;padding-left:18px}
.actions{padding:12px 14px;display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:auto;border-top:1px solid var(--line);position:sticky;bottom:0;background:var(--panel)}
.actions .wide{grid-column:1/-1}
button.danger{color:var(--bad)}
.spin{display:inline-block;width:12px;height:12px;border:2px solid #fff4;border-top-color:#fff;border-radius:50%;animation:s .8s linear infinite;vertical-align:-2px;margin-right:6px}
@keyframes s{to{transform:rotate(1turn)}}
#dirty{color:var(--warn);font-size:12px;text-transform:none;letter-spacing:0}
@media(max-width:1100px){main{grid-template-columns:220px minmax(0,1fr) 320px}}
</style></head>
<body><div id="app">
<header>
 <h1>Subtask <b>Labeler</b></h1>
 <input id="path" placeholder="Local LeRobot dataset folder, e.g. /data/rby1_pick_place" spellcheck="false">
 <button id="load" class="primary">Load</button>
 <span class="pill ok" id="offline"><i></i>Offline · local only</span>
 <select id="modelsel" title="AI model"></select>
 <span class="pill" id="modelpill"><i></i>Model</span>
 <div id="toast"></div>
</header>
<main>
 <aside>
  <div class="h"><span id="dsname">Episodes</span><span id="epcount"></span></div>
  <div class="chips" id="chips">
   <button class="chip on" data-f="all">All</button><button class="chip" data-f="review">Needs review</button><button class="chip" data-f="approved">Approved</button>
  </div>
  <div class="batch"><button id="batch">Draft all unlabeled</button>
   <label title="Unapproved drafts the AI wrote (and you have not saved by hand) are drafted again, learning from your approved episodes"><input type="checkbox" id="redo"> Also redo AI drafts using my approved episodes</label>
   <div id="bprog"></div>
   <button id="export" title="Write every approved episode into data/*.parquet (language_persistent column, official LeRobot format). Accept already does this per episode; use this after editing the JSON by hand." style="margin-top:8px">Sync approved → LeRobot dataset</button></div>
  <div id="eps"></div>
 </aside>
 <div id="center">
  <div class="bar"><select id="cam" title="Camera"></select>
   <span class="mono time" id="ep">–</span><span style="flex:1"></span>
   <span class="mono time"><b id="tcur">0.00</b> <span>/ <span id="tdur">0.00</span> s</span></span></div>
  <div id="stage">
   <video id="vid" preload="auto" muted playsinline></video>
   <div id="empty"><div><h2>No dataset loaded</h2>Enter a local LeRobot folder above and press Load.<br>Only the head camera is shown; the wrist camera is hidden.</div></div>
  </div>
  <div class="bar">
   <button id="play" class="primary" style="width:84px">▶ Play</button>
   <button id="bk" title="Back 1 frame (←)">◀︎ ‹</button><button id="fw" title="Forward 1 frame (→)">› ▶︎</button>
   <select id="rate" title="Speed"><option>0.25</option><option>0.5</option><option selected>1</option><option>1.5</option><option>2</option><option>4</option></select>
   <span style="flex:1"></span>
   <button id="split" title="Split the subtask under the playhead (K)">✂ Split</button>
   <button id="add" title="Add subtask at playhead (A)">＋ Add subtask</button>
  </div>
  <div id="tl"><div id="ruler"></div><div id="track"><div id="ph"></div></div>
   <div id="hint"><kbd>Space</kbd> play · <kbd>←</kbd><kbd>→</kbd> frame (<kbd>Shift</kbd> 1 s) · <kbd>A</kbd> add · <kbd>K</kbd> split at playhead · <kbd>S</kbd>/<kbd>E</kbd> set selected start/end to playhead · drag segment edges to trim (the neighbouring subtask always follows, so no gap opens) · <kbd>Ctrl</kbd>+<kbd>S</kbd> save draft</div></div>
 </div>
 <section class="side">
  <div class="h"><span>Label template</span></div>
  <div class="box">
   <select id="tplsel"></select>
   <input id="tplname" placeholder="Template name">
   <textarea id="tpllabels" placeholder="One label per line, in order&#10;reach&#10;grasp&#10;place" spellcheck="false"></textarea>
   <button id="tplsave">Save template</button>
  </div>
  <div class="h"><span>Subtasks</span><span id="dirty"></span></div>
  <div id="segs"></div>
  <div id="issues"></div>
  <div class="actions">
   <button id="draft" class="wide">✨ Generate AI draft</button>
   <button id="check">Check labels</button><button id="save">Save draft</button>
   <button id="accept" class="primary wide">Accept episode</button>
   <button id="clear" class="wide danger" title="Remove every subtask label of this episode (also from the LeRobot dataset if it was accepted)">Clear labels</button>
  </div>
 </section>
</main></div>
<script>
const $=id=>document.getElementById(id);
const COLORS=['#5b9dff','#3fb68b','#e5a93d','#c678dd','#ef6a6a','#4fd1d9','#f08c4a','#a3d35f'];
const S={ds:null,model:null,ep:null,cam:null,info:null,tpl:'',segs:[],sel:-1,dirty:false,filter:'all'};
const el=(t,p={},k=[])=>{const n=Object.assign(document.createElement(t),p);n.append(...k);return n};
const v=$('vid'),track=$('track');
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const labels=()=>(S.ds&&S.ds.templates[S.tpl])||[];
const colorOf=l=>{const i=labels().indexOf(l);return COLORS[(i<0?COLORS.length-1:i)%COLORS.length]};
const cinfo=()=>S.info&&S.info.cams[S.cam];
const dur=()=>cinfo()?cinfo().duration:0;
const cur=()=>cinfo()?clamp(v.currentTime-cinfo().offset,0,dur()):0;
function toast(msg,kind=''){const t=$('toast');t.textContent=msg;t.className=kind}
async function api(path,body){
  const r=await fetch(path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const j=await r.json().catch(()=>({error:'Bad response'}));
  if(!r.ok){const e=new Error(j.error||'Request failed');e.data=j;throw e}
  return j}
const fmt=x=>x.toFixed(2);
const r2=x=>Math.round(x*100)/100;
const MIN_SEG=.05;

// ---- dataset / episodes
async function boot(){
  const st=await api('/api/state');
  const m=$('modelpill');m.className='pill '+(st.model.ready?'ok':'warn');
  m.title=st.model.path;m.lastChild.textContent=st.model.ready?' ready':' folder missing';
  const sel=$('modelsel');sel.replaceChildren(...st.models.map(n=>el('option',{value:n,textContent:n})));
  if(!st.models.includes(st.model.name))sel.append(el('option',{value:'',textContent:'(no model found)'}));
  sel.value=st.model.name;
  S.model=st.model;$('path').value=localStorage.lastPath||'';
  $('offline').lastChild.textContent=' Offline · 127.0.0.1:'+st.port;
  if(st.dataset)adopt(st.dataset);
  const b=await api('/api/batch');if(b.running){showBatch(b);poll=setInterval(()=>pollBatch().catch(e=>toast(e.message,'err')),2000)}
}
function adopt(ds){
  S.ds=ds;S.cam=S.cam&&ds.cams.includes(S.cam)?S.cam:ds.default_cam;S.ep=null;S.info=null;S.segs=[];S.sel=-1;S.dirty=false;
  $('path').value=ds.root;localStorage.lastPath=ds.root;$('dsname').textContent=ds.name;
  $('cam').replaceChildren(...ds.cams.map(c=>new Option(c.replace('observation.images.',''),c)));$('cam').value=S.cam;
  $('cam').disabled=ds.cams.length<2;
  S.tpl=Object.keys(ds.templates)[0]||'';
  renderEpisodes();renderTemplates();renderSegs();renderTimeline();
  const first=ds.episodes.find(e=>e.status!=='approved')||ds.episodes[0];if(first)openEpisode(first.i,true)
}
$('load').onclick=async()=>{
  const p=$('path').value.trim();if(!p)return;
  if(S.dirty&&!confirm('Discard unsaved changes?'))return;
  try{toast('Loading…');adopt(await api('/api/load',{path:p}));toast('Loaded '+S.ds.episodes.length+' episodes','good')}
  catch(e){toast(e.message,'err')}};
$('path').onkeydown=e=>{if(e.key==='Enter')$('load').click()};
function renderEpisodes(){
  const list=$('eps');list.replaceChildren();if(!S.ds)return;
  const eps=S.ds.episodes.filter(e=>S.filter==='all'||(S.filter==='approved'?e.status==='approved':e.status!=='approved'));
  $('epcount').textContent=eps.length+' / '+S.ds.episodes.length;
  eps.forEach(e=>{
    const row=el('div',{className:'ep'+(e.i===S.ep?' on':''),title:e.status},[
      el('span',{className:'dot '+e.status}),
      el('div',{},[el('div',{className:'n',textContent:'Episode '+e.i}),el('div',{className:'t',textContent:e.task||'—'})]),
      el('span',{className:'mono t',textContent:e.dur.toFixed(1)+'s'})]);
    row.onclick=()=>openEpisode(e.i);list.append(row);
    if(e.i===S.ep)requestAnimationFrame(()=>row.scrollIntoView({block:'nearest'}))})}
document.querySelectorAll('.chip').forEach(c=>c.onclick=()=>{
  S.filter=c.dataset.f;document.querySelectorAll('.chip').forEach(x=>x.classList.toggle('on',x===c));renderEpisodes()});
async function openEpisode(i,force){
  if(!force&&S.dirty&&!confirm('Discard unsaved changes?'))return;
  try{
    S.info=await api('/api/episode?ep='+i);S.ep=i;S.sel=-1;
    const a=S.info.annotation;
    if(a&&S.ds.templates[a.template])S.tpl=a.template;
    S.segs=a?a.segments.map(s=>({...s})):[];setDirty(false);
    renderTemplates();renderEpisodes();renderSegs();renderTimeline();showIssues(null);
    await loadVideo(0);$('ep').textContent='Episode '+i;$('empty').style.display='none'}
  catch(e){toast(e.message,'err')}}
$('cam').onchange=async()=>{S.cam=$('cam').value;await loadVideo(cur());renderTimeline()};
function loadVideo(t){
  const c=cinfo();if(!c)return Promise.resolve();
  const go=()=>{v.currentTime=c.offset+clamp(t,0,c.duration);tick()};
  if(v.dataset.src===c.url){go();return Promise.resolve()}
  return new Promise(res=>{
    v.onloadedmetadata=()=>{go();res()};v.onerror=()=>{toast('Browser cannot decode this video (codec?).','err');res()};
    v.dataset.src=c.url;v.src=c.url;v.playbackRate=+$('rate').value})}

// ---- player + timeline
function seek(t){if(!cinfo())return;v.currentTime=cinfo().offset+clamp(t,0,dur());tick()}
function tick(){
  const d=dur(),t=cur();$('tcur').textContent=fmt(t);$('tdur').textContent=fmt(d);
  $('ph').style.left=d?(t/d*100)+'%':'0';
  if(!v.paused&&d&&v.currentTime>=cinfo().offset+d){v.pause();seek(d)}
  $('play').textContent=v.paused?'▶ Play':'❚❚ Pause'}
(function loop(){tick();requestAnimationFrame(loop)})();
const toggle=()=>{if(!cinfo())return;v.paused?(cur()>=dur()-0.02&&seek(0),v.play()):v.pause()};
$('play').onclick=toggle;v.onclick=toggle;
$('rate').onchange=()=>v.playbackRate=+$('rate').value;
const step=(dir,big)=>{v.pause();seek(cur()+dir*(big?1:1/S.ds.fps))};
$('bk').onclick=()=>step(-1);$('fw').onclick=()=>step(1);
function renderRuler(){
  const d=dur(),r=$('ruler');r.replaceChildren();if(!d)return;
  const stepS=[1,2,5,10,15,30,60,120].find(s=>d/s<=12)||120;
  for(let t=0;t<=d;t+=stepS)r.append(el('span',{className:'mono',textContent:t+'s'}));
  [...r.children].forEach((n,i)=>n.style.left=(i*stepS/d*100)+'%')}
function renderTimeline(){
  renderRuler();track.querySelectorAll('.seg').forEach(n=>n.remove());const d=dur();if(!d)return;
  S.segs.forEach((s,i)=>{
    const b=el('div',{className:'seg'+(i===S.sel?' sel':''),title:s.label+'  '+fmt(s.start)+' – '+fmt(s.end)},
      [el('span',{className:'hd l'}),el('span',{className:'name',textContent:s.label}),el('span',{className:'hd r'})]);
    b.style.left=(s.start/d*100)+'%';b.style.width=Math.max(.3,(s.end-s.start)/d*100)+'%';
    b.style.setProperty('--c',colorOf(s.label));b.dataset.i=i;track.append(b)})}
function drag(e,move){
  track.setPointerCapture(e.pointerId);
  const up=()=>{track.removeEventListener('pointermove',move);track.removeEventListener('pointerup',up)};
  track.addEventListener('pointermove',move);track.addEventListener('pointerup',up)}
track.addEventListener('pointerdown',e=>{
  const d=dur();if(!d)return;const rect=track.getBoundingClientRect();
  const at=ev=>clamp((ev.clientX-rect.left)/rect.width*d,0,d);
  const seg=e.target.closest('.seg');
  if(seg&&e.target.classList.contains('hd')){
    const i=+seg.dataset.i,side=e.target.classList.contains('l')?'start':'end';select(i,false);
    const nb=neighbour(i,side);  // decided once at grab time so a fast drag cannot pick up a new neighbour
    drag(e,ev=>{moveEdge(i,side,at(ev),nb);setDirty(true);renderTimeline();renderSegs();seek(S.segs[i][side])})
  }else{
    if(seg)select(+seg.dataset.i,false);
    v.pause();seek(at(e));drag(e,ev=>seek(at(ev)))}});

// ---- segments
function setDirty(x){S.dirty=x;$('dirty').textContent=x?'● unsaved':''}
function select(i,jump=true){S.sel=i;renderSegs();renderTimeline();if(jump&&S.segs[i])seek(S.segs[i].start)}
function addSegment(){
  if(!cinfo()||!labels().length){toast('Create/select a label template first.','err');return}
  const used=new Set(S.segs.map(s=>s.label)),t=cur();
  const label=labels().find(l=>!used.has(l))||labels()[0];
  S.segs.push({label,start:Math.round(t*100)/100,end:Math.round(Math.min(dur(),t+1)*100)/100});
  S.sel=S.segs.length-1;setDirty(true);renderSegs();renderTimeline()}
$('add').onclick=addSegment;
// The subtask just before (side 'start') or just after (side 'end') segment i in time, or null at the episode
// edge. Its touching edge always follows a moved boundary, which also closes any gap or overlap already there.
function neighbour(i,side){
  const order=S.segs.map((x,j)=>j).sort((a,b)=>S.segs[a].start-S.segs[b].start||a-b),k=order.indexOf(i);
  const j=order[side==='start'?k-1:k+1];return j===undefined?null:S.segs[j]}
// Move one edge of segment i to t; a linked neighbour's touching edge follows, so no gap or overlap opens.
// Both segments keep at least MIN_SEG seconds.
function moveEdge(i,side,t,nb){
  const s=S.segs[i];let lo,hi;
  if(side==='start'){lo=nb?nb.start+MIN_SEG:0;hi=s.end-MIN_SEG}else{lo=s.start+MIN_SEG;hi=nb?nb.end-MIN_SEG:dur()}
  t=r2(clamp(t,lo,hi));s[side]=t;if(nb)nb[side==='start'?'end':'start']=t}
const setEdge=(i,side)=>{moveEdge(i,side,cur(),neighbour(i,side));setDirty(true);renderSegs();renderTimeline()};
// Split the subtask under the playhead in two. On an empty episode it first creates one subtask covering the
// whole episode, so pressing K at each boundary while the video plays labels the episode with no gaps.
function splitSegment(){
  if(!cinfo()||!labels().length){toast('Create/select a label template first.','err');return}
  const L=labels(),t=r2(cur());
  if(!S.segs.length)S.segs.push({label:L[0],start:0,end:Math.floor(dur()*100)/100});
  const i=S.segs.findIndex(s=>s.start+MIN_SEG<=t+1e-9&&t<=s.end-MIN_SEG+1e-9);
  if(i<0){S.sel=S.segs.length-1;setDirty(true);renderSegs();renderTimeline();
    if(S.segs.length>1||t>MIN_SEG)toast('Move the playhead inside a subtask to split it.','err');return}
  const s=S.segs[i],used=new Set(S.segs.map(x=>x.label)),after=L.slice(L.indexOf(s.label)+1);
  const label=after.find(l=>!used.has(l))||after[0]||s.label;  // next unused step in template order
  S.segs.splice(i+1,0,{label,start:t,end:s.end});s.end=t;
  S.sel=i+1;setDirty(true);renderSegs();renderTimeline()}
$('split').onclick=splitSegment;
// Delete a subtask; the one before it (or after it, for the first) grows over its time so no gap is left.
function deleteSegment(i){
  const s=S.segs[i],prev=neighbour(i,'start'),next=neighbour(i,'end');
  if(prev)prev.end=Math.max(prev.end,s.end);else if(next)next.start=Math.min(next.start,s.start);
  S.segs.splice(i,1);S.sel=-1;setDirty(true);renderSegs();renderTimeline()}
function renderSegs(){
  const box=$('segs');box.replaceChildren();
  if(!S.segs.length)box.append(el('div',{className:'segnone',textContent:'No subtasks yet. Press “＋ Add subtask” or generate an AI draft.'}));
  S.segs.forEach((s,i)=>{
    const row=el('div',{className:'row'+(i===S.sel?' sel':'')});row.style.setProperty('--c',colorOf(s.label));
    const sel=el('select');labels().forEach(l=>sel.append(new Option(l,l)));
    if(!labels().includes(s.label))sel.append(new Option(s.label+' (unknown)',s.label));sel.value=s.label;
    sel.onchange=()=>{s.label=sel.value;setDirty(true);renderSegs();renderTimeline()};
    const num=k=>{const n=el('input',{type:'number',step:'0.01',min:'0',value:fmt(s[k]),title:k});
      n.onchange=()=>{moveEdge(i,k,parseFloat(n.value)||0,neighbour(i,k));setDirty(true);renderSegs();renderTimeline()};return n};
    const btn=(txt,tip,fn)=>{const b=el('button',{className:'ghost',textContent:txt,title:tip});b.onclick=e=>{e.stopPropagation();fn()};return b};
    const setTo=k=>()=>setEdge(i,k);
    row.append(sel,num('start'),num('end'),el('div',{className:'acts'},[
      btn('⇤','Start = playhead (S)',setTo('start')),btn('⇥','End = playhead (E)',setTo('end')),
      btn('✕','Delete',()=>deleteSegment(i))]));
    row.onclick=e=>{if(!['INPUT','SELECT','OPTION'].includes(e.target.tagName))select(i)};box.append(row)})}
function showIssues(list){
  const b=$('issues');if(list===null){b.style.display='none';return}
  b.style.display='block';b.className=list.length?'':'ok';b.replaceChildren();
  if(!list.length)b.textContent='✓ All checks pass.';else b.append(el('ul',{},list.map(x=>el('li',{textContent:x}))))}

// ---- templates
function renderTemplates(){
  const names=Object.keys(S.ds?S.ds.templates:{});const sel=$('tplsel');
  sel.replaceChildren(...names.map(n=>new Option(n,n)),new Option('＋ New template',''));
  sel.value=names.includes(S.tpl)?S.tpl:'';
  $('tplname').value=sel.value;$('tpllabels').value=labels().join('\n')}
$('tplsel').onchange=()=>{S.tpl=$('tplsel').value;renderTemplates();renderSegs();renderTimeline()};
$('tplsave').onclick=async()=>{
  try{const r=await api('/api/template',{name:$('tplname').value,labels:$('tpllabels').value.split('\n').map(x=>x.trim()).filter(Boolean)});
    S.ds.templates=r.templates;S.tpl=$('tplname').value.trim();renderTemplates();renderSegs();renderTimeline();toast('Template saved','good')}
  catch(e){toast(e.message,'err')}};

// ---- actions
const payload=()=>({ep:S.ep,template:S.tpl,cam:S.cam,segments:S.segs});
function ready(){if(S.ep===null){toast('Load a dataset and pick an episode.','err');return false}return true}
$('check').onclick=async()=>{if(!ready())return;
  try{showIssues((await api('/api/check',payload())).issues)}catch(e){toast(e.message,'err')}};
async function save(approve){
  if(!ready())return;
  try{const r=await api('/api/save',{...payload(),approve});
    const e=S.ds.episodes.find(x=>x.i===S.ep);e.status=r.status;e.n=S.segs.length;
    setDirty(false);showIssues(approve?[]:null);renderEpisodes();
    toast((approve?'Episode accepted':'Draft saved')+(r.written&&r.written.length?' · LeRobot dataset updated ('+r.written.join(', ')+')':''),'good');
    if(approve){const next=S.ds.episodes.find(x=>x.i>S.ep&&x.status!=='approved');if(next&&confirm('Open next episode needing review ('+next.i+')?'))openEpisode(next.i,true)}}
  catch(e){if(e.data&&e.data.issues)showIssues(e.data.issues);toast(e.data&&e.data.issues?'Fix the listed problems to accept.':e.message,'err')}}
$('clear').onclick=async()=>{if(!ready())return;
  const e=S.ds.episodes.find(x=>x.i===S.ep);
  if(!S.segs.length&&e.status==='none'){toast('This episode has no labels.','err');return}
  if(!confirm('Clear all subtask labels of episode '+S.ep+'?'+(e.status==='approved'?'\nIts subtasks are also removed from the LeRobot dataset.':'')+'\nThis cannot be undone.'))return;
  try{const r=await api('/api/clear',{ep:S.ep});e.status=r.status;e.n=0;S.segs=[];S.sel=-1;setDirty(false);
    renderEpisodes();renderSegs();renderTimeline();showIssues(null);
    toast('Labels cleared'+(r.written.length?' · LeRobot dataset updated ('+r.written.join(', ')+')':''),'good')}
  catch(x){toast(x.message,'err')}};
$('modelsel').onchange=async e=>{try{const r=await api('/api/model',{name:e.target.value});
  const m=$('modelpill');m.className='pill '+(r.ready?'ok':'warn');m.lastChild.textContent=r.ready?' ready':' folder missing';
  toast('Model: '+r.name+' (loads on the first AI draft)','good')}catch(x){toast(x.message,'err')}};
$('export').onclick=async()=>{if(!S.ds)return toast('Load a dataset first.','err');
  try{const r=await api('/api/export',{});toast(r.written.length?'LeRobot dataset updated: '+r.written.join(', '):'LeRobot dataset already up to date','good')}
  catch(e){toast(e.message,'err')}};
$('save').onclick=()=>save(false);$('accept').onclick=()=>save(true);
$('draft').onclick=async()=>{
  if(!ready())return;
  if(S.segs.length&&!confirm('Replace the current subtasks with an AI draft?'))return;
  const b=$('draft'),old=b.textContent;b.disabled=true;b.replaceChildren(el('span',{className:'spin'}),'AI is reading frames…');
  toast('Running locally on GPU — the first run loads the model and can take a while.');
  try{const r=await api('/api/draft',payload());S.segs=r.segments;S.sel=-1;setDirty(true);renderSegs();renderTimeline();showIssues(r.issues);
    const learned=r.examples&&r.examples.length?' (learned from approved episode '+r.examples.join(', ')+')':'';
    toast(r.segments.length?'Draft ready'+learned+' — check the boundaries, then Accept.':'The model found no verifiable steps.','good')}
  catch(e){toast(e.message,'err')}
  finally{b.disabled=false;b.textContent=old}};

// ---- batch draft
let poll=null;
function showBatch(b){
  const btn=$('batch');btn.textContent=b.running?'Stop after this episode':'Draft all unlabeled';
  const p=$('bprog');p.replaceChildren();
  if(b.total||b.running)p.append(b.running?`Drafting ${b.done} / ${b.total}…`:`Done ${b.done} / ${b.total}${b.failed.length?'':' ✓'}`);
  if(b.running&&b.examples&&b.examples.length)p.append(el('div',{textContent:'Learning from approved episode '+b.examples.join(', ')}));
  b.failed.forEach(f=>p.append(el('div',{className:'bad',textContent:f})))}
async function pollBatch(){
  const b=await api('/api/batch');showBatch(b);
  const st=await api('/api/state');if(st.dataset&&S.ds&&st.dataset.root===S.ds.root){S.ds.episodes=st.dataset.episodes;renderEpisodes()}
  if(b.running)return;
  clearInterval(poll);poll=null;
  if(S.ep!==null&&!S.dirty)openEpisode(S.ep,true);
  toast(b.failed.length?'Batch finished with '+b.failed.length+' failed.':'Batch draft finished — review each episode, then Accept.',b.failed.length?'err':'good')}
$('batch').onclick=async()=>{
  try{
    if($('batch').textContent.startsWith('Stop')){showBatch(await api('/api/draftstop',{}));return}
    if(!S.ds)throw new Error('Load a dataset first.');
    if(!S.tpl)throw new Error('Select or create a label template first.');
    const redo=$('redo').checked,eps=S.ds.episodes;
    const n=eps.filter(e=>e.status==='none').length,m=redo?eps.filter(e=>e.status==='draft'&&e.ai).length:0;
    const k=eps.filter(e=>e.status==='approved').length;
    if(!n&&!m)throw new Error(redo?'Nothing to draft: every episode is approved or was edited by you.':'Every episode already has labels.');
    const what=[n?n+' unlabeled episode(s)':'',m?m+' AI draft(s) you have not edited':''].filter(Boolean).join(' and ');
    if(!confirm('Draft '+what+' with the AI?\n'+(k?'Your '+k+' approved episode(s) are used as examples.':'No approved episodes yet, so there is nothing to learn from.')
      +'\nApproved episodes and drafts you saved yourself are left alone.'))return;
    showBatch(await api('/api/draftall',{template:S.tpl,cam:S.cam,redo}));
    poll=setInterval(()=>pollBatch().catch(e=>toast(e.message,'err')),2000)}
  catch(e){toast(e.message,'err')}};

// ---- keyboard
document.addEventListener('keydown',e=>{
  if(e.ctrlKey&&e.key==='s'){e.preventDefault();save(false);return}
  if(['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)||e.ctrlKey||e.metaKey)return;
  const s=S.segs[S.sel];
  if(e.key===' '){e.preventDefault();toggle()}
  else if(e.key==='ArrowLeft'){e.preventDefault();step(-1,e.shiftKey)}
  else if(e.key==='ArrowRight'){e.preventDefault();step(1,e.shiftKey)}
  else if(e.key==='a'||e.key==='A')addSegment();
  else if(e.key==='k'||e.key==='K')splitSegment();
  else if((e.key==='s'||e.key==='S')&&s)setEdge(S.sel,'start');
  else if((e.key==='e'||e.key==='E')&&s)setEdge(S.sel,'end');});
window.addEventListener('beforeunload',e=>{if(S.dirty){e.preventDefault();e.returnValue=''}});
boot().catch(e=>toast(e.message,'err'));
</script></body></html>
"""

if __name__ == "__main__":
    main()
