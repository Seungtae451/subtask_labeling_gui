# AGENTS.md — install and run Subtask Labeler

You are an AI coding agent (Claude Code or similar). A person pointed you at this file, usually with a message like
"https://github.com/Seungtae451/subtask_labeling_gui/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘".
Do the steps below yourself, in order, without asking the person unless a step says **ASK**.
Talk to the person in the language they wrote to you in (Korean by default for this repository).

What this repository is: a single-file Python tool, `subtask_label_gui.py`. It starts a small web server on
`127.0.0.1:7861` (Python standard library only) and the person labels LeRobot dataset episodes in their browser.
Plain labeling needs only `pyarrow` and `av`. The optional AI draft needs an NVIDIA GPU, `torch` + `transformers`,
and a vision-language model folder under `./models/`. The tool never downloads anything at run time and never
accepts connections from other machines. The person's user manual is `docs/MANUAL.md` (Korean); read it when a
step below points to it.

Rules for the whole task:
- Do not use `sudo`. Do not change shell profiles, global git config, or system Python. Install packages only into
  the virtual environment `.venv` inside the clone (or `--user` where step 3 says so).
- Never delete or modify anything inside a LeRobot dataset folder. Starting the tool and loading a dataset only reads it.
  Do not press **Accept**, **Sync**, **Clear labels** or run `--export` yourself: those write into the dataset.
- Do not download a model (several GB) without **ASK**.
- Do not disable TLS verification and do not open the server to the network (no `0.0.0.0`, no firewall changes).
- Report exactly what you did and what you verified. If a step failed, say so with the error output.

---

## Step 0 — Read the request

From the person's message, note:
- a dataset path, if they gave one (a folder that contains `meta/info.json`) → you will pass it with `--dataset`;
  if none was given, start without it (they can type the path in the page);
- whether they want the AI draft (words like "AI 초안", "모델", "GPU", "Qwen") → do Step 5;
  if they did not mention it, do Step 5 only if a GPU is present (Step 1), and stop at 5.3 if no model is there yet.

## Step 1 — Find out where you are running

Linux / macOS:

```bash
uname -s; echo "SSH_CONNECTION=${SSH_CONNECTION:-none} DISPLAY=${DISPLAY:-none} WAYLAND=${WAYLAND_DISPLAY:-none}"
python3 -c 'import sys; print(sys.version)'
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "no nvidia-smi"
pip config list 2>/dev/null; env | grep -iE '^(PIP_INDEX_URL|PIP_EXTRA_INDEX_URL|SSL_CERT_FILE|REQUESTS_CA_BUNDLE)=' || true
python3 -m pip download --no-deps -q -d "$(mktemp -d)" pyarrow >/dev/null 2>&1 && echo "PACKAGES_REACHABLE" || echo "PACKAGES_NOT_REACHABLE"
```

Decide with these rules (first match per row):

| Question | Answer |
|---|---|
| Windows? (`uname` fails or shows MINGW/MSYS/CYGWIN, or you are in PowerShell) | Use the **Windows** notes at the end for Steps 2–6. AI draft on Windows is not covered: skip Step 5 and say so. |
| Remote server? (`SSH_CONNECTION` is set, or Linux with no `DISPLAY` and no `WAYLAND_DISPLAY`) | **Remote**: always run with `--no-browser`; in Step 7 give the person the SSH tunnel command. |
| Otherwise | **Local PC**: the tool opens the browser itself. |
| Python older than 3.10? | Look for a newer one (`ls /usr/bin/python3.1*`, `command -v python3.12 python3.11 python3.10`) and use it as `python3` below. If none exists, stop and tell the person Python 3.10+ is needed. |
| `PACKAGES_NOT_REACHABLE`? | **Offline**. If `pip config list` / `PIP_INDEX_URL` shows a company mirror, the check above already used it, so the mirror is unreachable or lacks the package: show the person the error from `python3 -m pip download --no-deps -d /tmp/x pyarrow`. If there is no mirror and no internet, **ASK** the person for a package source (company PyPI mirror URL, or a folder of wheel files). Use it in Step 3 as `pip install --index-url <mirror> …` or `pip install --no-index --find-links <folder> …`. |

## Step 2 — Get the code

If the current directory is already a clone of this repository (`git remote get-url origin` ends in
`subtask_labeling_gui` or `subtask_labeling_gui.git`), use it and update it:

```bash
git pull --ff-only
```

Otherwise clone it next to where you are (pick another folder name if this one exists and is not this repository):

```bash
git clone https://github.com/Seungtae451/subtask_labeling_gui.git && cd subtask_labeling_gui
```

If `git pull` refuses because of local changes, do not stash or reset them: **ASK**.
Success = `ls` shows `subtask_label_gui.py`, `docs/`, `README.md`.

## Step 3 — Install the labeling packages

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install pyarrow av
python -c "import pyarrow, av; print('pyarrow', pyarrow.__version__, 'av', av.__version__)"
```

Success = the last line prints both versions.

- `ensurepip is not available` / `No module named venv` (Debian/Ubuntu without `python3-venv`): do not use sudo.
  Remove the half-made `.venv` folder you just created, then install for the user instead:
  `python3 -m pip install --user pyarrow av`, and in all later steps use `python3` instead of `.venv` + `python`.
- `error: externally-managed-environment` only happens outside the venv: make sure you ran `. .venv/bin/activate`.
- No pre-built wheel for this Python / CPU (pip starts compiling and fails): use Python 3.10–3.12.

## Step 4 — Self-test

```bash
python subtask_label_gui.py --selftest
```

Success = prints `selftest ok`. This needs no dataset, GPU, or model. If it fails, stop and report the traceback.

## Step 5 — (Optional) AI draft

### 5.1 Check the GPU

From Step 1, `nvidia-smi` must show a GPU. 24 GB (e.g. RTX 4090) fits the default model; with less, plan on
`--load-4bit` (5.2) and tell the person. No GPU → skip Step 5 and say labeling works without it.

### 5.2 Install

Read `CUDA Version: X.Y` in the top right of plain `nvidia-smi` (the highest CUDA the driver supports) and pick the
newest PyTorch CUDA build not above it: `cu124` for 12.4+, `cu121` for 12.1–12.3, `cu118` for 11.8–12.0.

```bash
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124    # replace cu124 as chosen above
python -m pip install transformers accelerate pillow
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.version.cuda)"
```

Success = `cuda True`. With a company mirror (Step 1), install `torch` from the mirror instead
(`python -m pip install torch`), then run the same check. If it prints `cuda False`, report the driver version and the
`torch.version.cuda`; do not try other drivers.

Extra packages only when needed: a GPTQ model (folder name contains `GPTQ`) → `pip install gptqmodel optimum`;
running with `--load-4bit` → `pip install bitsandbytes`.

### 5.3 Model folder

```bash
find models -maxdepth 2 -name config.json 2>/dev/null || echo "no models/ folder"
```

The tool lists every folder `models/<name>/` that has a `config.json`; the default is `models/Qwen3-VL-8B-Instruct`.
If none is found, **ASK** before downloading (about 17 GB). With the person's yes and Hugging Face reachable:

```bash
python -m pip install -U huggingface_hub
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct --local-dir models/Qwen3-VL-8B-Instruct
```

If Hugging Face is not reachable from this machine, tell the person to download the folder elsewhere and copy it to
`models/Qwen3-VL-8B-Instruct/`. `models/` is git-ignored, so `git pull` never touches it.
You cannot test the model load without a labeled template and a dataset; the first AI draft in the page does it
(MANUAL.md section 7). Say that the draft itself is not verified yet.

## Step 6 — Start the tool

If the person gave a dataset path, first check it: `ls <dataset>/meta/info.json` must exist. If it does not, tell them
the path must be the dataset's top folder (the one that contains `meta/`), and start without `--dataset`.

Check the port, then start it in the background so it keeps running after you finish:

```bash
. .venv/bin/activate
PORT=7861; START=yes
if curl -s -m 2 "http://127.0.0.1:$PORT/api/state" | grep -q '"port"'; then
  START=no; echo "ALREADY_RUNNING"              # this tool is already up on 7861: reuse it, do not start a second one
elif (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then
  PORT=0; echo "PORT_TAKEN_BY_OTHER_PROGRAM"    # let the tool pick a free port
fi
EXTRA=""    # add as needed:  --dataset <path>  (if given)   --no-browser  (Remote)   --load-4bit  (GPU under 24 GB)
if [ "$START" = yes ]; then
  nohup python -u subtask_label_gui.py --port "$PORT" $EXTRA > gui.log 2>&1 &
  sleep 3; cat gui.log
fi
```

`-u` matters: without it the start-up line stays buffered and `gui.log` looks empty.

Success = `gui.log` contains a line like
`Subtask label GUI: http://127.0.0.1:7861/  (offline, loopback only)  model: …`. Take the real port from that line, then:

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:<port>/        # must print 200
curl -s http://127.0.0.1:<port>/api/state | head -c 300; echo             # "dataset" is null, or shows "episodes": [...]
```

If you passed `--dataset`, count the episodes from `/api/state` (`"episodes"` list) for the report.
If the tool was `ALREADY_RUNNING` and the person asked for a dataset, load it into the running tool instead
(this only reads the dataset):

```bash
curl -s -X POST -H "Content-Type: application/json" -d '{"path":"<dataset>"}' http://127.0.0.1:7861/api/load | head -c 300
```

## Common errors

| Symptom | Do this |
|---|---|
| `OSError: [Errno 98] Address already in use` (macOS `Errno 48`) in `gui.log` | Another program holds the port. Do not kill it unless it is this tool (`lsof -i :7861` shows `subtask_label_gui.py`). Start again with `--port 0` and read the port from `gui.log`. |
| `{"error": "Forbidden"}` in the browser | It was opened as `http://<server-ip>:7861`. That is blocked on purpose; use the SSH tunnel from Step 7. |
| `No meta/info.json in …` | The path is not the dataset's top folder. Use the folder that contains `meta/`. |
| `No head/body camera video feature found …` / `No episodes found in meta/.` | The dataset is not a LeRobot v2.1/v3 dataset with a head camera, or `meta/` is incomplete. Report it; do not edit the dataset. |
| `pyarrow is required …` / `No module named 'av'` | The venv is not active. Run `. .venv/bin/activate` and start again. |
| `Browser cannot decode this video (codec?).` in the page | Use current Google Chrome or Edge (AV1). See MANUAL.md section 14. |
| `Unrecognized model` / `qwen3_vl` error on the first AI draft | `python -m pip install -U transformers` in the venv, then restart the tool. |
| `CUDA out of memory` on an AI draft | Restart with `--examples 1` (or `0`), then `--load-4bit`. Check `nvidia-smi` for other GPU processes; do not kill them without **ASK**. |
| pip: SSL / certificate error | Do not disable verification. The company CA must be set: `export SSL_CERT_FILE=<company CA .pem>` (ask the person where it is), or use the company mirror from Step 1. |

More symptoms and fixes: `docs/MANUAL.md` section 14.

## Step 7 — Tell the person

Report in their language, briefly:
1. Where it is installed (the clone path), which mode (Local PC / Remote / Windows), and what you verified
   (`selftest ok`, HTTP 200, dataset loaded with N episodes, AI draft packages + `cuda True`, model folder found or not).
2. How to open it:
   - Local PC: `http://127.0.0.1:<port>/` (the browser may already have opened it).
   - Remote: on their own PC run `ssh -N -L <port>:127.0.0.1:<port> <user>@<this server>` and open
     `http://127.0.0.1:<port>/`. Fill in the user and host you know (`whoami`, `hostname -f`).
3. What to do first in the page: enter the dataset path and press **Load** (if not preloaded), then create a label
   template on the right (**＋ New template**, one label per line in order). Point to `docs/MANUAL.md` section 6 and 12.
4. What is not ready, if anything: AI draft skipped (no GPU / no model / Windows) and what they need to do for it.
5. How to stop and restart:
   stop → `pkill -f subtask_label_gui.py` (Windows: close the window or `Stop-Process`);
   restart → `cd <clone> && . .venv/bin/activate && python subtask_label_gui.py <same options>`;
   update later → `git pull` in the clone, then restart.

---

## Windows notes (PowerShell)

Use these instead of the Linux commands; the logic of each step is the same.

```powershell
# Step 2
git clone https://github.com/Seungtae451/subtask_labeling_gui.git; cd subtask_labeling_gui
# Step 3  (use `py -3.12` or `py -3.11` if `py -3` is older than 3.10)
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass, then run it again
python -m pip install pyarrow av
# Step 4
python subtask_label_gui.py --selftest
# Step 6
if (Get-NetTCPConnection -LocalPort 7861 -State Listen -ErrorAction SilentlyContinue) { "PORT_TAKEN" }  # then add --port 0
Start-Process -FilePath .\.venv\Scripts\python.exe -ArgumentList "-u","subtask_label_gui.py" `
  -RedirectStandardOutput gui.log -RedirectStandardError gui.err.log -WindowStyle Hidden
Start-Sleep 3; Get-Content gui.log
(Invoke-WebRequest http://127.0.0.1:7861/ -UseBasicParsing).StatusCode   # 200
```

Add `"--dataset","<path>"` to `-ArgumentList` if the person gave a dataset.
Stop: `Get-Process python | Where-Object { $_.Path -like "*subtask_labeling_gui*" } | Stop-Process`.
