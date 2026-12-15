# Subtask Labeler

> [!TIP]
> **🤖 AI로 바로 설치하기 — [AGENTS.md](AGENTS.md) 지원**
> Claude Code 같은 AI 코딩 도구에 아래 한 줄만 붙여 넣으세요. AI가 [AGENTS.md](AGENTS.md)를 읽고 환경(내 PC / GPU 서버 / Windows / 인터넷 여부)을 판단해 설치부터 실행 확인까지 스스로 합니다.
>
> ```
> https://github.com/Seungtae451/subtask_labeling_gui/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘
> ```

**로봇 데모 영상을 보면서 에피소드를 서브태스크 구간(reach → grasp → lift …)으로 나누고, LeRobot 공식 형식으로 저장하는 브라우저 라벨링 도구입니다.**
로컬 비전-언어 모델이 초안을 잡고, 사람은 경계만 다듬어 승인하면 됩니다.

> "pick_place 데이터셋 300개 에피소드에 서브태스크 라벨 달아야 해."
>
> → 템플릿에 `reach, grasp, lift, place, release` 를 적고 **Draft all unlabeled** 를 눌러 밤새 초안을 만들어 둡니다.
> 다음 날 **Needs review** 를 하나씩 열어 경계를 확인하고 **Accept** 하면, `data/*.parquet` 에 바로 학습용 라벨이 들어갑니다.

![LeRobot v2.1 / v3](https://img.shields.io/badge/LeRobot-v2.1_%7C_v3-ffcc4d) ![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776ab) ![offline](https://img.shields.io/badge/network-offline-2ea44f) ![single file](https://img.shields.io/badge/install-single_file-333)

---

## 이런 분께 필요합니다

- LeRobot 데이터셋으로 **계층형 정책이나 서브태스크 조건부 정책**을 학습하려는 분
- 수백 개 에피소드의 단계 경계를 **스프레드시트에 초 단위로 적고 있는** 분
- 여러 사람이 라벨을 달아도 **같은 기준(라벨 이름·순서·빈틈 없음)** 을 지키게 하고 싶은 분
- 데이터를 **외부로 내보낼 수 없는** GPU 서버에서 작업하는 분

## 무엇을 해 주나요

| | |
|---|---|
| ✨ **AI가 초안을 잡아 줌** | `./models/` 의 로컬 VL 모델(기본 `Qwen3-VL-8B-Instruct`)이 영상 프레임을 보고 템플릿 순서대로 구간을 제안합니다. 클릭 한 번으로 전체 에피소드를 일괄 처리할 수도 있습니다. |
| 📈 **승인할수록 똑똑해짐** | 사람이 승인한 에피소드를 다음 초안의 "풀이 예시"로 보여 줍니다. 별도 학습 없이, Accept 한 순간부터 팀의 경계 기준을 따라 합니다. |
| ✂️ **재생하면서 K 로 자르기** | 영상을 틀어 두고 단계가 바뀔 때 `K` 만 누르면 다음 라벨이 자동으로 붙습니다. 경계는 드래그, 프레임 단위 이동(`←` `→`), `S`/`E` 로 정밀하게 맞춥니다. |
| 🔗 **빈틈·겹침이 생길 수 없음** | 붙어 있는 두 구간의 경계는 항상 함께 움직입니다. 어떻게 편집해도 모든 순간이 정확히 한 서브태스크에 속합니다. |
| ✅ **검사를 통과해야 승인** | 빠진 라벨, 중복, 순서 오류, 빈틈, 한 프레임보다 짧은 구간을 잡아내고, 통과한 에피소드만 데이터셋에 기록합니다. |
| 📦 **LeRobot 공식 형식으로 저장** | 승인된 라벨은 `lerobot-annotate` 와 같은 `language_persistent` 컬럼으로 `data/*.parquet` 에 들어갑니다. |
| ↩️ **언제든 되돌릴 수 있음** | 에피소드 하나는 **Clear labels** 버튼으로 라벨을 지우고(승인된 경우 데이터셋에서도), 데이터셋 전체는 처음 고치기 전에 복사해 둔 `.subtask_label_backup/` 으로 원본을 복원합니다. 영상은 처음부터 건드리지 않습니다. |
| 🔒 **완전 오프라인** | `127.0.0.1` 에서만 열리고 외부로 요청을 보내지 않습니다. 원격 GPU 서버는 `ssh -L` 한 줄로 내 PC 브라우저에서 씁니다. |

## 작업 흐름

```
 템플릿 정하기        기준 에피소드 3~5개       나머지 일괄 초안          검토 · 승인
 reach→grasp→…  ──▶  직접 라벨링 후 Accept  ──▶  Draft all unlabeled  ──▶  Needs review 필터로
                     (AI 의 예시가 됨)           (밤새 실행 가능)          하나씩 다듬고 Accept
                                                                          ──▶ data/*.parquet
```

자세한 순서와 팀 판단 기준은 [매뉴얼 2장](docs/MANUAL.md#2-권장-작업-흐름)에 있습니다.

## 빠른 시작

필요한 것: Python 3.10+, 최신 Chrome 또는 Edge. AI 초안까지 쓰려면 NVIDIA GPU (24 GB 권장).

```bash
git clone https://github.com/Seungtae451/subtask_labeling_gui.git && cd subtask_labeling_gui
python3 -m venv .venv && . .venv/bin/activate
pip install pyarrow av                                  # 라벨링만 할 때는 이것으로 충분
python subtask_label_gui.py --selftest                  # selftest ok
python subtask_label_gui.py --dataset /data/rby1_pick_place
```

브라우저에서 `http://127.0.0.1:7861/` 이 열립니다. 오른쪽 **＋ New template** 으로 라벨을 순서대로 적고 시작하세요.

AI 초안까지 쓰려면 다음을 추가로 설치하고, 모델을 `models/` 에 넣습니다.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA 버전에 맞게
pip install transformers accelerate pillow
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct --local-dir models/Qwen3-VL-8B-Instruct
```

GPU 서버에서 실행하고 내 PC에서 볼 때:

```bash
python subtask_label_gui.py --dataset /data/rby1_pick_place --no-browser   # 서버
ssh -N -L 7861:127.0.0.1:7861 <사용자>@<GPU서버>                            # 내 PC, 그 다음 http://127.0.0.1:7861/
```

## 자주 쓰는 단축키

| 키 | 동작 | 키 | 동작 |
|---|---|---|---|
| `Space` | 재생 / 정지 | `K` | 재생 위치에서 구간 나누기 |
| `←` `→` | 1 프레임 이동 | `S` / `E` | 선택 구간의 시작 / 끝을 재생 위치로 |
| `Shift` + `←` `→` | 1초 이동 | `Ctrl` + `S` | 초안 저장 |

전체 목록은 [매뉴얼 9장](docs/MANUAL.md#9-키보드-단축키).

## 실행 옵션

| 옵션 | 설명 |
|---|---|
| `--dataset <폴더>` | 시작할 때 불러올 데이터셋 (생략하면 화면에서 입력) |
| `--model <폴더>` | 처음 선택할 모델 폴더 (기본 `models/Qwen3-VL-8B-Instruct`) |
| `--port <번호>` | 포트 변경 (기본 7861, `0` 이면 빈 포트 자동 선택) |
| `--no-browser` | 브라우저 자동 열기 끄기 |
| `--examples <개수>` | 초안마다 예시로 보여 줄 승인 에피소드 수 (기본 2, `0` 이면 끔) |
| `--load-4bit` | bf16 모델을 4-bit 로 올려 GPU 메모리 절약 (`bitsandbytes` 필요) |
| `--export` | 승인된 에피소드를 모두 데이터셋에 기록하고 종료 (화면 없음) |
| `--selftest` | 내부 검사만 실행하고 종료 |

## 학습에서 라벨 읽기

승인된 라벨은 LeRobot 에서 바로 읽힙니다.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.language_render import active_at

ds = LeRobotDataset("local/rby1_pick_place", root="/data/rby1_pick_place")
item = ds[123]
row = active_at(float(item["timestamp"]), persistent=item["language_persistent"], style="subtask")
print(row["content"] if row else None)   # 예: "grasp"
```

저장 형식의 자세한 구조와 되돌리는 방법은 [매뉴얼 13장](docs/MANUAL.md#13-저장-형식)에 있습니다.

## 라벨 취소와 원본 복원

- **에피소드 하나** : 에피소드를 열고 오른쪽 아래 **Clear labels**. 구간이 모두 지워지고 회색(라벨 없음)으로 돌아가며, 승인된 에피소드였다면 `data/*.parquet` 에서도 그 에피소드의 서브태스크가 지워집니다. 되돌릴 수 없습니다.
- **승인만 취소** : 고친 뒤 **Save draft**. 구간은 초안으로 남고 데이터셋에서는 빠집니다.
- **데이터셋 전체를 원본으로** : 도구를 끄고 백업 폴더를 제자리에 복사합니다.

```bash
cd /data/rby1_pick_place
cp -a .subtask_label_backup/. .                                   # 라벨링 전 원본으로 덮어쓰기
mv meta/subtask_annotations.json ~/subtask_annotations.bak.json   # 초안·템플릿 작업 파일 치우기
```

자세한 내용은 [매뉴얼 10.2](docs/MANUAL.md#102-라벨-지우기-clear-labels), [13.5](docs/MANUAL.md#135-데이터셋을-원본으로-되돌리기).

## 문서

| 문서 | 내용 |
|---|---|
| 📘 [사용자 매뉴얼](docs/MANUAL.md) | 작업 흐름, 설치, 화면 구성, 구간 편집, 라벨 지우기, AI 초안, 저장 형식·원본 복원, 문제 해결, FAQ |
| 🤖 [AGENTS.md](AGENTS.md) | AI 코딩 도구가 읽고 그대로 설치·실행하는 지침 |
| 🧩 [DESIGN.md](DESIGN.md) | 설계와 구현 결정 (개발자용) |
