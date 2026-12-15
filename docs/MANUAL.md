# Subtask Labeler 사용자 매뉴얼

LeRobot 데이터셋의 **헤드(바디) 카메라 영상**을 보면서 에피소드를 서브태스크 구간으로 나누고 저장하는 로컬 라벨링 도구입니다.
로컬 비전-언어 모델(기본 `Qwen3-VL-8B-Instruct`)이 초안을 만들고, 사람이 경계를 다듬어 승인(Accept)하면 LeRobot 공식 형식으로 데이터셋에 기록됩니다.

> 이 문서는 `subtask_label_gui.py` 하나로 이루어진 현재 버전을 기준으로 합니다. 화면의 버튼과 메시지는 영어이므로,
> 본문에서는 화면에 보이는 영어 이름을 그대로 **굵게** 표기합니다.
> 설치를 AI 에이전트에게 맡기려면 저장소의 [AGENTS.md](../AGENTS.md) 를 쓰세요.

---

## 목차

**시작하기**
1. [한눈에 보기](#1-한눈에-보기)
2. [권장 작업 흐름](#2-권장-작업-흐름)
3. [설치](#3-설치)
4. [실행](#4-실행)
5. [데이터셋 준비와 불러오기](#5-데이터셋-준비와-불러오기)

**라벨링**

6. [화면 구성](#6-화면-구성)
7. [라벨 템플릿 만들기](#7-라벨-템플릿-만들기)
8. [구간 편집](#8-구간-편집)
9. [키보드 단축키](#9-키보드-단축키)
10. [검사, 저장, 승인, 지우기](#10-검사-저장-승인-지우기)

**AI 초안**

11. [AI 초안 만들기](#11-ai-초안-만들기)
12. [승인할수록 똑똑해지는 원리](#12-승인할수록-똑똑해지는-원리)

**데이터와 운영**

13. [저장 형식](#13-저장-형식)
14. [문제 해결](#14-문제-해결)
15. [자주 묻는 질문](#15-자주-묻는-질문)

---

## 1. 한눈에 보기

| 항목 | 내용 |
|---|---|
| 형태 | Python 파일 하나 (`subtask_label_gui.py`), 브라우저에서 사용 |
| 주소 | `http://127.0.0.1:7861/` (기본 포트 7861) |
| 지원 데이터 | LeRobot **v2.1** (에피소드마다 mp4 하나), **v3** (mp4 하나에 여러 에피소드) |
| 표시 카메라 | 헤드/바디 카메라만. 이름에 `wrist`, `hand` 가 들어간 카메라는 숨김 |
| AI 초안 | `./models/` 아래의 로컬 VL 모델 (기본 `Qwen3-VL-8B-Instruct`), GPU 1장 (RTX 4090 24 GB 기준). 승인된 에피소드를 예시로 보고 배움 |
| 결과 | 승인된 라벨: **LeRobot 공식 형식** (`data/*.parquet` 의 `language_persistent` 컬럼)<br>작업 중 초안·템플릿: `<데이터셋>/meta/subtask_annotations.json` |
| 네트워크 | 완전 오프라인. 127.0.0.1 에서만 열리고, 외부로 요청을 보내지 않음 |
| 원본 보호 | mp4 는 건드리지 않음. Accept/Sync/Clear labels 때만 `data/*.parquet` 와 `meta/info.json` 을 고치며, 처음 고치기 전에 원본을 `<데이터셋>/.subtask_label_backup/` 에 복사 |
| 되돌리기 | 에피소드 하나: **Clear labels** ([10.2](#102-라벨-지우기-clear-labels))<br>데이터셋 전체: 백업 폴더로 복원 ([13.5](#135-데이터셋을-원본으로-되돌리기)) |

핵심 규칙 세 가지만 기억하면 됩니다.

1. **빈틈 없음.** 에피소드의 모든 순간은 반드시 어떤 서브태스크에 속해야 합니다. 경계를 움직이면 옆 구간이 항상 따라옵니다.
2. **템플릿 순서대로, 한 번씩.** 템플릿의 각 라벨은 정확히 한 번, 정해진 순서대로 나와야 합니다.
3. **Accept 는 검사를 통과해야만 저장됩니다.** 문제가 있으면 목록이 뜨고 저장되지 않습니다.

---

## 2. 권장 작업 흐름

```
 템플릿 정하기        기준 에피소드 3~5개       나머지 일괄 초안          검토 · 승인
 reach→grasp→…  ──▶  직접 라벨링 후 Accept  ──▶  Draft all unlabeled  ──▶  Needs review 필터로
                     (AI 의 예시가 됨)           (밤새 실행 가능)          하나씩 다듬고 Accept
                                                                          ──▶ data/*.parquet
```

1. **템플릿 확정** : 팀이 함께 라벨 이름과 순서를 정하고 템플릿을 저장합니다 ([7장](#7-라벨-템플릿-만들기)).
2. **기준 에피소드 승인** : 대표적인 에피소드 3~5개를 직접(또는 AI 초안을 고쳐서) 꼼꼼히 라벨링하고 Accept 합니다. 이것이 AI 의 예시가 됩니다 ([12장](#12-승인할수록-똑똑해지는-원리)).
3. **일괄 초안** : 나머지를 **Draft all unlabeled** 로 한꺼번에 초안을 만듭니다. 예전에 만든 AI 초안도 새 예시로 다시 만들려면 **Also redo AI drafts using my approved episodes** 를 체크합니다 ([11.2](#112-전체-일괄-초안-draft-all-unlabeled)).
4. **검토** : **Needs review** 필터를 켜고 에피소드를 하나씩 엽니다.
   - 0.5x~1x 로 한 번 재생하며 경계를 확인합니다.
   - 틀린 경계는 해당 프레임으로 이동한 뒤 `S`/`E` 또는 드래그로 고칩니다.
   - 빠진 단계는 `K` 로 나누어 추가합니다.
5. **승인** : **Accept episode**. 검사를 통과하면 초록이 되고, LeRobot 데이터셋에 기록되며, 다음 에피소드를 열지 묻습니다.
6. **반복** : AI 초안이 자주 틀리면, 승인이 더 쌓인 뒤 3단계를 다시 돌립니다 (사람이 저장한 초안은 그대로 남음).
   잘못 라벨링한 에피소드는 **Clear labels** 로 지우고 처음부터 다시 할 수 있습니다.
7. **완료** : **Approved** 필터 개수가 전체 개수와 같아지면 끝입니다.

판단 기준(팀 공통):

- 경계는 **눈에 보이는 동작이 바뀌는 프레임**에 둡니다. 예: `grasp` 는 그리퍼가 닫히기 시작하는 순간부터.
- 대기·정지 시간은 진행 중인 단계에 포함합니다.
- 애매하면 **Save draft** 로 남겨 두고 팀에 공유한 뒤 결정합니다.

---

## 3. 설치

### 3.1 요구 사항

- Python 3.10 이상
- 최신 Chrome 또는 Edge (영상 재생용)
- AI 초안을 쓰려면 NVIDIA GPU (24 GB 권장)와 CUDA 버전에 맞는 PyTorch

### 3.2 패키지 설치

```bash
git clone https://github.com/Seungtae451/subtask_labeling_gui.git && cd subtask_labeling_gui
python3 -m venv .venv && . .venv/bin/activate
pip install pyarrow av
```

- `pyarrow` : **필수**입니다. v3 의 `meta/episodes/*.parquet` 을 읽고, Accept 할 때 `data/*.parquet` 에 라벨을 씁니다 (v2.1 도 Accept 에 필요).
- `av` (PyAV) : AI 초안용 프레임 추출에 필요합니다.

AI 초안까지 쓸 때는 다음을 추가로 설치합니다.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA 버전에 맞게 (cu121, cu118 …)
pip install transformers accelerate pillow
```

모델 형식에 따라 하나를 더 설치합니다.

| 모델 형식 | 추가 패키지 |
|---|---|
| 일반 bf16 모델을 그대로 (**기본값** `Qwen3-VL-8B-Instruct`, 약 17 GB) | 추가 없음 |
| GPTQ 4-bit 모델 (예: `Qwen3.5-27B-GPTQ-Int4`) | `pip install gptqmodel optimum` |
| 일반(bf16) 모델을 4-bit 로 줄여서 올릴 때 (`--load-4bit`) | `pip install bitsandbytes` |

`Qwen3-VL` 을 쓰려면 이를 지원하는 최신 `transformers` 가 필요합니다. 모델 로드에서 `Unrecognized model` 같은 오류가 나면 `pip install -U transformers` 를 먼저 해 보세요.

### 3.3 모델 폴더 준비

도구는 인터넷에서 모델을 받지 않습니다. 인터넷이 되는 곳에서 미리 내려받아 아래처럼 둡니다.

```
subtask_labeling_gui/
  subtask_label_gui.py
  models/
    Qwen3-VL-8B-Instruct/        # 기본 모델. config.json 이 있어야 인식됨
    Qwen3.5-27B-GPTQ-Int4/       # 선택 사항
```

```bash
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct --local-dir models/Qwen3-VL-8B-Instruct
```

`models/` 아래에서 `config.json` 이 있는 폴더는 모두 화면 상단의 모델 선택 목록에 나타납니다. `models/` 는 git 에서 제외되어 있어 `git pull` 로 지워지지 않습니다.

### 3.4 설치 확인

```bash
python subtask_label_gui.py --selftest
# selftest ok
```

---

## 4. 실행

```bash
python subtask_label_gui.py --dataset /data/rby1_pick_place
```

실행하면 터미널에 주소가 출력되고 브라우저가 자동으로 열립니다. 종료는 터미널에서 `Ctrl+C` 입니다.

```
Subtask label GUI: http://127.0.0.1:7861/  (offline, loopback only)  model: .../models/Qwen3-VL-8B-Instruct
```

### 4.1 실행 옵션

| 옵션 | 설명 |
|---|---|
| `--dataset <폴더>` | 시작할 때 불러올 데이터셋. 생략하면 화면에서 경로를 입력 |
| `--model <폴더>` | 처음 선택할 모델 폴더. 생략하면 `models/Qwen3-VL-8B-Instruct`, 없으면 `models/` 의 첫 폴더 |
| `--load-4bit` | bf16 모델을 4-bit 로 양자화해서 올림 (`bitsandbytes` 필요). 이미 GPTQ/AWQ 인 모델에는 영향 없음 |
| `--examples <개수>` | AI 초안 한 번에 예시로 보여 줄 승인된 에피소드 수 (기본 2, `0` 이면 끔). [12장](#12-승인할수록-똑똑해지는-원리) 참고 |
| `--port <번호>` | 포트 변경 (기본 7861). `--port 0` 은 빈 포트를 자동 선택 |
| `--no-browser` | 브라우저 자동 열기 끄기 |
| `--export` | 승인된 에피소드 전부를 LeRobot 공식 형식으로 데이터셋에 쓰고 종료 (`--dataset` 필요, 화면 없음). [13.2](#132-예전에-승인한-에피소드를-데이터셋에-쓰기) 참고 |
| `--selftest` | 내부 검사만 실행하고 종료 |

### 4.2 GPU 서버에서 실행하고 내 PC에서 보기

보안을 위해 서버는 `127.0.0.1` 에서만 열립니다. 다른 PC에서 보려면 SSH 터널을 씁니다.

```bash
# GPU 서버에서
python subtask_label_gui.py --dataset /data/rby1_pick_place --no-browser

# 내 PC에서
ssh -N -L 7861:127.0.0.1:7861 <사용자>@<GPU서버>
# 그 다음 내 PC 브라우저로 http://127.0.0.1:7861/ 접속
```

`http://<서버IP>:7861` 처럼 직접 접속하는 방식은 의도적으로 막혀 있습니다 (`{"error": "Forbidden"}`).

---

## 5. 데이터셋 준비와 불러오기

### 5.1 필요한 폴더 구조

**LeRobot v3**

```
<dataset>/
  meta/info.json                     # codebase_version "v3.x", fps, features, video_path
  meta/episodes/**/*.parquet         # episode_index, length, tasks, videos/<cam>/... 열
  data/chunk-000/file-000.parquet    # Accept 때 라벨이 기록되는 곳
  videos/<cam>/chunk-000/file-000.mp4
```

**LeRobot v2.1**

```
<dataset>/
  meta/info.json                     # fps, features, video_path, chunks_size
  meta/episodes.jsonl                # 줄마다 {"episode_index":..,"length":..,"tasks":[..]}
  data/chunk-000/episode_000000.parquet
  videos/chunk-000/<cam>/episode_000000.mp4
```

도구가 확인하는 것:

- `meta/info.json` 이 있어야 합니다.
- `features` 중 `dtype` 이 `video` 이고 이름에 `wrist`/`hand` 가 없는 카메라가 하나 이상 있어야 합니다.
- 에피소드 목록(`meta/episodes/` 또는 `meta/episodes.jsonl`)이 비어 있으면 안 됩니다.

### 5.2 불러오기

1. 상단 입력창에 데이터셋 폴더 경로를 입력합니다. (예: `/data/rby1_pick_place`)
2. **Load** 를 누르거나 Enter 를 칩니다.
3. 왼쪽에 에피소드 목록이 나오고, 아직 승인되지 않은 첫 에피소드가 자동으로 열립니다.

마지막으로 연 경로는 브라우저에 기억되어 다음에 자동으로 채워집니다.

### 5.3 카메라 선택

헤드/바디 카메라가 여러 개라면 영상 위 왼쪽 드롭다운에서 바꿀 수 있습니다. 카메라가 하나면 드롭다운은 비활성입니다.
선택한 카메라는 AI 초안에도 그대로 쓰입니다.

---

## 6. 화면 구성

```
┌──────────────────────────────── 상단 바 ────────────────────────────────┐
│ 데이터셋 경로 [Load]  Offline·127.0.0.1:7861  [모델 선택] ● ready  알림 │
├──────────────┬───────────────────────────────────┬─────────────────────┤
│ 에피소드 목록 │ 카메라 / 에피소드 번호 / 현재 시간  │ Label template      │
│ All·Needs    │                                   │  템플릿 선택/편집    │
│ review·      │            영상                    │ Subtasks            │
│ Approved     │                                   │  구간 목록           │
│ [Draft all   │ ▶Play ◀‹ ›▶ 속도     ✂Split ＋Add  │ 검사 결과            │
│  unlabeled]  │ ─────────── 타임라인 ───────────── │ [Generate AI draft] │
│ □ Also redo  │ 단축키 안내                        │ [Check] [Save draft]│
│ [Sync …]     │                                   │ [Accept episode]    │
│ ● Episode 0  │                                   │ [Clear labels]      │
└──────────────┴───────────────────────────────────┴─────────────────────┘
```

### 6.1 상단 바

- **Offline · 127.0.0.1:포트** : 오프라인으로 동작 중이며 어느 포트에서 열렸는지 표시합니다.
- **모델 선택** : `models/` 에서 찾은 모델 목록. 바꾸면 이전 모델은 GPU 에서 내려가고, 새 모델은 다음 AI 초안 때 올라갑니다.
- **모델 상태** : 초록 `ready` 는 모델 폴더가 있음, 노랑 `folder missing` 은 폴더를 찾지 못함.
- **알림 영역** (오른쪽 끝) : 진행 상황과 오류가 표시됩니다. 빨간 글씨는 오류입니다.

### 6.2 에피소드 목록 (왼쪽)

점 색깔로 상태를 표시합니다.

| 점 | 상태 | 의미 |
|---|---|---|
| 회색 | none | 아직 라벨 없음 |
| 주황 | draft | 초안 저장됨 (AI 초안 또는 Save draft), 아직 승인 전 |
| 초록 | approved | 검사 통과 후 승인됨, LeRobot 데이터셋에 기록됨 |

- 필터: **All** (전체), **Needs review** (승인 안 된 것 전부), **Approved** (승인된 것).
- 각 행에는 에피소드 번호, 작업 설명(task), 길이(초)가 나옵니다.
- **Draft all unlabeled** : 라벨 없는 에피소드 전부에 AI 초안을 만듭니다 ([11.2](#112-전체-일괄-초안-draft-all-unlabeled)).
- **Also redo AI drafts using my approved episodes** : 체크하면, 사람이 손대지 않은 AI 초안도 승인된 에피소드를 보고 다시 만듭니다 ([12.3](#123-이미-만든-초안-다시-만들기)).
- **Sync approved → LeRobot dataset** : 승인된 에피소드 전부를 데이터셋에 다시 씁니다. 보통은 Accept 할 때마다 자동으로 기록되므로 필요 없고, [13.2](#132-예전에-승인한-에피소드를-데이터셋에-쓰기) 의 경우에만 씁니다.

### 6.3 영상과 타임라인 (가운데)

- 영상을 클릭하거나 **Play** 로 재생/정지합니다. 속도는 0.25x, 0.5x, 1x, 1.5x, 2x, 4x.
- **◀‹** / **›▶** 는 1 프레임씩 이동합니다.
- 타임라인에서 빈 곳을 클릭하거나 드래그하면 그 위치로 이동합니다 (흰 세로줄이 재생 위치).
- 색 막대가 서브태스크 구간입니다. 막대를 클릭하면 선택, 막대 양 끝을 드래그하면 경계 이동입니다.

### 6.4 오른쪽 패널

- **Label template** : 템플릿 선택과 편집 ([7장](#7-라벨-템플릿-만들기))
- **Subtasks** : 구간 목록. 각 줄에서 라벨, 시작/끝 시간, ⇤ ⇥ ✕ 버튼을 씁니다. 저장 안 된 변경이 있으면 `● unsaved` 가 보입니다.
- 검사 결과 상자: 문제 목록(빨강) 또는 `✓ All checks pass.`(초록)
- 하단 버튼: **✨ Generate AI draft**, **Check labels**, **Save draft**, **Accept episode**, **Clear labels** (빨간 글씨)

---

## 7. 라벨 템플릿 만들기

템플릿은 "이 작업은 어떤 서브태스크가 어떤 순서로 일어나는가" 를 정의합니다. 데이터셋마다 저장되며, 팀원 모두가 같은 템플릿을 쓰게 됩니다.

1. 오른쪽 **Label template** 드롭다운에서 **＋ New template** 을 고릅니다.
2. 템플릿 이름을 입력합니다. (예: `pick_place_v1`)
3. 아래 칸에 라벨을 **한 줄에 하나씩, 실제 일어나는 순서대로** 적습니다.
   ```
   reach
   grasp
   lift
   place
   release
   ```
4. **Save template** 을 누릅니다.

규칙:

- 이름이 있어야 하고, 라벨은 비어 있으면 안 되며 서로 달라야 합니다.
- 같은 이름으로 다시 저장하면 덮어씁니다.
- 라벨 순서가 곧 검사 기준이 되므로 순서를 신중하게 정하세요.

작성 팁:

- 라벨 이름은 짧은 동사 위주의 영어 소문자를 권장합니다 (`reach`, `grasp`, ...). AI 모델이 이해하기 쉽습니다.
- 대기/이동 시간 같은 애매한 구간은 따로 라벨을 만들지 말고, 진행 중인 단계나 다음 단계에 포함시키는 것이 팀 기준입니다.
- 이미 승인된 에피소드가 있는 상태에서 템플릿 라벨을 바꾸면, 기존 라벨이 `(unknown)` 으로 보일 수 있고 그 에피소드들은 AI 예시에서도 빠집니다. 바꿔야 한다면 새 이름의 템플릿을 만드는 것을 권장합니다.

---

## 8. 구간 편집

### 8.1 빈틈 없는 경계 (연결된 경계)

이 도구의 가장 중요한 동작입니다. 서로 붙어 있는 두 구간의 경계는 **항상 함께 움직입니다.**

- 한 구간의 끝을 오른쪽으로 끌면, 다음 구간의 시작도 같이 오른쪽으로 갑니다.
- 그래서 경계를 어떻게 움직여도 구간 사이에 빈틈이나 겹침이 생기지 않습니다.
- 각 구간은 최소 0.05초 길이를 유지하므로, 옆 구간을 없앨 만큼 밀 수는 없습니다.
- 맨 앞 구간의 시작은 0초까지, 맨 뒤 구간의 끝은 에피소드 끝까지만 움직입니다.
- 이 연결은 끌 수 없습니다 (팀 규칙).

### 8.2 가장 빠른 방법: 재생하면서 K 로 자르기

빈 에피소드에서 처음부터 직접 라벨링할 때 추천하는 방법입니다.

1. 템플릿을 선택하고 영상을 처음부터 재생합니다 (`Space`).
2. 단계가 바뀌는 순간마다 `K` (또는 **✂ Split**) 를 누릅니다.
   - 첫 `K` 에서 에피소드 전체를 덮는 첫 번째 라벨 구간이 생기고, 그 자리에서 둘로 나뉩니다.
   - 새로 생긴 뒤쪽 구간에는 템플릿에서 **아직 쓰지 않은 다음 라벨**이 자동으로 붙습니다.
3. 끝까지 재생하면 모든 단계가 빈틈 없이 나뉘어 있습니다.
4. 필요하면 `0.25x` 속도와 `←` `→` 프레임 이동으로 경계를 정밀하게 다듬습니다.

이미 구간이 있는 에피소드에서도 `K` 는 재생 위치 아래의 구간을 둘로 나눕니다. 재생 위치가 구간 끝에서 0.05초 이내면 나누지 않습니다.

### 8.3 경계 정밀 조정

방법이 네 가지 있으며 모두 연결된 경계 규칙을 따릅니다.

| 방법 | 사용법 |
|---|---|
| 드래그 | 타임라인 막대의 왼쪽/오른쪽 끝을 끌기. 끄는 동안 영상이 경계 위치를 보여 줌 |
| 재생 위치로 맞추기 | 구간 선택 후 원하는 프레임으로 이동하고 `S`(시작) 또는 `E`(끝). 목록의 ⇤ ⇥ 버튼도 동일 |
| 숫자 입력 | 목록에서 시작/끝 칸에 초 단위로 입력 (0.01초 단위) |
| 프레임 이동 | `←` `→` 1 프레임, `Shift`+`←` `→` 1초 |

추천: 대략 드래그한 뒤 `←` `→` 로 정확한 프레임을 찾고 `S`/`E` 로 확정합니다.

### 8.4 라벨 바꾸기, 추가, 삭제

- **라벨 바꾸기** : 목록에서 해당 구간의 드롭다운을 바꿉니다.
- **추가 (`A` / ＋ Add subtask)** : 재생 위치에서 1초짜리 구간을 아직 안 쓴 라벨로 추가합니다. 빈틈 없는 편집에는 `K` 가 더 적합하므로, 추가는 보조용으로 쓰세요.
- **삭제 (✕)** : 구간을 지우면 바로 앞 구간이 그 시간만큼 늘어납니다 (맨 앞 구간이면 뒤 구간이 앞으로 늘어남). 빈틈이 생기지 않습니다.

---

## 9. 키보드 단축키

입력창이나 드롭다운에 커서가 있을 때는 단축키가 동작하지 않습니다 (`Ctrl+S` 는 예외). 빈 곳을 한 번 클릭한 뒤 쓰세요.

| 키 | 동작 |
|---|---|
| `Space` | 재생 / 정지 |
| `←` / `→` | 1 프레임 뒤로 / 앞으로 |
| `Shift` + `←` / `→` | 1초 뒤로 / 앞으로 |
| `K` | 재생 위치에서 구간 나누기 (Split) |
| `A` | 재생 위치에 구간 추가 |
| `S` | 선택한 구간의 시작 = 재생 위치 |
| `E` | 선택한 구간의 끝 = 재생 위치 |
| `Ctrl` + `S` | 초안 저장 (Save draft) |

마우스:

| 동작 | 결과 |
|---|---|
| 영상 클릭 | 재생 / 정지 |
| 타임라인 빈 곳 클릭·드래그 | 재생 위치 이동 |
| 구간 막대 클릭 | 구간 선택 |
| 구간 막대 끝 드래그 | 경계 이동 (옆 구간 함께 이동) |
| 목록의 구간 줄 클릭 | 선택하고 그 구간 시작으로 이동 |

---

## 10. 검사, 저장, 승인, 지우기

### 10.1 세 가지 버튼의 차이

| 버튼 | 검사 | 저장 | 상태 |
|---|---|---|---|
| **Check labels** | 실행 | 저장 안 함 | 변화 없음 |
| **Save draft** (`Ctrl+S`) | 하지 않음 | 문제가 있어도 저장 | draft (주황) |
| **Accept episode** | 실행 | 문제가 없을 때만 저장 + **LeRobot 데이터셋에 기록** | approved (초록) |
| **Clear labels** | 하지 않음 | 이 에피소드의 라벨을 모두 지움 (승인된 경우 데이터셋에서도 지움) | none (회색) |

- 작업 중간에 자리를 비울 때는 **Save draft** 로 저장하세요.
- Accept 하면 알림에 `Episode accepted · LeRobot dataset updated (data/chunk-000/file-000.parquet)` 처럼 고친 파일이 표시되고, 다음 미승인 에피소드를 열지 묻습니다.
- 승인된 에피소드를 다시 고쳐서 **Save draft** 하면 상태가 draft 로 돌아가고, 데이터셋(parquet)에서도 그 에피소드의 서브태스크가 지워집니다. 다시 Accept 해야 합니다.
- 저장 안 된 변경이 있을 때 다른 에피소드를 열거나 창을 닫으면 확인 창이 뜹니다.

### 10.2 라벨 지우기 (Clear labels)

에피소드의 라벨을 처음부터 다시 하고 싶거나, 라벨링 자체를 취소하고 싶을 때 씁니다.

1. 에피소드를 열고 오른쪽 아래 **Clear labels** 를 누릅니다.
2. 확인 창에서 확인을 누릅니다. 승인된 에피소드라면 `Its subtasks are also removed from the LeRobot dataset.` 이 함께 표시됩니다.
3. 구간이 모두 사라지고 에피소드가 회색(none)으로 돌아갑니다. 승인된 에피소드였다면 알림에 `Labels cleared · LeRobot dataset updated (…)` 처럼 고친 파일이 표시됩니다.

지워지는 것과 남는 것:

- 작업 파일(`meta/subtask_annotations.json`)에서 이 에피소드의 초안·승인 기록이 지워집니다. 템플릿과 다른 에피소드는 그대로입니다.
- 승인된 에피소드였다면 `data/*.parquet` 에서 이 에피소드의 서브태스크 행이 지워집니다. 다른 도구가 쓴 행(`plan`, `memory` 등)과 다른 에피소드는 그대로입니다.
- **되돌릴 수 없습니다.** 다시 라벨링하거나 AI 초안을 새로 만들어야 합니다. 지운 에피소드는 라벨 없는 상태가 되므로 **Draft all unlabeled** 의 대상이 됩니다.
- **Save draft** 로 승인을 푸는 것과의 차이: Save draft 는 구간을 초안으로 남겨 두지만, Clear labels 는 구간까지 지웁니다.

데이터셋 전체를 도구를 쓰기 전 원본으로 되돌리려면 [13.5](#135-데이터셋을-원본으로-되돌리기) 를 보세요.

### 10.3 검사 항목과 오류 메시지

| 화면 메시지 | 의미 | 해결 |
|---|---|---|
| `Missing label: X` | 템플릿 라벨 X 가 없음 | `K` 로 구간을 나눠 X 를 붙임 |
| `Unknown label: X` | 템플릿에 없는 라벨 X 가 있음 | 드롭다운에서 올바른 라벨로 변경 |
| `Repeated label: X` | X 가 두 번 이상 나옴 | 하나를 지우거나 다른 라벨로 변경 |
| `Each segment needs 0 <= start < end <= episode length.` | 시작이 끝보다 늦거나 범위를 벗어남 | 숫자 칸 확인 |
| `Segments overlap.` | 구간이 겹침 | 경계를 한 번 드래그하면 연결 규칙으로 정리됨 |
| `Gaps - every moment must belong to a subtask: …` | 표시된 시간대가 비어 있음 (0.05초 초과) | 해당 경계를 드래그하거나 `S`/`E` 로 맞춤 |
| `Labels are out of template order.` | 템플릿 순서와 다름 | 라벨 드롭다운을 순서에 맞게 변경 |
| `Select or create a label template first.` | 템플릿이 선택되지 않음 | [7장](#7-라벨-템플릿-만들기) 참고 |
| `Subtask 'X' is shorter than one frame.` | X 구간이 한 프레임보다 짧아 프레임에 맞추면 사라짐 (Accept 때) | X 를 한 프레임 이상으로 늘림 |

---

## 11. AI 초안 만들기

AI 초안을 쓰려면 [3.2](#32-패키지-설치) 의 GPU 패키지와 [3.3](#33-모델-폴더-준비) 의 모델 폴더가 필요합니다.

### 11.1 한 에피소드

1. 에피소드를 열고 템플릿을 선택합니다.
2. **✨ Generate AI draft** 를 누릅니다. 이미 구간이 있으면 바꿀지 묻습니다.
3. 모델이 에피소드 전체에서 프레임 24장을 고르게 뽑아 보고, 템플릿 순서대로 구간을 제안합니다. 같은 템플릿으로 승인된 에피소드가 있으면 그것을 예시로 함께 봅니다 ([12장](#12-승인할수록-똑똑해지는-원리)).
4. 결과가 타임라인에 표시되고 검사 결과도 함께 나옵니다. 예시를 썼다면 알림에 `Draft ready (learned from approved episode 3, 7)` 처럼 어떤 에피소드에서 배웠는지 표시됩니다. 아직 **저장되지 않은 상태**(`● unsaved`)입니다.

처음 실행할 때는 모델을 GPU 에 올리느라 수십 초에서 몇 분이 걸릴 수 있습니다. 그 다음부터는 빠릅니다.

AI 초안은 항상 0초부터 끝까지 빈틈 없이 채워진 형태로 나옵니다. 모델이 어떤 단계를 찾지 못하면 그 단계는 빠진 채로 나오고, 검사에서 `Missing label` 로 표시됩니다. 직접 `K` 로 추가해 주세요.

### 11.2 전체 일괄 초안 (Draft all unlabeled)

1. 템플릿을 선택하고 왼쪽 **Draft all unlabeled** 를 누릅니다. 손대지 않은 AI 초안도 다시 만들려면 먼저 **Also redo AI drafts using my approved episodes** 를 체크합니다.
2. 확인 창에서 몇 개를 처리할지, 승인된 에피소드 몇 개를 예시로 쓸지 보여 줍니다.
3. 진행 상황이 `Drafting 3 / 120…` 처럼 표시되고, 그 아래에 `Learning from approved episode 3, 7` 처럼 지금 예시로 쓰는 에피소드가 나옵니다. 끝난 에피소드는 바로 주황(draft)으로 바뀝니다.
4. 중간에 멈추려면 같은 버튼(**Stop after this episode**)을 누릅니다. 현재 에피소드까지만 하고 멈춥니다.

안전 장치:

- 기본은 **라벨이 없는(회색) 에피소드만** 처리합니다.
- 다시 만들기를 체크해도 **사람이 저장한 초안과 승인된 에피소드는 절대 건드리지 않습니다.** 다시 만드는 것은 AI 가 쓰고 아무도 저장하지 않은 초안뿐입니다.
- 일괄 처리 중에 사람이 Accept 한 에피소드는 바로 다음 에피소드부터 예시로 쓰입니다.
- 처리 중에 사용자가 같은 에피소드를 저장했다면 사용자 저장을 우선합니다.
- 한 에피소드가 실패해도(메모리 부족, 영상 오류 등) 나머지는 계속 진행되고, 실패 목록이 빨간 글씨로 남습니다.
- 일괄 처리 중에는 모델을 바꿀 수 없습니다.

일괄 초안을 밤새 돌려 두고, 다음 날 **Needs review** 필터로 하나씩 검토하는 방식이 가장 효율적입니다.

### 11.3 AI 초안의 한계

AI 는 프레임 24장만 보므로, 특히 승인된 예시가 없을 때는 경계가 1~2초 정도 틀리는 경우가 흔합니다. **AI 초안은 출발점일 뿐이며, 반드시 사람이 영상을 보며 경계를 확인한 뒤 Accept 해야 합니다.**

---

## 12. 승인할수록 똑똑해지는 원리

사람이 고쳐서 Accept 한 에피소드가 많아질수록 AI 초안이 팀의 경계 기준에 가까워집니다. 모델 자체를 다시 학습(fine-tuning)하는 것이 아니라, **초안을 만들 때마다 승인된 에피소드를 "풀이 예시"로 함께 보여 주는 방식**(few-shot)입니다. 따라서 따로 학습을 돌릴 필요가 없고, Accept 하는 즉시 다음 초안부터 반영됩니다.

### 12.1 AI 가 보는 것

초안 하나를 만들 때 모델은 다음을 봅니다.

1. **예시 에피소드** (기본 2개) : 승인된 에피소드의 프레임과, 사람이 정한 구간을 정답으로.
   - 예시마다 고르게 뽑은 프레임 약 10장에 더해, **사람이 정한 경계마다 0.4초 앞과 뒤의 프레임**을 넣습니다. 그래서 모델은 "이 팀은 이런 장면에서 단계를 바꾼다" 를 직접 봅니다.
2. **단계별 보통 길이** : 승인된 에피소드 전체에서 각 단계가 에피소드의 몇 %, 몇 초 정도인지(중앙값). 참고용일 뿐이며, 프레임 내용이 우선이라고 모델에게 알려 줍니다.
3. **라벨링할 에피소드** : 프레임 24장.

### 12.2 예시를 고르는 기준

- 승인된 에피소드 중 **라벨 목록이 지금 템플릿과 똑같은** 것만 씁니다. 템플릿을 바꾸면 이전 템플릿으로 승인한 에피소드는 예시에서 빠집니다.
- 그중에서 **작업 설명(task)이 같은** 에피소드를 먼저, 그다음 **길이가 비슷한** 에피소드를 고릅니다.
- 라벨링 중인 에피소드 자신은 예시로 쓰지 않습니다.
- 승인된 에피소드가 하나도 없으면 템플릿과 영상만 보고 판단합니다. 일괄 초안의 확인 창에는 `No approved episodes yet, so there is nothing to learn from.` 이 나옵니다.

### 12.3 이미 만든 초안 다시 만들기

승인이 쌓인 뒤, 예전에 만든 AI 초안을 새 예시로 다시 만들 수 있습니다.

1. 왼쪽 **Also redo AI drafts using my approved episodes** 를 체크합니다.
2. **Draft all unlabeled** 를 누릅니다. 확인 창에 처리할 개수(라벨 없는 에피소드와 손대지 않은 AI 초안)가 나옵니다.

무엇이 "손대지 않은 AI 초안" 인지는 작업 파일의 `source` 로 구분합니다 ([13.3](#133-작업-파일-metasubtask_annotationsjson)).

| 상태 | 다시 만드는가 |
|---|---|
| 라벨 없음 (회색) | 예 |
| 일괄 초안으로 만들어진 뒤 아무도 저장하지 않은 초안 (`source: ai`) | 체크했을 때만 예 |
| 사람이 **Save draft** 한 초안 (`source: human`). **Generate AI draft** 결과를 Save draft 한 것도 포함 | 아니요 |
| 승인된 에피소드 | 아니요 |

### 12.4 설정과 비용

- 예시 개수는 `--examples <개수>` 로 바꿉니다 (기본 2, `0` 이면 끔).
- 예시 하나당 입력이 약 2천 토큰 늘어나므로, 초안 하나가 조금 더 오래 걸리고 GPU 메모리를 더 씁니다. 메모리가 부족하면 `--examples 1` 또는 `0` 으로 줄이세요.
- 예시 프레임은 기억해 두었다가 다시 쓰므로, 일괄 처리에서는 두 번째 에피소드부터 빨라집니다.

### 12.5 효과를 높이는 요령

- 처음 몇 개는 특히 꼼꼼하게 승인하세요. 잘못 승인한 경계도 그대로 예시가 되어 다른 초안에 퍼집니다.
- 작업 종류(task)가 여러 가지라면 종류마다 1~2개씩 승인해 두면 좋습니다.
- 틀린 에피소드를 승인했다면, 열어서 고친 뒤 다시 Accept 하거나 Save draft 로 승인을 풀면 예시에서 빠집니다.

---

## 13. 저장 형식

라벨은 두 곳에 저장됩니다.

| 위치 | 언제 | 내용 |
|---|---|---|
| `data/*.parquet` 의 `language_persistent` 컬럼 (**LeRobot 공식 형식**) | **Accept** (또는 Sync) 할 때 | 승인된 에피소드의 서브태스크만 |
| `meta/subtask_annotations.json` (작업 파일) | 모든 저장 | 템플릿, 초안, 승인 여부, AI/사람 구분 |

공식 형식에는 "초안"이나 "승인" 개념이 없기 때문에, 작업 중인 상태는 JSON 에 두고 승인된 결과만 데이터셋에 씁니다. **학습에는 데이터셋(parquet)을 쓰면 됩니다.**

### 13.1 LeRobot 공식 형식 (`language_persistent`)

LeRobot 의 공식 주석 도구 `lerobot-annotate` 가 쓰는 것과 같은 구조입니다 (lerobot 0.7.0 기준, `lerobot/datasets/language.py`).

- `data/chunk-*/file-*.parquet` 에 `language_persistent` 와 `language_events` 컬럼이 추가됩니다.
- 에피소드의 **모든 프레임**에 그 에피소드의 서브태스크 목록 전체가 들어갑니다.
- 서브태스크 하나는 다음 한 줄입니다. `timestamp` 는 그 구간의 **시작 시각을 가장 가까운 실제 프레임 시각에 맞춘 값**입니다.

```json
{"role": "assistant", "content": "grasp", "style": "subtask", "timestamp": 2.4, "camera": null, "tool_calls": null}
```

- 한 서브태스크는 자기 `timestamp` 부터 다음 서브태스크의 `timestamp` 직전까지 이어집니다. 끝 시각을 따로 저장하지 않으므로 **형식 자체가 빈틈이 없습니다** (마지막 서브태스크는 에피소드 끝까지).
- `meta/info.json` 의 `features` 에 `language_persistent`, `language_events` (`"dtype": "language"`) 가 추가됩니다.
- `lerobot-annotate` 가 이미 쓴 다른 행(`plan`, `memory` 등)과, 이 도구에서 라벨을 단 적 없는 에피소드의 서브태스크는 그대로 둡니다.
- 예전 방식인 `subtask_index` 컬럼 + `meta/subtasks.parquet` 은 현재 LeRobot 이 쓰지 않으므로 만들지 않습니다.

LeRobot 에서 읽기:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.language_render import active_at

ds = LeRobotDataset("local/rby1_pick_place", root="/data/rby1_pick_place")
item = ds[123]
row = active_at(float(item["timestamp"]), persistent=item["language_persistent"], style="subtask")
print(row["content"] if row else None)   # 이 프레임의 서브태스크, 예: "grasp"
```

안전장치와 되돌리기:

- 파일은 임시 파일에 다 쓴 뒤 바꿔치기합니다. 쓰는 도중 꺼져도 원래 파일이 깨지지 않습니다.
- 각 파일을 **처음** 고치기 직전에 원본을 `<데이터셋>/.subtask_label_backup/` (같은 하위 경로)에 복사합니다. 이후에는 덮어쓰지 않으므로 이 폴더에는 항상 도구를 쓰기 전 원본이 남습니다. 되돌리는 순서는 [13.5](#135-데이터셋을-원본으로-되돌리기) 에 있습니다.
- 데이터 파일이 크면(v3 는 파일당 최대 수백 MB) Accept 한 번에 몇 초 걸릴 수 있습니다.

### 13.2 예전에 승인한 에피소드를 데이터셋에 쓰기

공식 형식 저장 기능이 생기기 전에 승인한 에피소드가 있거나, JSON 을 손으로 고친 경우에는 한 번 동기화하세요.

- 화면 왼쪽 **Sync approved → LeRobot dataset** 버튼, 또는
- `python subtask_label_gui.py --dataset /data/rby1_pick_place --export`

승인된 에피소드는 기록되고, 이 도구에서 draft 인 에피소드는 서브태스크가 지워지며, 라벨이 없는 에피소드는 건드리지 않습니다. 이미 최신이면 `LeRobot dataset already up to date` 가 표시됩니다.

### 13.3 작업 파일 (`meta/subtask_annotations.json`)

저장은 임시 파일에 쓴 뒤 바꿔치기하는 방식이라, 저장 도중 꺼져도 파일이 깨지지 않습니다.

```json
{
  "templates": {
    "pick_place_v1": ["reach", "grasp", "lift", "place", "release"]
  },
  "episodes": {
    "0": {
      "template": "pick_place_v1",
      "labels": ["reach", "grasp", "lift", "place", "release"],
      "segments": [
        {"label": "reach",   "start": 0.0,  "end": 2.41},
        {"label": "grasp",   "start": 2.41, "end": 4.1},
        {"label": "lift",    "start": 4.1,  "end": 6.03},
        {"label": "place",   "start": 6.03, "end": 9.5},
        {"label": "release", "start": 9.5,  "end": 11.86}
      ],
      "approved": true,
      "source": "human"
    }
  }
}
```

| 필드 | 설명 |
|---|---|
| `templates` | 템플릿 이름 → 라벨 목록 (순서 있음) |
| `episodes` | 키는 **문자열** 에피소드 번호 (`"0"`, `"1"`, …) |
| `template` / `labels` | 저장 당시 사용한 템플릿과 그 라벨 목록 사본 |
| `segments` | `label`, `start`, `end`. 시간은 **에피소드 시작 기준 초** (소수점 3자리까지) |
| `approved` | `true` = 승인(검사 통과, 데이터셋에 기록됨), `false` = 초안 |
| `source` | `ai` = 일괄 초안이 만들고 아무도 저장하지 않음 (다시 만들기 대상), `human` = 사람이 저장함 |

JSON 을 직접 쓸 때:

- `approved: true` 인 에피소드만 사용하세요.
- 프레임 번호로 바꾸려면 `frame = round(start * fps)` 를 씁니다 (`fps` 는 `meta/info.json`).
- v3 데이터셋도 시간은 mp4 파일 기준이 아니라 **에피소드 기준**입니다.

```python
import json
ann = json.load(open("/data/rby1_pick_place/meta/subtask_annotations.json"))
approved = {int(k): v["segments"] for k, v in ann["episodes"].items() if v["approved"]}
```

### 13.4 여러 명이 함께 작업할 때

- 작업 파일은 데이터셋마다 하나이고, 도구는 동시 편집을 고려하지 않습니다. **같은 데이터셋을 동시에 두 명이 열지 마세요.** 나중에 저장한 쪽이 앞사람의 작업을 덮어쓸 수 있습니다.
- 나눠서 작업하려면 데이터셋 사본을 따로 쓰거나, 시간대를 나누어 한 명씩 작업하세요.
- 작업 전후로 작업 파일과 `data/` 를 백업해 두는 것을 권장합니다.

### 13.5 데이터셋을 원본으로 되돌리기

에피소드 몇 개만 취소할 때는 화면의 **Clear labels** ([10.2](#102-라벨-지우기-clear-labels)) 로 충분합니다. 데이터셋 전체를 이 도구를 쓰기 전 상태로 완전히 되돌리려면 백업 폴더를 씁니다.
도구는 `data/*.parquet` 와 `meta/info.json` 을 처음 고치기 직전에 원본을 `.subtask_label_backup/` 에 한 번만 복사하므로, 이 폴더의 파일이 곧 원본입니다.

```bash
pkill -f subtask_label_gui.py                 # 도구 먼저 종료
cd /data/rby1_pick_place                      # 내 데이터셋 경로
find .subtask_label_backup -type f            # 백업된 파일 목록 확인
cp -a .subtask_label_backup/. .               # 원본을 제자리에 덮어쓰기
mv meta/subtask_annotations.json ~/subtask_annotations.bak.json   # 초안·템플릿 작업 파일 치우기
mv .subtask_label_backup ~/subtask_label_backup.old               # 확인이 끝나면 삭제해도 됨
```

이렇게 하면 `language_persistent`/`language_events` 컬럼과 `info.json` 의 해당 항목까지 사라집니다. 라벨링을 시작한 뒤 다른 도구(예: `lerobot-annotate`)로 같은 파일을 고쳤다면 그 변경도 함께 되돌아가니 주의하세요.

---

## 14. 문제 해결

### 14.1 실행

**`OSError: [Errno 98] Address already in use`** (macOS 는 `Errno 48`)

이미 같은 포트에서 프로그램이 실행 중입니다 (이전 실행이 남아 있는 경우가 대부분).

```bash
lsof -i :7861                       # 무엇이 포트를 쓰는지 확인
pkill -f subtask_label_gui.py       # 이 도구의 이전 실행이라면 종료
python subtask_label_gui.py --dataset /data/rby1_pick_place --port 0   # 또는 빈 포트로 실행
```

**브라우저가 자동으로 열리지 않음**

터미널에 출력된 `http://127.0.0.1:7861/` 을 직접 브라우저에 붙여 넣으세요. 원격 서버라면 [4.2](#42-gpu-서버에서-실행하고-내-pc에서-보기) 의 SSH 터널을 쓰세요.

**`{"error": "Forbidden"}` 이 보임**

`127.0.0.1` 또는 `localhost` 이외의 주소(서버 IP, 호스트 이름)로 접속했습니다. 보안상 막혀 있으므로 SSH 터널을 쓰세요.

### 14.2 데이터셋

| 메시지 | 원인과 해결 |
|---|---|
| `No meta/info.json in …` | 경로가 데이터셋 최상위 폴더가 아님. `meta/` 가 들어 있는 폴더를 지정 |
| `No head/body camera video feature found …` | 비디오 카메라가 없거나 모두 이름에 wrist/hand 가 들어감 |
| `No episodes found in meta/.` | `meta/episodes/*.parquet` 또는 `meta/episodes.jsonl` 이 없음 |
| `pyarrow is required to read LeRobot v3 episode tables.` | `pip install pyarrow` (가상환경이 켜져 있는지 확인) |
| `FileNotFoundError: …mp4` | `info.json` 의 `video_path` 와 실제 영상 위치가 다름. 영상이 모두 복사되었는지 확인 |

### 14.3 영상

**`Browser cannot decode this video (codec?).`**

브라우저가 영상 코덱을 재생하지 못합니다. LeRobot 은 기본으로 AV1 을 쓰는 경우가 많습니다.

- 최신 Chrome/Edge 를 쓰세요 (AV1, H.264, VP9 지원). Firefox 나 오래된 Safari 는 AV1 을 못 틀 수 있습니다.
- Linux 의 Chromium 빌드 중 일부는 H.264 를 재생하지 못합니다. 이 경우 Google Chrome 을 쓰세요.
- 그래도 안 되면 원본은 두고, 사본 데이터셋의 영상을 H.264 로 변환해서 쓰세요:
  ```bash
  ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p -crf 18 out.mp4
  ```

**영상과 타임라인 시간이 어긋나 보임**

`meta/info.json` 의 `fps` 가 실제 영상과 다른지 확인하세요. v2.1 은 에피소드 길이를 `length / fps` 로 계산합니다.

### 14.4 AI 초안

| 증상 / 메시지 | 원인과 해결 |
|---|---|
| 상단 모델 상태가 `folder missing` | `models/<이름>/config.json` 이 없음. [3.3](#33-모델-폴더-준비) 참고 |
| 모델 목록이 `(no model found)` | `models/` 폴더가 없거나 비어 있음 |
| 첫 실행이 매우 느림 | 모델을 GPU 에 올리는 중. 정상이며 이후에는 빠름 |
| `CUDA out of memory` / `OutOfMemoryError` | 먼저 `--examples 1` 또는 `--examples 0` 으로 예시 수를 줄입니다. 그래도 부족하면 `--load-4bit` 또는 GPTQ 모델을 쓰고, GPU 를 쓰는 다른 프로세스를 확인 (`nvidia-smi`) |
| AI 초안이 예전보다 느림 | 승인된 에피소드를 예시로 함께 보기 때문입니다 ([12.4](#124-설정과-비용)). 속도가 중요하면 `--examples` 를 줄임 |
| `Unrecognized model` / `qwen3_vl` 관련 오류 | 설치된 `transformers` 가 Qwen3-VL 을 모름. `pip install -U transformers` 후 재시작 |
| `ImportError … gptqmodel` / `optimum` | GPTQ 모델에 필요. `pip install gptqmodel optimum` |
| `ImportError … bitsandbytes` | `--load-4bit` 에 필요. `pip install bitsandbytes` |
| `The model did not return JSON.` / `unreadable JSON` | 모델 응답 형식 오류. 한 번 더 시도하거나 다른 모델 선택 |
| `The model found no verifiable steps.` | 모델이 템플릿 단계를 찾지 못함. 직접 `K` 로 라벨링 |
| `No video frames could be read for this episode.` | 영상이 손상되었거나 `av` 가 코덱을 못 읽음 |
| `Wait for the batch draft to finish before switching models.` | 일괄 초안 중에는 모델 변경 불가. 멈춘 뒤 변경 |
| `A batch draft is already running.` | 이미 일괄 초안이 실행 중. 진행 표시를 확인 |

### 14.5 저장

| 메시지 | 원인과 해결 |
|---|---|
| `Fix the listed problems to accept.` | 검사 실패. [10.3](#103-검사-항목과-오류-메시지) 표대로 고친 뒤 다시 Accept |
| `Give the template a name and distinct, non-empty labels.` | 템플릿 이름 누락, 빈 줄만 있음, 또는 중복 라벨 |
| `PermissionError …` | 데이터셋 `meta/` 또는 `data/` 폴더에 쓰기 권한이 없음. 권한을 주거나 쓰기 가능한 사본을 사용 |
| `Data file for episode N not found` | `info.json` 의 `data_path` 와 실제 `data/` 위치가 다름. `data/` 가 모두 복사되었는지 확인 |

---

## 15. 자주 묻는 질문

**Q. 원본 데이터셋이 바뀌나요?**
영상은 바뀌지 않습니다. **Accept** 하면 `data/*.parquet` 에 `language_persistent` 컬럼이 추가되고 `meta/info.json` 에 그 컬럼이 등록됩니다 (LeRobot 공식 형식). 기존 컬럼과 값은 그대로이고, 원본은 처음 고칠 때 `.subtask_label_backup/` 에 복사됩니다. Save draft 만 할 때는 `meta/subtask_annotations.json` 만 바뀝니다.

**Q. 학습할 때 라벨을 어떻게 읽나요?**
LeRobot 의 `LeRobotDataset` 으로 열고 `language_persistent` 에서 `style="subtask"` 를 읽습니다. [13.1](#131-lerobot-공식-형식-language_persistent) 의 예제를 보세요.

**Q. 인터넷이 필요한가요?**
아니요. 설치와 모델 다운로드 때만 필요하고, 실행 중에는 외부와 통신하지 않습니다.

**Q. AI 모델을 다시 학습(fine-tuning)해야 하나요?**
아니요. 승인된 에피소드를 초안마다 예시로 보여 주는 방식이라 Accept 만 하면 바로 반영됩니다 ([12장](#12-승인할수록-똑똑해지는-원리)).

**Q. GPU 가 없어도 쓸 수 있나요?**
네. AI 초안 버튼만 쓰지 못할 뿐, 직접 라벨링·검사·승인·저장은 모두 됩니다 (`pyarrow`, `av` 만 필요).

**Q. 손목(wrist) 카메라는 왜 안 보이나요?**
의도된 설계입니다. 서브태스크 판단은 헤드 카메라로 합니다.

**Q. 경계 연결을 끄고 일부 구간을 비워 둘 수 있나요?**
아니요. 모든 순간이 어떤 서브태스크에 속해야 한다는 것이 팀 규칙이며, 검사에서도 빈틈은 오류입니다.

**Q. 실수로 Accept 했어요.**
에피소드를 열어 고친 뒤 **Save draft** 하면 다시 초안(주황)이 되고, 데이터셋에서도 그 에피소드의 서브태스크가 지워집니다. 라벨 자체를 없애려면 **Clear labels** 를 누르세요 ([10.2](#102-라벨-지우기-clear-labels)).

**Q. 라벨링을 전부 취소하고 원본으로 돌리고 싶어요.**
백업 폴더 `.subtask_label_backup/` 을 제자리에 복사하면 됩니다 ([13.5](#135-데이터셋을-원본으로-되돌리기)).

**Q. 한 템플릿 라벨을 같은 에피소드에서 두 번 쓰고 싶어요. (예: grasp → place → grasp → place)**
현재는 라벨마다 한 번만 허용합니다. `grasp_1`, `place_1`, `grasp_2`, `place_2` 처럼 템플릿에 따로 적어 주세요.
