# VLA-UAV Architecture

本文件只描述目前 `main` 分支實際使用的系統架構與資料流。

## 1. 雙機部署

```text
RTX 4090                                      NVIDIA GB10

Gazebo Harmonic                              Gemma 3-12B
     │                                            ▲
     ▼                                            │
UAV cameras                                      │
     │                                            │
     ▼                                            │
dual_camera_subscriber.py                        │
     │                                            │
     ▼                                            │
/workspace/data/live/front.png                    │
     │                                            │
     ▼                                            │
gemma_client.py ───────── HTTP :8787 ─────► model_server.py
     ▲                                  /action /attack /defense
     │                                            │
     │                                            ▼
     └────────────── action result ◄──────── Gemma runtime
     │
     ▼
/workspace/data/live/action.txt
     │
     ▼
action_adapter.py
     │
     ▼
Gazebo /world/<world_name>/set_pose
     │
     ▼
Next camera frame
```

目前分工：

| Device | Main responsibility |
|---|---|
| RTX 4090 | Gazebo、camera subscriber、online client、action adapter |
| NVIDIA GB10 | Gemma model、clean inference、PGD attack、defense inference |

---

## 2. Unified Model Server

目前主要 server 為：

```text
gemma/scripts/model_server.py
```

啟動方式：

```bash
python3 -m gemma.scripts.model_server
```

同一個 Gemma runtime 提供三個主要 endpoint：

```text
GET  /health
POST /action
POST /attack
POST /defense
```

用途：

| Endpoint | Use |
|---|---|
| `/action` | Clean inference |
| `/attack` | Targeted PGD，並回傳 clean / adversarial 結果；可同時套用 defense |
| `/defense` | 對輸入影像執行 defense 後推論 |

`gemma/scripts/gemma_server.py` 與 `attack/attack_server.py` 仍保留作為 compatibility launcher，但目前文件與新流程統一使用 `gemma.scripts.model_server`。

---

## 3. Online Mode

Online mode 的 orchestration 入口為：

```text
gazebo/scripts/gemma_client.py
```

Client 每一步讀取：

```text
/workspace/data/live/front.png
```

並根據 config 決定 request path：

```text
attack disabled + defense disabled
        └── /action

attack not triggered + defense enabled
        └── /defense

attack triggered + defense disabled
        └── /attack → adv_action

attack triggered + defense enabled
        └── /attack → adv_defense_action
```

目前 checked-in online config：

```text
gazebo/config/task2_approach_online_attack.json
```

其中 attack trigger 由：

```text
experiment/triggers.py
```

控制，支援：

```text
single_step
selected_steps
range
every_n_steps
all_steps
random
```

Online 每一步最後都會寫入：

```text
/workspace/data/live/action.txt
```

由 `action_adapter.py` 轉換成 Gazebo pose update。

若 config 有設定：

```json
"experiment": {
    "log_file": "/workspace/data/online_results/....jsonl"
}
```

則 `gemma_client.py` 會同步寫入 online JSONL log。

---

## 4. Clean Closed-loop

Clean closed-loop 使用不含 `attack` / `defense` 區塊的 config，例如：

```text
gazebo/config/task2_approach.json
```

資料流：

```text
Gazebo
  ↓
Camera
  ↓
front.png
  ↓
gemma_client.py
  ↓
/action
  ↓
Gemma 3
  ↓
FORWARD / TURN_LEFT / TURN_RIGHT / HOVER
  ↓
action.txt
  ↓
action_adapter.py
  ↓
Gazebo
```

目前離散 action space：

```text
FORWARD
TURN_LEFT
TURN_RIGHT
HOVER
```

---

## 5. Offline Mode

Offline mode 不需要 Gazebo，也不需要啟動 HTTP model server。

入口：

```text
experiment/offline_runner.py
```

執行方式：

```bash
python3 -m experiment.offline_runner --config <CONFIG>
```

Offline runner 會直接建立：

```text
core/model_runtime.py
```

並載入 Gemma model。

目前三個 workflow：

```text
clean_baseline
attack_generate
defense_eval
```

對應 config：

```text
experiment/configs/offline_clean_baseline.json
experiment/configs/offline_attack_generate.json
experiment/configs/offline_defense_eval.json
```

資料流：

```text
Saved dataset
     │
     ▼
offline_runner.py
     │
     ├── clean_baseline
     ├── attack_generate ──► saved adversarial images
     └── defense_eval    ──► clean/adv defense comparison
     │
     ▼
CSV + JSON results
```

---

## 6. Attack and Defense Modules

主要 attack implementation：

```text
attack/runner.py
attack/methods/pgd.py
```

主要 defense implementation：

```text
defense/runner.py
defense/methods/preprocessing.py
defense/methods/feature_fusion.py
```

目前 `defense/runner.py` 支援：

```text
none
jpeg
bit_depth
gaussian_blur
v2
```

其中 `v2` 為 multi-view feature fusion defense。

---

## 7. Runtime Data

Online runtime data：

```text
/workspace/data/live/
├── front.png
├── down.png
└── action.txt
```

Camera subscriber：

```text
/uav/front_camera ──► front.png
/uav/down_camera  ──► down.png
```

Action adapter 讀取：

```text
action.txt
```

格式：

```text
step forward down yaw
```

---

## 8. Current Core Files

```text
core/model_runtime.py
    └── shared Gemma model lifetime and inference

gemma/scripts/model_server.py
    └── unified /health /action /attack /defense API

gazebo/scripts/gemma_client.py
    └── online experiment client

gazebo/scripts/dual_camera_subscriber.py
    └── Gazebo camera → PNG

gazebo/scripts/action_adapter.py
    └── action.txt → Gazebo pose update

attack/runner.py
attack/methods/pgd.py
    └── adversarial attack

defense/runner.py
defense/methods/*
    └── defense

experiment/offline_runner.py
experiment/dataset.py
experiment/evaluation.py
experiment/triggers.py
    └── online/offline experiment framework
```

---

## 9. Related Documentation

環境建置：

```text
docs/setup.md
```

Clean closed-loop：

```text
docs/clean_closed_loop.md
```

Online / Offline 操作：

```text
docs/experiment_framework.md
```

Single-frame attack：

```text
docs/single_frame_attack.md
```
