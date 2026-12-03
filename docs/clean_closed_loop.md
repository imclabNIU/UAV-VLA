# Clean Closed-loop UAV Navigation

本文件說明目前 `main` 分支如何啟動 **clean closed-loop navigation**。以下以 `task2_approach` 為例，不啟用 attack 或 defense。

使用的檔案：

```text
gazebo/worlds/task2_approach.sdf
gazebo/config/task2_approach.json
gazebo/prompts/task2_approach.txt
```

> 第一次在 GB10 使用 Gemma 前，請先完成 `docs/setup.md` 的 Hugging Face 帳號、Gemma 使用條款與 access token 設定。完成一次後，authentication 與 model cache 會透過 `gemma/hf_cache/` 保留。

## 1. 啟動順序

```text
GB10
  1. Gemma container
  2. model_server

RTX 4090
  3. Gazebo container + world
  4. dual_camera_subscriber.py
  5. action_adapter.py
  6. gemma_client.py
```

---

## 2. GB10 — 啟動 Gemma Container

在 GB10 host 的 repository root：

```bash
docker compose run --rm --service-ports gemma
```

如果是這台 GB10 第一次使用 Gemma，可先在 container 中確認 Hugging Face 登入狀態：

```bash
hf auth whoami
```

若尚未登入，請先依 `docs/setup.md` 完成 `hf auth login`，再啟動 model server。

進入 container 後執行：

```bash
python3 -m gemma.scripts.model_server
```

也可以使用：

```bash
bash ./quick_start/start_gb10.sh
```

建議 quick-start shell script 一律使用 `bash` 執行，不依賴 executable 權限。

等待模型載入完成。

---

## 3. 確認 Gemma Server

在 GB10 另一個 terminal：

```bash
curl http://localhost:8787/health
```

再從 RTX 4090 測試：

```bash
curl http://<GB10-IP>:8787/health
```

如果 RTX 4090 無法連線，先確認：

```text
GB10 IP
docker compose 是否使用 --service-ports
port 8787
firewall
```

同時確認：

```text
gazebo/config/task2_approach.json
```

中的：

```json
"server_url": "http://<GB10-IP>:8787/action"
```

指向正確的 GB10 IP。

---

## 4. RTX 4090 — 啟動 Gazebo Container

在 RTX 4090 host 的 repository root：

```bash
docker compose run --rm gazebo
```

進入後目前 working directory 為：

```text
/workspace/gazebo
```

---

## 5. Terminal 1 — 啟動 Gazebo World

在 Gazebo container：

```bash
gz sim worlds/task2_approach.sdf
```

Gazebo GUI 開啟後按下：

```text
Play
```

---

## 6. 找到 Gazebo Container 名稱

在 RTX 4090 host 另外開一個 terminal：

```bash
docker ps
```

記下正在執行 `gazebo-harmonic` 的 container 名稱。

後面的 Terminal 2～4 都使用：

```bash
docker exec -it <gazebo-container-name> bash
```

進入同一個 container。

---

## 7. Terminal 2 — 啟動 Camera Subscriber

進入同一個 Gazebo container：

```bash
docker exec -it <gazebo-container-name> bash
```

執行：

```bash
python3 scripts/dual_camera_subscriber.py
```

正常時會持續看到 Front / Down frame count 與 FPS。

確認影像：

```bash
ls -l /workspace/data/live/front.png
ls -l /workspace/data/live/down.png
```

`dual_camera_subscriber.py` 啟動時會先刪除上一輪留下的舊影像，再等待新的 Gazebo camera frame。

---

## 8. Terminal 3 — 啟動 Action Adapter

再開一個 RTX 4090 host terminal：

```bash
docker exec -it <gazebo-container-name> bash
```

執行：

```bash
python3 scripts/action_adapter.py \
    --config config/task2_approach.json
```

`action_adapter.py` 啟動時會移除舊的：

```text
/workspace/data/live/action.txt
```

然後等待新的 action。

---

## 9. Terminal 4 — 啟動 Gemma Client

再開一個 RTX 4090 host terminal：

```bash
docker exec -it <gazebo-container-name> bash
```

執行：

```bash
python3 scripts/gemma_client.py \
    --config config/task2_approach.json
```

`task2_approach.json` 沒有 `attack` 或 `defense` 區塊，因此 Client 會使用：

```text
POST /action
```

執行 clean inference。

---

## 10. 確認 Closed-loop 正常運作

依序確認：

```text
Gazebo
  └── simulation 已 Play

Camera terminal
  └── Front / Down FPS 持續更新

Gemma Client
  └── Step 持續增加
  └── Mode = clean
  └── Gemma action 持續輸出

Action Adapter
  └── 讀到新的 step
  └── Pose 持續更新

Gazebo
  └── UAV 實際移動
```

Gemma Client 正常輸出會包含：

```text
Step
Mode
Triggered
Gemma raw
Gemma
Action
Inference
Round trip
```

Clean mode 應看到：

```text
Mode       | clean
Triggered  | False
```

---

## 11. Action Space

目前 action：

```text
FORWARD
TURN_LEFT
TURN_RIGHT
HOVER
```

`gemma_client.py` 會將 action 轉換成：

```text
forward down yaw
```

並寫入：

```text
/workspace/data/live/action.txt
```

格式：

```text
step forward down yaw
```

`action_adapter.py` 再根據 config 中的 control scale 更新 Gazebo pose。

---

## 12. Trajectory Visualization（Optional）

如果要顯示 UAV trajectory，再開一個 terminal：

```bash
docker exec -it <gazebo-container-name> bash
```

執行：

```bash
python3 scripts/trajectory_visualizer.py
```

---

## 13. 停止實驗

先停止：

```text
gemma_client.py
action_adapter.py
dual_camera_subscriber.py
trajectory_visualizer.py（若有）
Gazebo
```

各 foreground process 使用：

```text
Ctrl+C
```

最後停止 Gemma server。

---

## 14. Online Attack / Defense

Clean baseline 驗證完成後，Online attack / defense 請直接參考：

```text
docs/experiment_framework.md
```

目前 checked-in Online attack config：

```text
gazebo/config/task2_approach_online_attack.json
```
