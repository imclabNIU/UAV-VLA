# Online / Offline Experiment Guide

本文件是目前 `main` 分支的主要實驗操作入口。

- **Online mode**：Gazebo closed-loop 實驗，由 RTX 4090 即時取得 camera frame，再向 GB10 的 model server 發送 request。
- **Offline mode**：直接在 GB10 對已儲存的 dataset 執行 clean / attack / defense evaluation，不啟動 Gazebo。

> **第一次在 GB10 使用 Gemma 前**，必須先完成 `docs/setup.md` 中的 Hugging Face 設定：建立 Hugging Face 帳號、接受 `google/gemma-3-12b-it` 使用條款、建立 access token，並在 Gemma container 內執行 `hf auth login`。完成一次後，authentication 與 model cache 會透過 `gemma/hf_cache/` 保留。

本文件中的 quick-start shell script 統一建議使用：

```bash
bash ./quick_start/<script>.sh
```

這樣不依賴檔案本身的 executable bit，可避免不同主機、Git checkout 或 Docker bind mount 後因權限不一致而出現 `Permission denied`。

---

# A. Online Mode

以下以目前 repository 已存在的：

```text
gazebo/worlds/task2_approach.sdf
gazebo/config/task2_approach_online_attack.json
```

為例。

目前這個 config 的預設行為是：

```text
Attack  : enabled
Method  : PGD
Target  : TURN_LEFT
Trigger : single_step, step 3
Defense : disabled
```

## A1. 確認 GB10 IP

先檢查：

```text
gazebo/config/task2_approach_online_attack.json
```

其中：

```json
"gemma": {
    "server_url": "http://<GB10-IP>:8787/action"
}
```

請確認 `<GB10-IP>` 為目前實際可連線的 GB10 IP。

---

## A2. GB10 — 啟動 Gemma Container

在 GB10 host repository root：

```bash
docker compose run --rm --service-ports gemma
```

如果是第一次使用這台 GB10，先確認 Hugging Face authentication：

```bash
hf auth whoami
```

若尚未登入，請先依 `docs/setup.md` 執行 `hf auth login` 並完成 Gemma 模型存取權限設定。

進入 container 後執行：

```bash
python3 -m gemma.scripts.model_server
```

或使用 quick-start script：

```bash
bash ./quick_start/start_gb10.sh
```

等待模型載入完成。

---

## A3. GB10 — 確認 Server

另開 GB10 terminal：

```bash
curl http://localhost:8787/health
```

再從 RTX 4090 測試：

```bash
curl http://<GB10-IP>:8787/health
```

兩邊都成功後再繼續。

---

## A4. RTX 4090 — 啟動 Gazebo Container

在 RTX 4090 host repository root：

```bash
docker compose run --rm gazebo
```

進入 container 後，working directory 為：

```text
/workspace/gazebo
```

---

## A5. RTX 4090 Terminal 1 — 啟動 World

在 Gazebo container：

```bash
gz sim worlds/task2_approach.sdf
```

GUI 開啟後按下：

```text
Play
```

---

## A6. 找到 Gazebo Container

在 RTX 4090 host 開新 terminal：

```bash
docker ps
```

找到正在執行 `gazebo-harmonic` 的 container 名稱。

後續 terminal 都用：

```bash
docker exec -it <gazebo-container-name> bash
```

進入同一個 container。

---

## A7. RTX 4090 Terminal 2 — Camera Subscriber

```bash
docker exec -it <gazebo-container-name> bash
```

執行：

```bash
python3 scripts/dual_camera_subscriber.py
```

確認持續出現 Front / Down FPS。

再確認：

```bash
ls -l /workspace/data/live/front.png
```

---

## A8. RTX 4090 Terminal 3 — Action Adapter

```bash
docker exec -it <gazebo-container-name> bash
```

執行：

```bash
python3 scripts/action_adapter.py \
    --config config/task2_approach_online_attack.json
```

---

## A9. RTX 4090 Terminal 4 — Online Client

```bash
docker exec -it <gazebo-container-name> bash
```

執行：

```bash
python3 scripts/gemma_client.py \
    --config config/task2_approach_online_attack.json
```

目前預設 config 在 step 3 觸發 targeted PGD。

正常情況下，非攻擊 step 會看到：

```text
Mode       | clean
Triggered  | False
```

攻擊 step 會看到：

```text
Mode       | attack
Triggered  | True
```

---

## A10. Online Log

目前 config 設定：

```text
/workspace/data/online_results/task2_approach_online_attack.jsonl
```

確認：

```bash
ls -l /workspace/data/online_results/
```

查看內容：

```bash
tail -f /workspace/data/online_results/task2_approach_online_attack.jsonl
```

每個 record 會包含 step、mode、attack trigger、predicted action、control values 與 timing。

---

## A11. 切換 Clean / Attack / Defense

### Clean

直接使用目前存在的 clean config：

```text
gazebo/config/task2_approach.json
```

Action Adapter：

```bash
python3 scripts/action_adapter.py \
    --config config/task2_approach.json
```

Gemma Client：

```bash
python3 scripts/gemma_client.py \
    --config config/task2_approach.json
```

### Attack

使用：

```text
gazebo/config/task2_approach_online_attack.json
```

其中：

```json
"attack": {
    "enabled": true
}
```

### Defense / Attack + Defense

目前 `main` 沒有另外 checked-in 的 `task2_approach_online_attack_defense.json`。

若要測試 defense，請先複製目前存在的 online config：

```bash
cp config/task2_approach_online_attack.json \
   config/task2_approach_online_custom.json
```

只啟用 defense：

```json
"attack": {
    "enabled": false
},
"defense": {
    "enabled": true,
    "method": "v2"
}
```

Attack + Defense：

```json
"attack": {
    "enabled": true
},
"defense": {
    "enabled": true,
    "method": "v2"
}
```

之後 Action Adapter 與 Gemma Client 都使用同一份 custom config：

```bash
python3 scripts/action_adapter.py \
    --config config/task2_approach_online_custom.json
```

```bash
python3 scripts/gemma_client.py \
    --config config/task2_approach_online_custom.json
```

---

## A12. Online Attack Trigger Modes

目前支援：

```text
single_step
selected_steps
range
every_n_steps
all_steps
random
```

例如單一步驟：

```json
"trigger": {
    "mode": "single_step",
    "step": 3
}
```

多個指定 step：

```json
"trigger": {
    "mode": "selected_steps",
    "steps": [3, 5, 8]
}
```

區間：

```json
"trigger": {
    "mode": "range",
    "start_step": 3,
    "end_step": 6
}
```

每 N 步：

```json
"trigger": {
    "mode": "every_n_steps",
    "n": 5,
    "start_step": 1
}
```

---

# B. Offline Mode

Offline mode 只需要 GB10。

不需要啟動：

```text
Gazebo
Camera Subscriber
Action Adapter
Gemma HTTP Server
```

`experiment/offline_runner.py` 會直接載入 Gemma runtime。

因此第一次在新 GB10 環境執行 Offline mode 時，也必須先完成 `docs/setup.md` 的 Hugging Face authentication；Offline mode 雖然不啟動 HTTP server，但仍需要從 Hugging Face 取得 Gemma model。

目前建議依序執行：

```text
1. clean_baseline
2. attack_generate
3. defense_eval
```

---

## B1. GB10 — 啟動 Gemma Container

在 GB10 host repository root：

```bash
docker compose run --rm gemma
```

第一次使用時可先確認：

```bash
hf auth whoami
```

若尚未登入，先完成：

```bash
hf auth login
```

再執行後續 Offline workflow。

進入 container 後確認：

```bash
pwd
```

應為：

```text
/workspace
```

---

## B2. 確認 Offline Dataset

目前 `offline_clean_baseline.json` 與 `offline_attack_generate.json` 使用：

```text
/workspace/data/attack-single_frame/approach-7-step
```

確認資料存在：

```bash
ls -l /workspace/data/attack-single_frame/approach-7-step
```

目前檔名格式為：

```text
step_00001_FORWARD.png
step_00002_FORWARD.png
...
```

---

## B3. Step 1 — Clean Baseline

執行：

```bash
python3 -m experiment.offline_runner \
    --config experiment/configs/offline_clean_baseline.json
```

輸出目錄：

```text
/workspace/data/experiment_results/offline_clean_baseline
```

確認：

```bash
ls -l /workspace/data/experiment_results/offline_clean_baseline
```

---

## B4. Step 2 — Generate Adversarial Images

執行：

```bash
python3 -m experiment.offline_runner \
    --config experiment/configs/offline_attack_generate.json
```

目前 adversarial images 會寫到：

```text
/workspace/data/experiment_datasets/task2_approach/episode_001/attacks/pgd_turn_left_eps8
```

確認：

```bash
ls -l \
/workspace/data/experiment_datasets/task2_approach/episode_001/attacks/pgd_turn_left_eps8
```

`attack_generate` 會保留與 clean image 相同的 filename，供下一步 defense evaluation 配對。

---

## B5. Step 3 — Defense Evaluation

執行：

```bash
python3 -m experiment.offline_runner \
    --config experiment/configs/offline_defense_eval.json
```

目前 config 使用：

```text
Defense method : v2
Target action  : TURN_LEFT
```

輸出目錄：

```text
/workspace/data/experiment_results/offline_defense_eval
```

確認：

```bash
ls -l /workspace/data/experiment_results/offline_defense_eval
```

---

## B6. Offline Output

每個 workflow 會輸出：

```text
CSV
JSON
```

Runner 結束時會直接印出：

```text
Workflow
Samples
CSV path
JSON path
Summary
```

如果只想重跑其中一個 workflow，可以直接使用對應 config，不必啟動 Online server。

---

# C. 常用 Config 對照

| Purpose | Config |
|---|---|
| Clean online | `gazebo/config/task2_approach.json` |
| Online targeted PGD | `gazebo/config/task2_approach_online_attack.json` |
| Offline clean baseline | `experiment/configs/offline_clean_baseline.json` |
| Offline attack generation | `experiment/configs/offline_attack_generate.json` |
| Offline defense evaluation | `experiment/configs/offline_defense_eval.json` |

目前 `main` **沒有** `gazebo/config/task2_approach_online_attack_defense.json`；不要在 command 中引用該檔案，除非先自行建立。
