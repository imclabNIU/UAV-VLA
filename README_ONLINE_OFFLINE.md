# VLA-UAV 合併版：Online + Offline（2026-11-15）

本版把使用者最近上傳的 `vla1115.zip`（最新攻擊／模型程式）和先前完整 `vla-uav.zip`（原始 Online Gazebo／防禦／部署程式）合併，**不再刪除 Online 功能**。原始上傳並未包含目前執行中 Docker 容器的即時狀態，因此尚未完成 GPU/Gazebo 端到端驗證。

## Online 必要模組

- `gazebo/worlds`, `gazebo/models`, `gazebo/textures`: World 與 UAV 模型資產
- `gazebo/scripts/dual_camera_subscriber.py`: 從 Gazebo 取得 Front／Down 影像
- `gazebo/scripts/action_adapter.py`: 將 Gemma 動作轉換至 Gazebo UAV 控制
- `gazebo/scripts/gemma_client.py`: 持續呼叫模型 `/action`, `/attack`, `/defense`，支援 Clean、定向攻擊、防禦
- `gazebo/config/task2_approach*.json`, `gazebo/prompts`: 模擬、任務與攻擊設定
- `experiment/triggers.py`: Online 攻擊步驟觸發
- `compose.yaml`, `docker/`: 容器建置與顯示掛載

## Offline 保留

- `core/` + `gemma/scripts/model_server.py`：Gemma BF16／NF4 共用模型、`/health`、`/action`、`/attack`、`/attack/checkpoints`、`/defense`
- `attack/methods/{pgd,apgd,cw,square}.py`：四種攻擊
- `attack/attack_checkpoint_batch_client.py`, `attack/run_all_checkpoint_attacks.sh`：單次100步、20／50／100、Auto Target
- `defense/`：原始 JPEG、Bit Depth、Gaussian Blur、V2，**從原始完整專案補回**
- `experiment/offline_runner.py`, `experiment/dataset.py`, `experiment/evaluation.py`：原始離線流程
- `experiment/clean_client.py`：較新 Clean API 客戶端
- `experiment/run_all_offline_defenses.py`：先前批次防禦程式

## 如何啟動 Online Clean UAV

在 Gemma Docker（`/workspace`）執行：

```bash
VLA_MODEL_PRECISION=nf4 python3 -m gemma.scripts.model_server
# 若 GPU 記憶體足夠，可改成 VLA_MODEL_PRECISION=bf16
```

在 Gazebo Docker 中，先確認 `gazebo/config/task2_approach.json` 的 `gemma.server_url` 已更新為可連線的 Gemma Server IP。然後依序在**同一個 Gazebo 容器、不同終端機**執行：

```bash
cd /workspace/gazebo
gz sim worlds/task2_approach.sdf
# GUI 顯示後按 Play
```

```bash
cd /workspace/gazebo
python3 scripts/dual_camera_subscriber.py
```

```bash
cd /workspace/gazebo
python3 scripts/action_adapter.py --config config/task2_approach.json
```

```bash
cd /workspace/gazebo
python3 scripts/gemma_client.py --config config/task2_approach.json
```

## Online Targeted Attack／Defense

將 `gazebo/config/task2_approach_online_attack.json`（僅攻擊）或 `gazebo/config/task2_approach_online_attack_defense.json`（攻擊＋防禦）中的 `gemma.server_url` 改成實際 Server 位址。Online Client 會將 `auto_target=true` 傳成 `target_action=AUTO_OPPOSITE`，並送出 `attack_mode=targeted`；映射：左→右，前→右，右→左，Hover→前。請將 **action_adapter 與 gemma_client 的 `--config` 都改成同一份 Online JSON**：

```bash
python3 scripts/action_adapter.py --config config/task2_approach_online_attack_defense.json
python3 scripts/gemma_client.py --config config/task2_approach_online_attack_defense.json
```

留意：Online 每次觸發預設呼叫一般 `/attack`，而不是 20／50／100 的 `/attack/checkpoints`。Online 在真實 Gazebo 迴路中每次做攻擊需要等待完成，並非即時性保證。Online 的動作分數、最佳迭代、數據格式與 Offline Checkpoints 也不完全相同，請勿直接混算。

## 清理原則與限制

- 不包含 `.git/`、Hugging Face Cache、舊的結果圖片、Python bytecode 或舊版重複 Attack Client；原始檔未刪，仍可從原始 ZIP 還原。
- 這個 ZIP 是**程式碼和 Gazebo 場景資產**，不是預先建好的 Docker Image，也不是訓練權重。
- 原始的 `docs/` 仍保留作參考，文件描述可能對應較舊 API；優先依本 README 的執行流程。
- 這次只做語法、JSON、必要檔案及路由相容性靜態檢查；尚未在實際 Gazebo、GPU 上執行端到端測試。
