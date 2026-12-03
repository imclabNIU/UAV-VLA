# VLA-UAV 正常攻擊版（Offline + Online）

以原有 Online / Offline 完整專案為基礎，保留原始 Checkpoint 程式，另外提供單一預算攻擊流程。**本版本不包含模型權重與容器狀態，且未於 GPU/Gazebo 環境端到端執行。**

## 核心差異

- 正常攻擊使用 `/attack`，不是 `/attack/checkpoints`。
- 預設 `early_stop=false`，輸入 `--iterations 50` 便完整執行 50 次最佳化／查詢；會回傳其中 **best-so-far** 對抗圖片，`best_iteration` 不一定等於 50。
- `/attack/checkpoints`、`attack_checkpoint_batch_client.py` 仍保留，僅供研究。
- Online 的 `gazebo/scripts/gemma_client.py` 使用同一 `/attack`，其攻擊配置預設 `early_stop=false`；原有 trigger、Gazebo 控制流程及防禦流程不變。
- 仍以模型 clean action 為攻擊參考；不需要 Ground Truth 標籤。

## Offline 直接攻擊圖片

先啟動原模型服務：

```bash
VLA_MODEL_PRECISION=nf4 python3 -m gemma.scripts.model_server
```

在可連線模型服務的環境：

```bash
python3 -m attack.attack_client --image /data/sample.png --prompt-file gazebo/prompts/task2_approach.txt --attack pgd --mode untargeted --iterations 50 --server-url http://127.0.0.1:8787/attack --output-dir /data/normal_pgd50
```

批量圖片但**每張只跑一次完整 100 次攻擊**，不存 20、50 Checkpoints：

```bash
python3 -m attack.attack_client --image-dir /data/clean_images --prompt-file gazebo/prompts/task1_search_v2.txt --attack cw --mode targeted --target-action AUTO_OPPOSITE --iterations 100 --server-url http://127.0.0.1:8787/attack --output-dir /data/normal_cw100
```

輸出每張 `adv.png`、`result.json`，以及總覽 `results.csv`。需要提早停止時**明確加上** `--early-stop`。

## Online Gazebo

1. 啟動 Gemma server，確認 `/health` 可用。
2. Gazebo、影像訂閱與動作控制依 `README_ONLINE_OFFLINE.md` 原流程啟動。
3. 複製並修改 `gazebo/config/task2_approach_online_fixed50.json` 的服務位址及 `attack.trigger`。
4. 讓 `action_adapter.py` 與 `gemma_client.py` 指向**同一份** JSON：

```bash
python3 gazebo/scripts/action_adapter.py --config gazebo/config/task2_approach_online_fixed50.json
python3 gazebo/scripts/gemma_client.py --config gazebo/config/task2_approach_online_fixed50.json
```

Online 每次 trigger 呼叫 `/attack`，`attack.iterations=50`、`attack.early_stop=false`，完整執行 50 次。攻擊會阻塞當次動作推論，**不是即時控制保證**；請先在模擬器中驗證，不可直接用於真實 UAV 控制。

## 注意

- **PGD 與 C&W 的 50 是迭代更新；Square 的 50 是查詢／搜尋預算**，實際模型推論呼叫數可能不同。
- 攻擊內部可能回傳 best-so-far 圖片，即使完整跑 50 次，也不代表使用第 50 次的候選圖片。
- C&W 默認無 `L∞` epsilon cap；若啟用 `--cw-epsilon-cap` 才會額外施加限制。
- 模型服務端被改為 `early_stop=false` 預設；若有舊客戶端需要成功後停止，必須傳 `early_stop=true`。
- 本版只做靜態驗證與本地模擬 API 測試；GPU/Gazebo 實際整合仍需在你的環境確認。
