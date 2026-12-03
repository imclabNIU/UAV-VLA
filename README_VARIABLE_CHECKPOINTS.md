# VLA-UAV 可變迭代次數與 Checkpoint（2026-11-16）

在既有 Online/Offline 整合版上新增 CLI `--iterations` 與 `--checkpoints`。修改範圍為批次執行端、Checkpoint API 與四種攻擊方法的 Callback；原 `/attack` API、Online/Gazebo 流程與防禦演算法不變。

## 指令

```bash
cd /workspace
bash attack/run_all_checkpoint_attacks.sh --method pgd --auto-target --iterations 200 --checkpoints 20,50,100,200
```

只執行 C&W：

```bash
bash attack/run_all_checkpoint_attacks.sh --method cw --auto-target --iterations 200 --checkpoints 20,50,100,200
```

全部四種：

```bash
bash attack/run_all_checkpoint_attacks.sh --auto-target --iterations 200 --checkpoints 20,50,100,200
```

直接使用 Python Client：

```bash
python3 attack/attack_checkpoint_batch_client.py --config attack/configs/batch_pgd_untargeted.json --image-dir /workspace/data/attack-single_frame/approach-7-step --output-root /workspace/data/1110 --limit 10 --auto-target --iterations 200 --checkpoints 20,50,100,200
```

每種攻擊只執行一條 200 步軌跡，輸出至 `data/1110/pgd_targeted_searchv2/{20,50,100,200}/results.csv` 與 `images/00001/adv.png` 等檔案。四種攻擊均支援；C&W 和 Square 的 `loss_history.csv` 會記錄到各 Checkpoint。既有 Auto Target 規則不變。

## 預設與驗證

不指定參數時沿用設定檔的總迭代數，並預設 20/50/100（不超過總迭代數）；如果總迭代數不是預設記錄點，會自動納入最後一次迭代。例如 `--iterations 50` 預設記錄 20、50。可以以 `--checkpoints` 覆蓋。Checkpoint 必須為升冪、不重複、介於 1 和總迭代數之間，最多 30 個。

在執行前重新啟動已更新的 Gemma Model Server，因 `/attack/checkpoints` API 也有修改。請先備份原工作目錄再合併更新。若目標資料夾已有舊結果，執行會覆蓋相同 Checkpoint 的 `results.csv`。

### 注意

APGD 與 Square 的步長及方塊大小排程依總迭代數而定。200 次軌跡中的第 20 次結果，不等同獨立執行 20 次。Checkpoint 儲存的是截至該步的最佳候選，而不是保證成功的對抗影像。

本版未新增獨立的 `best_iteration/` 輸出資料夾，且沒有在 Gemma/Gazebo 真實 GPU 環境完成端到端測試。已完成 Python/Shell 語法檢查與模擬 HTTP 輸出測試。
