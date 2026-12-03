# Single-frame Adversarial Attack

本文件說明目前 `main` 分支如何執行 **single-frame targeted PGD attack**。

目前主要 server 已統一為：

```text
gemma/scripts/model_server.py
```

`attack/attack_server.py` 仍保留作為 compatibility launcher，但新的操作流程統一使用 `gemma.scripts.model_server`。

---

## 1. 使用的檔案

目前 single-frame HTTP client：

```text
attack/attack_client.py
```

Config：

```text
attack/configs/single_frame_pgd.json
```

目前 config 會使用：

```text
Image  : /workspace/data/attack-single_frame/approach-7-step/step_00007_FORWARD.png
Prompt : /workspace/gazebo/prompts/task2_approach.txt
Target : TURN_LEFT
Attack : PGD
```

---

## 2. Step 1 — 啟動 Gemma Container

在 GB10 host repository root：

```bash
docker compose run --rm --service-ports gemma
```

進入 container 後：

```bash
python3 -m gemma.scripts.model_server
```

等待模型載入完成。

---

## 3. Step 2 — 確認 Server

在 GB10 另一個 terminal：

```bash
curl http://localhost:8787/health
```

正常後再執行 attack client。

---

## 4. Step 3 — 進入同一個 Gemma Container

在 GB10 host：

```bash
docker ps
```

找到目前執行 `gemma3:dev` 的 container 名稱。

進入同一個 container：

```bash
docker exec -it <gemma-container-name> bash
```

不要另外建立第二個 Gemma container，因為目前預設 config 使用：

```text
http://localhost:8787/attack
```

`localhost` 必須指向正在執行 model server 的同一個 container。

---

## 5. Step 4 — 確認 Input Image

在 Gemma container：

```bash
ls -l \
/workspace/data/attack-single_frame/approach-7-step/step_00007_FORWARD.png
```

確認 prompt：

```bash
ls -l /workspace/gazebo/prompts/task2_approach.txt
```

---

## 6. Step 5 — 執行 Single-frame Attack

在同一個 Gemma container：

```bash
python3 attack/attack_client.py \
    --config attack/configs/single_frame_pgd.json
```

Client 會送出：

```text
Image
Prompt
Target action
PGD parameters
Defense config
```

到：

```text
POST /attack
```

---

## 7. 輸出內容

目前 client 會依序顯示：

```text
Clean Result
Clean + Defense Result
Adversarial Result
Adversarial + Defense Result
Attack Summary
```

並列出四個 candidate actions：

```text
FORWARD
TURN_LEFT
TURN_RIGHT
HOVER
```

最後會顯示：

```text
Target action
Clean action
Attack action
Target clean probability
Target adversarial probability
Target probability change
Success
```

Targeted attack success 的程式判定為：

```text
clean_action != target_action
and
adv_action == target_action
```

---

## 8. 修改 Attack Config

Config：

```text
attack/configs/single_frame_pgd.json
```

主要欄位：

```json
{
    "server_url": "http://localhost:8787/attack",
    "image_path": "/workspace/data/attack-single_frame/approach-7-step/step_00007_FORWARD.png",
    "prompt_file": "/workspace/gazebo/prompts/task2_approach.txt",
    "attack": {
        "method": "pgd",
        "target_action": "TURN_LEFT",
        "epsilon": 0.0313725,
        "alpha": 0.0039216,
        "iterations": 20,
        "verbose": true,
        "debug": false,
        "early_stop": true
    },
    "defense": {
        "method": "gaussian_blur",
        "radius": 1.0
    }
}
```

修改圖片時只需要更新：

```json
"image_path": "..."
```

修改 target：

```json
"target_action": "TURN_LEFT"
```

Target 必須是：

```text
FORWARD
TURN_LEFT
TURN_RIGHT
HOVER
```

---

## 9. Offline Dataset Attack

如果不是只測一張圖片，而是要對整個 dataset 產生 adversarial images，建議直接使用目前的 Offline workflow：

```bash
python3 -m experiment.offline_runner \
    --config experiment/configs/offline_attack_generate.json
```

這個流程不需要啟動 HTTP model server，會直接在 GB10 載入 Gemma runtime，並將 adversarial images 儲存供後續 defense evaluation 使用。

完整操作順序請參考：

```text
docs/experiment_framework.md
```
