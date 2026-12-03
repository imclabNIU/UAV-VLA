# Environment Setup

本文件只說明目前 `main` 分支的基本環境建置與 container 啟動方式。Online / Offline 實驗操作請接續參考 `docs/experiment_framework.md`。

## 1. 部署方式

目前主要使用兩台設備：

```text
NVIDIA GB10
└── gemma service
    └── Gemma 3 / attack / defense

RTX 4090
└── gazebo service
    └── Gazebo / camera / client / controller
```

兩台設備都使用同一份 repository。

---

## 2. 取得 Repository

兩台設備分別執行：

```bash
git clone https://github.com/bodyisgood/vla-uav.git
cd vla-uav
```

若已經 clone：

```bash
cd vla-uav
git pull
```

確認 branch：

```bash
git branch --show-current
```

一般實驗使用：

```text
main
```

---

## 3. Build Docker Images

### GB10

在 repository root：

```bash
docker compose build gemma
```

目前 image 名稱：

```text
gemma3:dev
```

### RTX 4090

在 repository root：

```bash
docker compose build gazebo
```

目前 image 名稱：

```text
gazebo-harmonic
```

兩個 Dockerfile 都已安裝 `tmux`。

---

## 4. GB10：第一次使用 Gemma 前設定 Hugging Face

目前 `main` 預設載入的模型為：

```text
google/gemma-3-12b-it
```

Gemma 模型雖可從 Hugging Face 取得，但第一次下載前必須先完成 Hugging Face 帳號與模型存取權限設定。

### Step 1：建立 Hugging Face 帳號

如果還沒有 Hugging Face 帳號，先前往：

```text
https://huggingface.co/
```

完成註冊並登入。

### Step 2：接受 Gemma 使用條款

登入後開啟目前專案使用的模型頁面：

```text
https://huggingface.co/google/gemma-3-12b-it
```

依頁面指示閱讀並接受 Google 的 Gemma 使用條款。

若尚未接受條款，即使已有 Hugging Face token，也可能無法下載模型。

### Step 3：建立 Hugging Face Access Token

前往 Hugging Face Access Tokens：

```text
https://huggingface.co/settings/tokens
```

建立一組 User Access Token。

如果只需要下載模型，使用具有 read 權限的 token 即可。

請勿把 token 寫入：

```text
Git repository
README / docs
JSON config
shell script
```

也不要 commit 到 GitHub。

### Step 4：啟動 Gemma Container

在 GB10 repository root：

```bash
docker compose run --rm --service-ports gemma
```

進入 container 後執行：

```bash
hf auth login
```

依 CLI 提示選擇貼上 access token，然後貼上剛剛建立的 Hugging Face token。

驗證登入狀態：

```bash
hf auth whoami
```

如果能顯示自己的 Hugging Face username，即代表 authentication 正常。

### Step 5：Authentication 與 Model Cache 會保留

目前 `compose.yaml` 將：

```text
./gemma/hf_cache
```

mount 到 container 的：

```text
/root/.cache/huggingface
```

因此 Hugging Face authentication 與下載後的 model cache 會保留在 Host 的：

```text
gemma/hf_cache/
```

即使使用：

```bash
docker compose run --rm --service-ports gemma
```

刪除 container，下一次重新建立 container 時仍可使用原本的 Hugging Face cache 與登入資訊。

一般情況下，同一台 GB10 完成一次登入後，不需要每次重新輸入 token；除非 token 被撤銷、更換，或 `gemma/hf_cache/` 被刪除。

完成以上設定後，才進行下一節的 Gemma Server 啟動。

---

## 5. GB10：啟動 Gemma Container

若前一節已經進入 Gemma container，可以直接繼續下一節，不需要重新建立 container。

一般啟動方式是在 GB10 repository root 執行：

```bash
docker compose run --rm --service-ports gemma
```

`compose.yaml` 將 repository mount 到：

```text
/workspace/
```

Gemma container working directory：

```text
/workspace/
```

`--service-ports` 用來 publish `compose.yaml` 中設定的：

```text
8787:8787
```

因此 Online mode 從 RTX 4090 連線到 GB10 時請保留此參數。

---

## 6. GB10：啟動 Unified Model Server

進入 Gemma container 後執行：

```bash
python3 -m gemma.scripts.model_server
```

也可以使用目前的 quick-start script：

```bash
bash ./quick_start/start_gb10.sh
```

本專案文件中的 shell script 建議統一使用 `bash ./path/to/script.sh` 啟動，而不是直接使用 `./script.sh`。這樣不依賴檔案的 executable bit，可避免 repository、bind mount 或不同主機之間權限狀態不同時出現 `Permission denied`。

第一次執行時，如果本機 Hugging Face cache 中還沒有模型，程式會從 Hugging Face 下載 `google/gemma-3-12b-it`。下載時間依網路速度而定，完成後模型會保存在 `gemma/hf_cache/`。

Server 使用：

```text
0.0.0.0:8787
```

並提供：

```text
GET  /health
POST /action
POST /attack
POST /defense
```

在 GB10 另一個 terminal 測試：

```bash
curl http://localhost:8787/health
```

再從 RTX 4090 測試：

```bash
curl http://<GB10-IP>:8787/health
```

兩邊都能取得 response 後，再啟動 Online client。

---

## 7. 設定 GB10 Server IP

Online config 中的：

```json
"gemma": {
    "server_url": "http://<GB10-IP>:8787/action"
}
```

必須指向實際 GB10 IP。

目前相關 config 位於：

```text
gazebo/config/
```

例如：

```text
gazebo/config/task2_approach.json
gazebo/config/task2_approach_online_attack.json
```

若 GB10 IP 改變，請先更新 config 再執行實驗。

---

## 8. RTX 4090：啟動 Gazebo Container

Gazebo GUI 需要使用 host display。先確認：

```bash
echo $DISPLAY
```

若 Docker 無法連線到 X server，可在 host 執行：

```bash
xhost +local:docker
```

接著在 repository root 啟動：

```bash
docker compose run --rm gazebo
```

Gazebo container working directory：

```text
/workspace/gazebo
```

確認：

```bash
pwd
```

應顯示：

```text
/workspace/gazebo
```

---

## 9. 驗證 Gazebo

Container 中執行：

```bash
gz sim --version
```

以目前主要使用的 `task2_approach` 測試：

```bash
gz sim worlds/task2_approach.sdf
```

Gazebo GUI 開啟後按下 `Play`。

確認 camera topics：

```bash
gz topic -l | grep uav
```

應至少能看到：

```text
/uav/front_camera
/uav/down_camera
```

---

## 10. 在同一個 Gazebo Container 開其他 Terminal

Gazebo 執行後，先在 RTX 4090 host 找到 container：

```bash
docker ps
```

然後在新的 host terminal 進入同一個 container：

```bash
docker exec -it <gazebo-container-name> bash
```

Online closed-loop 所需的：

```text
dual_camera_subscriber.py
action_adapter.py
gemma_client.py
```

應在同一個 Gazebo container 內執行，不要為每支 script 建立新的 Gazebo container。

---

## 11. 驗證 Runtime Paths

Gazebo container：

```text
/workspace/gazebo
/workspace/data
```

Gemma container：

```text
/workspace/gemma
/workspace/attack
/workspace/defense
/workspace/experiment
/workspace/data
```

Online camera image：

```text
/workspace/data/live/front.png
/workspace/data/live/down.png
```

Online action file：

```text
/workspace/data/live/action.txt
```

---

## 12. 下一步

Clean closed-loop：

```text
docs/clean_closed_loop.md
```

Online attack / defense 與 Offline evaluation：

```text
docs/experiment_framework.md
```

Single-frame attack：

```text
docs/single_frame_attack.md
```
