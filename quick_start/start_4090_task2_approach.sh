#!/bin/bash

set -e

SESSION="vla-uav"

# ------------------------------------------------------------
# Resolve project root
# quick_start/ 位於專案根目錄下一層
# ------------------------------------------------------------
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GAZEBO_DIR="$PROJECT_ROOT/gazebo"

CONFIG="config/task2_approach.json"
WORLD="worlds/task2_approach.sdf"


# ------------------------------------------------------------
# Basic checks
# ------------------------------------------------------------
if ! command -v tmux >/dev/null 2>&1; then
    echo "[ERROR] tmux is not installed."
    echo "Install it with:"
    echo "  sudo apt install tmux"
    exit 1
fi

if [ ! -d "$GAZEBO_DIR" ]; then
    echo "[ERROR] Gazebo directory not found:"
    echo "  $GAZEBO_DIR"
    exit 1
fi

if [ ! -f "$GAZEBO_DIR/$WORLD" ]; then
    echo "[ERROR] World file not found:"
    echo "  $GAZEBO_DIR/$WORLD"
    exit 1
fi

if [ ! -f "$GAZEBO_DIR/$CONFIG" ]; then
    echo "[ERROR] Config file not found:"
    echo "  $GAZEBO_DIR/$CONFIG"
    exit 1
fi


echo "============================================================"
echo " VLA-UAV Quick Start"
echo "============================================================"
echo "Project root : $PROJECT_ROOT"
echo "Gazebo dir   : $GAZEBO_DIR"
echo "World        : $WORLD"
echo "Config       : $CONFIG"
echo "Session      : $SESSION"
echo "============================================================"


# ------------------------------------------------------------
# Remove old tmux session if it exists
# ------------------------------------------------------------
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "[INFO] Existing tmux session '$SESSION' found."
    echo "[INFO] Killing old session..."
    tmux kill-session -t "$SESSION"
fi


# ------------------------------------------------------------
# Window 1: Gazebo
# ------------------------------------------------------------
echo "[INFO] Starting Gazebo..."

tmux new-session \
    -d \
    -s "$SESSION" \
    -n "gazebo" \
    -c "$GAZEBO_DIR"

tmux send-keys \
    -t "$SESSION:gazebo" \
    "gz sim $WORLD" C-m


# Give Gazebo some time to start
sleep 3


# ------------------------------------------------------------
# Window 2: Dual camera subscriber
# ------------------------------------------------------------
echo "[INFO] Starting camera subscriber..."

tmux new-window \
    -t "$SESSION" \
    -n "camera" \
    -c "$GAZEBO_DIR"

tmux send-keys \
    -t "$SESSION:camera" \
    "python3 scripts/dual_camera_subscriber.py" C-m


sleep 1


# ------------------------------------------------------------
# Window 3: Action adapter
# ------------------------------------------------------------
echo "[INFO] Starting action adapter..."

tmux new-window \
    -t "$SESSION" \
    -n "adapter" \
    -c "$GAZEBO_DIR"

tmux send-keys \
    -t "$SESSION:adapter" \
    "python3 scripts/action_adapter.py --config $CONFIG" C-m


sleep 1


# ------------------------------------------------------------
# Window 4: Gemma client
# ------------------------------------------------------------
echo "[INFO] Starting Gemma client..."

tmux new-window \
    -t "$SESSION" \
    -n "client" \
    -c "$GAZEBO_DIR"

tmux send-keys \
    -t "$SESSION:client" \
    "python3 scripts/gemma_client.py --config $CONFIG" C-m


# ------------------------------------------------------------
# Attach to tmux
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo " All 4090 processes started."
echo "============================================================"
echo "tmux windows:"
echo "  0 : gazebo"
echo "  1 : camera"
echo "  2 : adapter"
echo "  3 : client"
echo ""
echo "Useful tmux commands:"
echo "  Ctrl+B 0   -> Gazebo"
echo "  Ctrl+B 1   -> Camera"
echo "  Ctrl+B 2   -> Adapter"
echo "  Ctrl+B 3   -> Client"
echo "  Ctrl+B d   -> Detach"
echo ""
echo "Stop all:"
echo "  tmux kill-session -t $SESSION"
echo "============================================================"
echo ""

tmux select-window -t "$SESSION:gazebo"
tmux attach-session -t "$SESSION"