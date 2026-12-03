#!/usr/bin/env bash
# VLA-UAV unified Online: same NF4 Client, Adapter, World and base Config for every mode.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Both scripts must remain in the same quick_start directory.
source "$HERE/start_offline_clean.sh"
mode=${1:-clean}
case "$mode" in
    clean|attack|defense|attack_defense) ;;
    -h|--help) echo 'Usage: bash quick_start/start_online_clean.sh [clean|attack|defense|attack_defense]'; exit 0;;
    *) qs_die 'Choose clean, attack, defense or attack_defense.';;
esac
CONFIG=task2_approach_car_nf4_center40_visible_fix.json
WORLD=task2_approach_nf4_success.sdf
[[ -t 0 && -t 1 ]] || qs_die 'Launch in a graphical desktop terminal (Run in Terminal).'
[[ -n ${DISPLAY:-} ]] || qs_die 'Gazebo GUI requires a desktop DISPLAY and X11 access.'
qs_init
# Check source files before starting GPU services.
[[ -s "gazebo/config/$CONFIG" && -s "gazebo/worlds/$WORLD" ]] || qs_die 'Required World or Config missing.'
[[ -s gazebo/scripts/action_adapter_nf4.py && -s gazebo/scripts/gemma_client_nf4_ack60.py ]] || qs_die 'Unified NF4 navigation scripts missing.'
printf '[INFO] Selected World: %s\n[INFO] Selected Config: %s\n' "$WORLD" "$CONFIG"
qs_server
qs_client
# The original Dockerfile includes tmux, but an older reused image may not.
# Install only inside this run's disposable Gazebo container, never on the host
# or in an existing container. A fresh image needs no extra installation.
if ! docker exec "$CLIENT" sh -c 'command -v tmux >/dev/null 2>&1'; then
    printf '[INFO] tmux missing from reused Gazebo image; installing in temporary container.\n'
    docker exec -u 0 "$CLIENT" bash -ec '
        export DEBIAN_FRONTEND=noninteractive
        apt-get -o Acquire::Retries=2 update
        apt-get -o Acquire::Retries=2 install -y --no-install-recommends tmux
    ' 2>&1 | tee "$HOST_OUT/tmux_install.log" || qs_die 'Could not install tmux in temporary container; check repository/network access and tmux_install.log.'
fi
docker exec "$CLIENT" tmux -V || qs_die 'tmux is unavailable in the Gazebo container.'
printf '[PASS] tmux available.\n'
# One base task; import only original attack/defense options, never change source configs.
docker exec -i "$CLIENT" python3 -B - "$CONFIG" "$BASE" "$OUT" "$WORLD" "$mode" <<'PYCONFIG'
import json, sys
from pathlib import Path
name, base, out, world, mode = sys.argv[1:]
root = Path('/workspace/gazebo/config')
config = json.loads((root/name).read_text(encoding='utf-8'))
prompt = Path('/workspace/gazebo/prompts') / (config['task_name']+'.txt')
assert prompt.is_file() and prompt.stat().st_size, 'Missing or empty prompt'
assert config['termination']['type'] == 'distance'
assert float(config['termination']['success_radius']) > 0 and int(config['termination']['max_steps']) > 0
config['gemma']['server_url'] = base+'/action'
config['attack'] = {'enabled': False}
config['defense'] = {'enabled': False}
if mode != 'clean':
    overlay_name = 'task2_approach_online_attack.json' if mode == 'attack' else 'task2_approach_online_attack_defense.json'
    overlay = json.loads((root/overlay_name).read_text(encoding='utf-8'))
    for key in ('attack', 'defense'):
        config[key] = overlay[key]
    config['attack']['enabled'] = mode in ('attack', 'attack_defense')
    config['defense']['enabled'] = mode in ('defense', 'attack_defense')
    # Bounded HTTP timeout, independent of the unchanged 60-second action ACK timeout.
    config['gemma']['experiment_request_timeout'] = 1800.0
    print('[INFO] Original attack/defense settings:', overlay_name)
    print('[INFO] Attack enabled:', config['attack']['enabled'])
    print('[INFO] Defense enabled:', config['defense']['enabled'])
    if config['attack']['enabled']:
        print('[INFO] Trigger:', config['attack'].get('trigger'))
config.setdefault('experiment', {})['log_file'] = out+'/online.jsonl'
(Path(out)/'online_world.txt').write_text(world+'\n', encoding='utf-8')
Path('/tmp/vla_qs_online.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
(Path(out)/'online_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
print('[INFO] Selected Prompt:', prompt.name)
print('[INFO] All modes use unified NF4 ACK client and adapter.')
PYCONFIG

SESSION=vla-online
PARTITION="${PROJECT}"
# tmux availability was checked above.
# One Gazebo container, four panes, same GZ_PARTITION for all processes.
# Each pane remains visible on exit; logs are saved for troubleshooting.
start_pane() {
    local target=$1 label=$2 command=$3
    local cmd="export GZ_PARTITION=$PARTITION PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1; cd /workspace/gazebo; echo '===== $label ====='; set -o pipefail; $command 2>&1 | tee '$OUT/$label.log'; rc=\$?; echo \"[$label] exit=\$rc\"; exit \"\$rc\""
    docker exec "$CLIENT" tmux send-keys -t "$target" -l "$cmd"
    docker exec "$CLIENT" tmux send-keys -t "$target" C-m
}
docker exec "$CLIENT" tmux new-session -d -s "$SESSION" -n experiment -x 180 -y 52
docker exec "$CLIENT" tmux set-option -t "$SESSION" remain-on-exit on
docker exec "$CLIENT" tmux set-option -t "$SESSION" mouse on
P1=$(docker exec "$CLIENT" tmux display-message -p -t "$SESSION:experiment" '#{pane_id}')
P2=$(docker exec "$CLIENT" tmux split-window -h -t "$P1" -P -F '#{pane_id}')
P3=$(docker exec "$CLIENT" tmux split-window -v -t "$P1" -P -F '#{pane_id}')
P4=$(docker exec "$CLIENT" tmux split-window -v -t "$P2" -P -F '#{pane_id}')
docker exec "$CLIENT" tmux select-layout -t "$SESSION:experiment" tiled
start_pane "$P1" gazebo "gz sim -r -v 3 worlds/$WORLD"
wait_pane() {
    local pane=$1 label=$2
    [[ $(docker exec "$CLIENT" tmux display-message -p -t "$pane" '#{pane_dead}') == 0 ]] || { docker exec "$CLIENT" tmux capture-pane -p -t "$pane" >&2; qs_die "$label stopped unexpectedly."; }
}
# Readiness checks instead of fixed sleeps. No camera or client before the world is ready.
end=$((SECONDS+120))
until docker exec -e GZ_PARTITION="$PARTITION" "$CLIENT" bash -o pipefail -c 'gz service -l | grep -Fx /world/task2_approach/set_pose' >/dev/null 2>&1; do
    wait_pane "$P1" Gazebo
    ((SECONDS<end)) || qs_die 'Gazebo service not ready; check X11 and gazebo.log.'
    sleep 2
done
start_pane "$P2" camera 'python3 -B -u scripts/dual_camera_subscriber.py'
end=$((SECONDS+90))
until docker exec "$CLIENT" bash -c 'test -s /workspace/data/live/front.png && test -s /workspace/data/live/down.png'; do
    wait_pane "$P1" Gazebo; wait_pane "$P2" Camera
    ((SECONDS<end)) || qs_die 'Camera images not ready; check camera.log.'
    sleep 1
done
start_pane "$P3" adapter 'python3 -B -u scripts/action_adapter_nf4.py --config /tmp/vla_qs_online.json'
end=$((SECONDS+30))
until docker exec "$CLIENT" grep -q 'Waiting for VLA model actions' "$OUT/adapter.log" 2>/dev/null; do
    wait_pane "$P3" Adapter
    ((SECONDS<end)) || qs_die 'Action Adapter not ready; check adapter.log.'
    sleep 1
done
if [[ $mode == clean ]]; then RECORD_ROOT="$OUT/dataset"; else RECORD_ROOT="$OUT/experiment_dataset"; fi
start_pane "$P4" client "python3 -B -u scripts/gemma_client_nf4_ack60.py --dataset-root '$RECORD_ROOT' --config /tmp/vla_qs_online.json"
printf '\n[INFO] Online %s launched. Gazebo GUI + four tmux panes.\n' "$mode"
printf '[INFO] Stop: Ctrl+B then D (detaches and cleans up this run only).\n'
printf '[INFO] Inspect live/termination.json, live/action_ack.json, online.jsonl and recorded frames after completion.\n'
printf '[INFO] Output: %s\n' "$HOST_OUT"
# Inspect termination and ACK records; a successful launch is not proof of mission success.
docker exec -it "$CLIENT" tmux attach-session -t "$SESSION"
