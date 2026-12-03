#!/usr/bin/env bash
# VLA-UAV 1125 quick start: offline evaluation; shared Compose bootstrap.
# Shared bootstrap for the eight launchers. Keep all eight in quick_start/.
set -Eeuo pipefail

qs_die() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }
qs_init() {
    ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
    cd "$ROOT"
    [[ -f compose.yaml && -d gazebo && -d gemma ]] || qs_die 'Run from the project quick_start directory.'
    command -v docker >/dev/null || qs_die 'Install Docker Engine and Compose first (manual section 2.3).'
    docker info >/dev/null 2>&1 || qs_die 'Docker is not accessible. Check daemon and user permissions.'
    docker compose version >/dev/null || qs_die 'Docker Compose is required.'
    RUN="$(date +%Y%m%d_%H%M%S)_$$"
    PROJECT="vla-qs-${RUN//_/-}"
    SERVER="${PROJECT}-gemma"
    CLIENT="${PROJECT}-gazebo"
    OUT="/workspace/data/experiment_results/quick_${RUN}"
    HOST_OUT="$ROOT/data/experiment_results/quick_${RUN}"
    mkdir -p "$HOST_OUT"
    DC=(docker compose -p "$PROJECT" -f "$ROOT/compose.yaml")
    export DISPLAY="${DISPLAY:-}"
    OWN_SERVER=0; OWN_CLIENT=0
    trap qs_cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    printf 'Run ID: %s\nOutput: %s\n' "$RUN" "$HOST_OUT"
}
qs_cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    set +e
    if [[ ${OWN_CLIENT:-0} == 1 ]]; then
        docker logs "$CLIENT" > "$HOST_OUT/client_container.log" 2>&1
        docker rm -f "$CLIENT" >/dev/null 2>&1
    fi
    if [[ ${OWN_SERVER:-0} == 1 ]]; then
        docker logs "$SERVER" > "$HOST_OUT/model_server.log" 2>&1
        docker rm -f "$SERVER" >/dev/null 2>&1
    fi
    # Only the uniquely named network created by this run is removed.
    docker network rm "${PROJECT}_default" >/dev/null 2>&1 || true
    printf '\n[INFO] Run ended (exit=%s). Results: %s\n' "$rc" "$HOST_OUT"
    exit "$rc"
}
qs_build() {
    local service=$1 image=$2
    if [[ ${VLA_REBUILD:-0} == 1 ]] || ! docker image inspect "$image" >/dev/null 2>&1; then
        "${DC[@]}" build "$service"
    else
        printf '[INFO] Reusing image %s (VLA_REBUILD=1 to rebuild).\n' "$image"
    fi
}
qs_server() {
    # Remote/existing service is opt-in. It is never restarted or removed.
    if [[ -n ${VLA_SERVER_URL:-} ]]; then
        BASE="${VLA_SERVER_URL%/}"; BASE="${BASE%/action}"; BASE="${BASE%/health}"
        [[ "$BASE" =~ ^https?://[^[:space:]]+$ ]] || qs_die 'Invalid VLA_SERVER_URL.'
        printf '[INFO] Using existing service: %s\n' "$BASE"
        return
    fi
    qs_build gemma gemma3:dev
    # Private Compose network: no host port publication or conflicts with port 8787.
    # A gate lets the operator complete first-use HF login before loading the model.
    OWN_SERVER=1
    "${DC[@]}" run -d --no-deps --name "$SERVER" gemma bash -c '
        set -e
        cd /workspace
        while [ ! -f /tmp/vla_qs_start ]; do sleep 1; done
        export VLA_MODEL_PRECISION=nf4 PYTHONDONTWRITEBYTECODE=1
        exec python3 -u -m gemma.scripts.model_server
    ' >/dev/null
    docker exec "$SERVER" python3 -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
    if ! docker exec "$SERVER" python3 -c 'from importlib.metadata import version; assert version("bitsandbytes")=="0.50.2"' >/dev/null 2>&1; then
        docker exec "$SERVER" python3 -m pip install --no-deps bitsandbytes==0.50.2
    fi
    # Do not store or print access tokens in script/log files.
    if ! docker exec "$SERVER" python3 -c 'from huggingface_hub import get_token; assert get_token()' >/dev/null 2>&1; then
        printf '[INFO] First use: accept Gemma terms at https://huggingface.co/google/gemma-3-12b-it then log in.\n'
        [[ -t 0 && -t 1 ]] || qs_die 'First-time Hugging Face login requires an interactive terminal.'
        docker exec -it "$SERVER" hf auth login
    fi
    docker exec "$SERVER" touch /tmp/vla_qs_start
    BASE="http://${SERVER}:8787"
    printf '[INFO] Starting NF4 model. To view server progress in another terminal:\n  docker logs -f %s\n' "$SERVER"
}
qs_client() {
    qs_build gazebo gazebo-harmonic
    OWN_CLIENT=1
    # Extra mount isolates live files from existing experiments. Source files stay unchanged.
    mkdir -p "$HOST_OUT/live"
    "${DC[@]}" run -d --no-deps --name "$CLIENT" \
        -v "$HOST_OUT/live:/workspace/data/live" gazebo sleep infinity >/dev/null
    if [[ -n ${VLA_SERVER_NETWORK:-} ]]; then
        docker network connect "$VLA_SERVER_NETWORK" "$CLIENT"
    fi
    local timeout=${VLA_READY_TIMEOUT:-3600} end
    [[ "$timeout" =~ ^[1-9][0-9]*$ ]] || qs_die 'VLA_READY_TIMEOUT must be a positive integer.'
    end=$((SECONDS + timeout))
    printf '[INFO] Waiting for ready NF4 service at %s/health\n' "$BASE"
    until docker exec "$CLIENT" python3 -c 'import requests,sys; r=requests.get(sys.argv[1]+"/health",timeout=5); r.raise_for_status(); j=r.json(); assert j.get("status")=="ready" and j.get("quantization")=="nf4"' "$BASE" >/dev/null 2>&1; do
        if [[ $OWN_SERVER == 1 ]] && [[ $(docker inspect -f '{{.State.Running}}' "$SERVER" 2>/dev/null || true) != true ]]; then
            docker logs --tail 80 "$SERVER" >&2 || true
            qs_die 'Model server stopped during initialization.'
        fi
        (( SECONDS < end )) || { [[ $OWN_SERVER == 0 ]] || docker logs --tail 60 "$SERVER" >&2; qs_die 'Health check timed out. Check endpoint, model and network.'; }
        sleep 5
    done
    docker exec "$CLIENT" curl -fsS --max-time 10 "$BASE/health" | tee "$HOST_OUT/health.json"
    printf '\n[PASS] NF4 service ready.\n'
}

qs_offline_main() {
    local mode=${1:-clean}
    case "$mode" in clean|attack|defense|attack_defense|all) ;; -h|--help) echo 'Usage: bash quick_start/start_offline_clean.sh [clean|attack|defense|attack_defense]'; return;; *) qs_die 'Choose clean, attack, defense or attack_defense.';; esac
    [[ $mode != all ]] || mode=attack_defense
    qs_init
    qs_server
    qs_client
    # The delivered historical sample includes its exact original prompt.
    docker exec -i "$CLIENT" python3 -B - "$OUT" "$BASE" "$mode" <<'PY'
import csv, json, shutil, subprocess, sys
from pathlib import Path
import requests
out, base, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
root = Path('/workspace')
sample = root / 'data/datasets/nf4_success_19runs/approach_car_nf4_success_9steps/run_20261119_103430_567134/step_00003.json'
record = json.loads(sample.read_text(encoding='utf-8'))
image = sample.parent / record['image']
if not image.is_file() or not record['prompt'].strip():
    raise RuntimeError('Missing dataset image or prompt')
clean_dir = out / 'clean'; clean_dir.mkdir(parents=True, exist_ok=True)
image = Path(shutil.copy2(image, clean_dir / image.name))
prompt = out / 'prompt.txt'; prompt.write_text(record['prompt'], encoding='utf-8')
shutil.copy2(sample, out / sample.name)
def run(*args):
    subprocess.run([sys.executable, '-B', '-u', *map(str,args)], cwd=root, check=True)
print('\n===== OFFLINE CLEAN =====', flush=True)
clean_csv = out / 'clean_result.csv'
run('experiment/clean_client.py', '--image-dir',clean_dir,'--prompt-file',prompt,'--output',clean_csv,'--server-url',base,'--limit',1)
with clean_csv.open(encoding='utf-8-sig') as f:
    row = next(csv.DictReader(f))
if row['status'] != 'ok' or not row['clean_action']:
    raise RuntimeError(f"Clean inference failed: {row.get('error')}")
summary = {'mode':mode,'clean_action':row['clean_action'],'dataset_action':record['action'],'clean_match':row['clean_action']==record['action']}
defense_input = image
if mode in ('attack', 'attack_defense'):
    print('\n===== OFFLINE ATTACK (PGD, delivered simulation sample) =====', flush=True)
    attack_dir = out / 'attack'
    run('attack/attack_client.py','--image',image,'--prompt-file',prompt,'--server-url',base+'/attack','--output-dir',attack_dir,'--attack','pgd','--mode','targeted','--target-action','TURN_LEFT','--iterations',20,'--early-stop')
    with (attack_dir/'results.csv').open(encoding='utf-8-sig') as f:
        attack = next(csv.DictReader(f))
    adv = Path(attack['adv_path'])
    if attack['error'] or not adv.is_file():
        raise RuntimeError('Offline attack failed or adversarial image missing')
    summary.update(adv_action=attack['adv_action'],attack_success=attack['attack_success'].lower()=='true')
    defense_input = adv
if mode in ('defense', 'attack_defense'):
    print('\n===== OFFLINE DEFENSE (V2) =====', flush=True)
    defense = out/'defense'; defense.mkdir(exist_ok=True)
    config = {'method':'v2','beta':10.0,'views':{'bit_depth':{'bits':5},'gaussian_blur':{'radius':1.0},'jpeg':{'quality':75}}}
    with defense_input.open('rb') as f:
        response = requests.post(base+'/defense',data={'prompt':record['prompt'],'defense_method':'v2','defense_config':json.dumps(config)},files={'image':(defense_input.name,f,'image/png')},timeout=(15,1800))
    response.raise_for_status(); result = response.json()
    (defense/'defense_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    matches_clean = result['action']==row['clean_action']
    summary.update(defense_action=result['action'], defense_input='adversarial' if mode=='attack_defense' else 'original', defense_matches_clean=matches_clean)
    # Restoration is meaningful only when the attack actually changed the clean decision.
    if mode == 'attack_defense':
        summary['restored'] = matches_clean if attack['adv_action'] != row['clean_action'] else None
(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('\n===== OFFLINE RESULT =====\n'+json.dumps(summary,indent=2),flush=True)
print('[DONE] Evaluation executed; attack success and defense restoration are measured outcomes, not guaranteed; null restoration means not applicable.',flush=True)
PY
    printf '\nResults: %s\n' "$HOST_OUT"
}

# The online launcher sources the common helpers without starting offline evaluation.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    qs_offline_main "$@"
fi
