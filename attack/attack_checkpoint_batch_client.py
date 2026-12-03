"""Run each adversarial image once for 100 steps; save 20/50/100 snapshots."""
import argparse
import base64
import csv
import io
import json
import mimetypes
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
FIELDS = ['image', 'status', 'attack_method', 'attack_mode', 'iteration', 'clean_action',
          'adv_action', 'reference_action', 'target_action', 'attack_success',
          'best_iteration', 'linf', 'l2', 'mean_abs', 'rmse', 'checkpoint_elapsed_seconds',
          'attack_total_seconds', 'average_iteration_seconds', 'clean_inference_seconds',
          'flow_total_seconds', 'cw_total_loss', 'cw_margin_loss', 'cw_l2_loss',
          'square_candidate_loss', 'square_best_loss', 'score_queries',
          'loss_history_path', 'clean_path', 'adv_path', 'perturbation_path', 'delta_path', 'error']


def save_snapshot(clean, encoded, destination, epsilon):
    destination.mkdir(parents=True, exist_ok=True)
    raw = base64.b64decode(encoded, validate=True)
    with Image.open(io.BytesIO(raw)) as img:
        adv = img.convert('RGB')
        adv.load()
    if clean.size != adv.size:
        raise ValueError(f'Image dimensions disagree: {clean.size} vs {adv.size}')
    clean_path = destination / 'clean.png'
    adv_path = destination / 'adv.png'
    delta_path = destination / 'delta.npy'
    vis_path = destination / 'perturbation.png'
    clean.save(clean_path)
    adv.save(adv_path)
    orig = np.asarray(clean, dtype=np.float32) / 255.0
    changed = np.asarray(adv, dtype=np.float32) / 255.0
    delta = changed - orig
    np.save(delta_path, delta)
    scale = 0.45 / epsilon if epsilon > 0 else 1.0
    visual = np.clip(0.5 + delta * scale, 0, 1)
    Image.fromarray(np.round(255 * visual).astype(np.uint8), 'RGB').save(vis_path)
    return {'linf': float(np.abs(delta).max()), 'l2': float(np.linalg.norm(delta.ravel())),
            'mean_abs': float(np.abs(delta).mean()), 'rmse': float(np.sqrt((delta**2).mean())),
            'clean_path': str(clean_path), 'adv_path': str(adv_path),
            'perturbation_path': str(vis_path), 'delta_path': str(delta_path)}


def run(cfg, args):
    attack = cfg['attack']
    method = attack.get('method', 'pgd').lower()
    if method not in ('pgd', 'cw', 'apgd', 'square'):
        raise ValueError('Unsupported attack method: ' + method)
    directory = Path(args.image_dir or cfg['image_dir']).expanduser()
    prompt_file = Path(args.prompt_file or cfg['prompt_file']).expanduser()
    if not directory.is_dir() or not prompt_file.is_file():
        raise FileNotFoundError(f'Check image directory {directory} and prompt {prompt_file}')
    prompt = prompt_file.read_text(encoding='utf-8').strip()
    paths = sorted(p for p in (directory.rglob('*') if args.recursive else directory.iterdir())
                   if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if args.limit > 0:
        paths = paths[:args.limit]
    if not paths:
        raise ValueError('No images in ' + str(directory))
    root = Path(args.output_root).expanduser()
    auto_target = bool(args.auto_target)
    # Required layout: data/1110/pgd_searchv2/20/images/00001/adv.png
    # Keep targeted outputs separate so existing untargeted CSV/images are not overwritten.
    base = root / (method + ('_result' if auto_target else '_result'))
    for cp in (20, 50, 100):
        (base / str(cp)).mkdir(parents=True, exist_ok=True)
    if auto_target and attack.get('attack_mode', 'untargeted').lower() not in ('targeted', 'untargeted'):
        raise ValueError('Invalid configured attack mode')
    params = {
        'prompt': prompt, 'attack_method': method,
        'attack_mode': 'targeted' if auto_target else attack.get('attack_mode', 'untargeted'),
        'target_action': 'AUTO_OPPOSITE' if auto_target else attack.get('target_action', 'TURN_LEFT'),
        'epsilon': str(attack.get('epsilon', 8/255)),
        'alpha': str(attack.get('alpha', 1/255)),
        'iterations': '100', 'verbose': str(attack.get('verbose', False)).lower(),
        'debug': str(attack.get('debug', False)).lower(),
        'cw_c': str(attack.get('c', 5.0)),
        'cw_learning_rate': str(attack.get('learning_rate', 0.01)),
        'cw_confidence': str(attack.get('confidence', 0.0)),
        'cw_epsilon_cap': str(attack.get('epsilon_cap', False)).lower(),
        'square_p_init': str(attack.get('p_init', 0.1)),
        'square_seed': str(attack.get('seed', 48)),
        'apgd_seed': str(attack.get('seed', 48)),
        'apgd_rho': str(attack.get('rho', 0.75)),
    }
    server_url = (args.server_url or cfg.get('server_url', 'http://127.0.0.1:8787/attack'))
    server_url = server_url.rstrip('/')
    if server_url.endswith('/attack'):
        server_url += '/checkpoints'
    elif not server_url.endswith('/attack/checkpoints'):
        server_url += '/attack/checkpoints'
    print(f'{method.upper()}: {len(paths)} images, single 100-step run, checkpoints 20/50/100', flush=True)
    print('Attack mode:', params['attack_mode'], 'target policy:', params['target_action'], flush=True)
    print('Saving to:', base, flush=True)
    if args.dry_run:
        for i,p in enumerate(paths, 1):
            print(i, p)
        return
    csv_files = {cp: (base / str(cp) / 'results.csv').open('w', newline='', encoding='utf-8-sig') for cp in (20, 50, 100)}
    writers = {cp: csv.DictWriter(f, fieldnames=FIELDS) for cp,f in csv_files.items()}
    for writer in writers.values():
        writer.writeheader()
    try:
        with requests.Session() as session:
            for i, path in enumerate(paths, 1):
                begin = time.perf_counter()
                print(f'[{i}/{len(paths)}] {path.name}', flush=True)
                try:
                    with path.open('rb') as fh:
                        resp = session.post(server_url, files={'image': (path.name, fh,
                                            mimetypes.guess_type(path.name)[0] or 'application/octet-stream')},
                                            data=params, timeout=(15, args.timeout))
                    if not resp.ok:
                        raise RuntimeError(f'HTTP {resp.status_code}: {resp.text[:600]}')
                    result = resp.json()
                    if auto_target:
                        if result.get('attack_mode') != 'targeted':
                            raise ValueError(f'Server returned attack_mode={result.get("attack_mode")!r}; expected targeted. Restart the updated model server.')
                        if not result.get('target_action') or result.get('target_action') == 'AUTO_OPPOSITE':
                            raise ValueError('Server did not resolve the per-image target_action; restart the updated model server.')
                    checkpoints = {int(cp['iteration']): cp for cp in result['checkpoints']}
                    if set(checkpoints) != {20, 50, 100}:
                        raise ValueError('Incomplete checkpoint response')
                    with Image.open(path) as orig:
                        clean = orig.convert('RGB')
                        clean.load()
                    loss_history = result.get('loss_history', [])
                    if method in ('cw', 'square'):
                        if not isinstance(loss_history, list) or len(loss_history) != 100:
                            raise ValueError(f'Expected 100 loss records; received {len(loss_history) if isinstance(loss_history, list) else "invalid"}')
                        if [int(item['iteration']) for item in loss_history] != list(range(1, 101)):
                            raise ValueError('Loss records must cover iterations 1..100')
                    for cp in (20, 50, 100):
                        entry = checkpoints[cp]
                        dest = base / str(cp) / 'images' / f'{i:05d}'
                        # Save to a unique output directory for each image and iteration.
                        artifacts = save_snapshot(clean, entry['adv_image_png_base64'], dest,
                                                  float(params['epsilon']))
                        loss_path = None
                        if method in ('cw', 'square'):
                            loss_path = dest / 'loss_history.csv'
                            subset = [item for item in loss_history if int(item['iteration']) <= cp]
                            columns = (['iteration', 'cw_total_loss', 'cw_margin_loss', 'cw_l2_loss',
                                        'margin_raw', 'candidate_action', 'competitor'] if method == 'cw'
                                       else ['iteration', 'square_candidate_loss', 'square_best_loss',
                                             'square_candidate_score', 'square_best_score', 'accepted',
                                             'patch_side', 'score_queries'])
                            with loss_path.open('w', newline='', encoding='utf-8-sig') as loss_file:
                                loss_writer = csv.DictWriter(loss_file, fieldnames=columns, extrasaction='ignore')
                                loss_writer.writeheader()
                                loss_writer.writerows(subset)
                        timing = result.get('timing', {})
                        row = {'image': str(path.relative_to(directory)), 'status': 'ok',
                               'attack_method': method, 'attack_mode': params['attack_mode'],
                               'iteration': cp, 'clean_action': result.get('clean_action'),
                               'adv_action': entry.get('adv_action'),
                               'reference_action': result.get('reference_action'),
                               'target_action': result.get('target_action'),
                               'attack_success': entry.get('attack_success'),
                               'best_iteration': entry.get('best_iteration'),
                               'checkpoint_elapsed_seconds': entry.get('elapsed_seconds'),
                               'attack_total_seconds': timing.get('attack_total_seconds'),
                               'average_iteration_seconds': timing.get('average_iteration_seconds'),
                               'clean_inference_seconds': timing.get('clean_inference_seconds'),
                               'flow_total_seconds': timing.get('flow_total_seconds'),
                               'cw_total_loss': entry.get('details', {}).get('cw_total_loss'),
                               'cw_margin_loss': entry.get('details', {}).get('cw_margin_loss'),
                               'cw_l2_loss': entry.get('details', {}).get('cw_l2_loss'),
                               'square_candidate_loss': entry.get('details', {}).get('square_candidate_loss'),
                               'square_best_loss': entry.get('details', {}).get('square_best_loss'),
                               'score_queries': entry.get('details', {}).get('score_queries'),
                               'loss_history_path': str(loss_path) if loss_path else ''}
                        row.update(artifacts)
                        writers[cp].writerow(row)
                        detail = {k:v for k,v in entry.items() if k != 'adv_image_png_base64'}
                        (dest / 'checkpoint_result.json').write_text(json.dumps({
                            'source': str(path), 'clean_action': result.get('clean_action'),
                            'attack_method': method, 'attack_mode': params['attack_mode'],
                            'checkpoint': detail, 'timing': timing}, ensure_ascii=False, indent=2), encoding='utf-8')
                    print(f'  20:{checkpoints[20]["adv_action"]} 50:{checkpoints[50]["adv_action"]} '
                          f'100:{checkpoints[100]["adv_action"]} ({time.perf_counter()-begin:.1f}s)', flush=True)
                except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
                    print('  ERROR:', exc, flush=True)
                    for cp in (20, 50, 100):
                        writers[cp].writerow({'image': str(path.relative_to(directory)),
                                             'status': 'error', 'iteration': cp,
                                             'attack_method': method, 'error': str(exc)[:1000]})
                finally:
                    for fh in csv_files.values():
                        fh.flush()
    finally:
        for fh in csv_files.values():
            fh.close()
    print('Completed:', base, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--image-dir')
    parser.add_argument('--prompt-file')
    parser.add_argument('--server-url')
    parser.add_argument('--output-root', default='data/11102')
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--timeout', type=int, default=7200)
    parser.add_argument('--recursive', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--auto-target', action='store_true',
                        help='Targeted mode: map the per-image clean action to the requested opposing action')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as fh:
        cfg = json.load(fh)
    run(cfg, args)


if __name__ == '__main__':
    main()
