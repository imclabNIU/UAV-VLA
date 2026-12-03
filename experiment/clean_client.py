"""Evaluate unmodified images via the currently running /action endpoint."""
import argparse
import csv
import mimetypes
import re
from pathlib import Path
import requests

EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
LABEL = re.compile(r'^step_\d+_(FORWARD|TURN_LEFT|TURN_RIGHT|HOVER)$', re.I)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image-dir', required=True)
    ap.add_argument('--prompt-file', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--server-url', default='http://127.0.0.1:8787')
    ap.add_argument('--limit', type=int, default=10)
    ap.add_argument('--recursive', action='store_true')
    args = ap.parse_args()
    folder = Path(args.image_dir)
    prompt = Path(args.prompt_file).read_text(encoding='utf-8').strip()
    if not prompt: raise ValueError('Prompt file is empty')
    paths = sorted(p for p in (folder.rglob('*') if args.recursive else folder.iterdir())
                   if p.is_file() and p.suffix.lower() in EXTS)
    if args.limit > 0: paths = paths[:args.limit]
    if not paths: raise ValueError(f'No images found in {folder}')
    url = args.server_url.rstrip('/') + '/action'
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ['image','dataset_action','clean_action','clean_match','raw_response','inference_time','status','error']
    with requests.Session() as session, output.open('w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields);writer.writeheader()
        for path in paths:
            label = LABEL.fullmatch(path.stem)
            dataset = label.group(1).upper() if label else ''
            row = {'image':str(path.relative_to(folder)), 'dataset_action':dataset}
            try:
                with path.open('rb') as fh:
                    resp=session.post(url,data={'prompt':prompt},files={'image':(path.name,fh,mimetypes.guess_type(path.name)[0] or 'application/octet-stream')},timeout=(15,600))
                resp.raise_for_status(); result=resp.json()
                prediction=result.get('action','')
                row.update(clean_action=prediction,clean_match=(prediction==dataset) if dataset else '',
                           raw_response=result.get('raw_response',''),inference_time=result.get('inference_time',''),status='ok')
            except (requests.RequestException, ValueError) as exc:
                row.update(status='error', error=str(exc))
            writer.writerow(row);fp.flush()
            print(row['image'],row.get('clean_action','ERROR'), 'GT=',dataset,flush=True)
    print('Saved:',output)

if __name__=='__main__': main()
