"""Normal offline attack: one /attack request per image, no checkpoints."""
import argparse,base64,csv,io,json,mimetypes
from pathlib import Path
import requests
from PIL import Image

EXTENSIONS={'.png','.jpg','.jpeg','.webp','.bmp'}
FIELDS=['image','attack_method','attack_mode','requested_iterations','executed_iterations','best_iteration','clean_action','adv_action','target_action','attack_success','linf','l2','attack_total_seconds','flow_total_seconds','adv_path','error']

def build_parser():
    p=argparse.ArgumentParser(description='VLA-UAV normal offline attacks (no checkpoints)')
    p.add_argument('--image',help='Single image file')
    p.add_argument('--image-dir',help='Directory with images')
    p.add_argument('--recursive',action='store_true')
    p.add_argument('--prompt-file',required=True)
    p.add_argument('--server-url',default='http://127.0.0.1:8787/attack')
    p.add_argument('--output-dir',default='./normal_attack_results')
    p.add_argument('--attack',choices=('pgd','cw','square'),default='pgd')
    p.add_argument('--mode',choices=('targeted','untargeted'),default='untargeted')
    p.add_argument('--target-action',default='AUTO_OPPOSITE')
    p.add_argument('--iterations',type=int,required=True)
    p.add_argument('--epsilon',type=float,default=8/255)
    p.add_argument('--alpha',type=float,default=1/255)
    p.add_argument('--cw-c',type=float,default=5.0)
    p.add_argument('--cw-learning-rate',type=float,default=0.01)
    p.add_argument('--cw-confidence',type=float,default=0.0)
    p.add_argument('--cw-epsilon-cap',action='store_true')
    p.add_argument('--square-p-init',type=float,default=0.1)
    p.add_argument('--square-seed',type=int,default=48)
    p.add_argument('--early-stop',action='store_true',help='Opt in: stop after a verified success')
    p.add_argument('--timeout',type=float,default=1800)
    p.add_argument('--limit',type=int,default=0)
    return p

def run(args):
    if bool(args.image)==bool(args.image_dir):raise ValueError('Specify exactly one of --image and --image-dir')
    if args.iterations<1:raise ValueError('--iterations must be >= 1')
    prompt=Path(args.prompt_file).read_text(encoding='utf-8').strip()
    if not prompt:raise ValueError('Prompt is empty')
    if args.image: paths=[Path(args.image)]
    else:
        folder=Path(args.image_dir)
        paths=sorted(p for p in (folder.rglob('*') if args.recursive else folder.iterdir()) if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if args.limit>0:paths=paths[:args.limit]
    if not paths or any(not p.is_file() for p in paths):raise ValueError('No usable image files')
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    url=args.server_url.rstrip('/')
    if url.endswith('/action'):url=url[:-len('/action')]
    if url.endswith('/attack/checkpoints'):url=url[:-len('/checkpoints')]
    elif not url.endswith('/attack'):url+='/attack'
    params={'prompt':prompt,'attack_method':args.attack,'attack_mode':args.mode,
        'target_action':args.target_action,'iterations':str(args.iterations),
        'epsilon':str(args.epsilon),'alpha':str(args.alpha),
        'cw_c':str(args.cw_c),'cw_learning_rate':str(args.cw_learning_rate),
        'cw_confidence':str(args.cw_confidence),'cw_epsilon_cap':str(args.cw_epsilon_cap).lower(),
        'square_p_init':str(args.square_p_init),'square_seed':str(args.square_seed),
        'early_stop':str(args.early_stop).lower(),'return_adv_image':'true',
        'defense_method':'none','defense_config':'{}'}
    rows=[]
    with requests.Session() as session:
        for i,path in enumerate(paths,1):
            row={'image':str(path),'attack_method':args.attack,'attack_mode':args.mode,'requested_iterations':args.iterations,'error':''}
            try:
                with path.open('rb') as fh:
                    response=session.post(url,data=params,files={'image':(path.name,fh,mimetypes.guess_type(path.name)[0] or 'application/octet-stream')},timeout=(15,args.timeout))
                response.raise_for_status();result=response.json()
                payload=result.get('adv_image_png_base64')
                if not payload:raise RuntimeError('Server did not return adv_image_png_base64; check updated /attack endpoint')
                with Image.open(io.BytesIO(base64.b64decode(payload,validate=True))) as img:
                    img.load();adv=img.convert('RGB')
                dest=out/f'{i:05d}_{path.stem}'
                dest.mkdir(parents=True,exist_ok=True)
                adv_path=dest/'adv.png';adv.save(adv_path)
                (dest/'result.json').write_text(json.dumps({k:v for k,v in result.items() if k!='adv_image_png_base64'},ensure_ascii=False,indent=2),encoding='utf-8')
                for k in ('executed_iterations','best_iteration','clean_action','adv_action','target_action','attack_success','linf','l2','attack_total_seconds','flow_total_seconds'):
                    row[k]=result.get(k)
                row['adv_path']=str(adv_path)
                if not args.early_stop and int(row['executed_iterations'])!=args.iterations:
                    raise RuntimeError(f'Server executed {row["executed_iterations"]} steps, expected {args.iterations}')
                print(f'[{i}/{len(paths)}] {path.name}: {row["executed_iterations"]}/{args.iterations} steps; clean={row["clean_action"]}, adv={row["adv_action"]}, success={row["attack_success"]}',flush=True)
            except (requests.RequestException,ValueError,RuntimeError,KeyError) as e:
                row['error']=str(e);print(f'[{i}/{len(paths)}] ERROR {path.name}: {e}',flush=True)
            rows.append(row)
    with (out/'results.csv').open('w',newline='',encoding='utf-8-sig') as fh:
        writer=csv.DictWriter(fh,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
    return 1 if any(r['error'] for r in rows) else 0

if __name__=='__main__':
    raise SystemExit(run(build_parser().parse_args()))
