"""Check source package completeness before launching Gemma."""
from importlib.util import find_spec
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
required_local = ['defense/runner.py', 'experiment/dataset.py', 'experiment/evaluation.py',
                  'gazebo/prompts/task2_approach.txt']
missing = [p for p in required_local if not (root / p).exists()]
for rel in required_local:
    print(('MISSING' if rel in missing else 'OK') + ': ' + rel)
for name in ('torch', 'transformers', 'fastapi', 'requests', 'PIL', 'numpy'):
    print(('OK' if find_spec(name) else 'MISSING') + ': Python package ' + name)
for p in sorted((root / 'attack/configs').glob('*.json')):
    try:
        json.loads(p.read_text(encoding='utf-8'))
    except Exception as exc:
        print('INVALID CONFIG', p, exc)
        missing.append(str(p))
if missing:
    print('This archive is a PARTIAL source package. Restore the listed modules from your full original project.')
    raise SystemExit(1)
print('Static preflight passed (not a GPU runtime test).')
