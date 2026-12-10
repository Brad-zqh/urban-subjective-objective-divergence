"""Unchanged source aggregation on the newly replayed video8 explanation arrays."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from types import SimpleNamespace
import sys, os, json, hashlib
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MKL_THREADING_LAYER='SEQUENTIAL', TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'))
root = Path(__file__).resolve().parent
group = root.parent

def save(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
v = SimpleNamespace(BASE=group / 'environment8_recovered_20261126', G=group, OUT=Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs/video8_alignment_20261208')), sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(), save=save)
source = v.BASE / 'postprocess/aggregate/aggregate8.py'
text = source.read_text(encoding='utf8')
changes = {"proto['model']=='MM'": "proto['model']=='MM_VIDEO8'", "proto['health_model_refits']": "proto['new_health_fits']", "proto['held_outcome_access']": "proto['held_outcomes_opened']", "master['held_targets_opened']": "master['held_outcomes_opened']", "MODEL/'runs'/case/'MM/COMPLETE.json'": "MODEL/'runs'/case/'MM_VIDEO8/COMPLETE.json'", 'B8 recovered eight-domain frozen middle MM': 'Video8 aligned eight-domain frozen middle MM'}
for (old, new) in changes.items():
    assert old in text, old
    text = text.replace(old, new)
namespace = {'__file__': str(source), '__name__': 'video8_aggregation_implementation'}
exec(compile(text, str(source), 'exec'), namespace)
here = v.OUT / 'postprocess/aggregate'
here.mkdir(parents=True, exist_ok=True)
namespace.update(HERE=here, R=v.BASE, BASE=v.G, SYNC=v.OUT / 'postprocess', INF=v.OUT / 'postprocess/inference', MODEL=v.OUT, MEAS=v.BASE / 'inputs', CFG=v.OUT / 'FROZEN_MATCHED_VIDEO8.json')
v.save(here / 'ADAPTER.json', dict(source=str(source), source_sha256=v.sha(source), adapter_sha256=v.sha(__file__), metadata_and_model_folder_only=True, health_Y_read=False))
namespace['main']()
