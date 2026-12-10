"""Metadata-only adaptation of the native explanation aggregation for global video8."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from types import SimpleNamespace
import os, time, json, hashlib
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'))
root = Path(__file__).resolve().parent
group = root.parent
original = group / 'environment8_recovered_20261126'
out = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs/video8_global_reference_20261208'))
source = original / 'postprocess/aggregate/aggregate8.py'
while not (out / 'postprocess/inference/ALL_EXPLANATIONS_COMPLETE.json').exists():
    time.sleep(15)
text = source.read_text(encoding='utf8')
for (old, new) in {"proto['model']=='MM'": "proto['model']=='MM_VIDEO8_GLOBAL'", "proto['health_model_refits']": "proto['new_health_fits']", "proto['held_outcome_access']": "proto['held_outcomes_opened']", "master['held_targets_opened']": "master['held_outcomes_opened']", 'B8 recovered eight-domain frozen middle MM': 'Video8 global-reference sensitivity MM'}.items():
    assert old in text
    text = text.replace(old, new)
ns = {'__file__': str(source), '__name__': 'global_video8_aggregation'}
exec(compile(text, str(source), 'exec'), ns)
here = out / 'postprocess/aggregate'
here.mkdir(parents=True, exist_ok=True)
ns.update(HERE=here, R=original, BASE=group, SYNC=out / 'postprocess', INF=out / 'postprocess/inference', MODEL=out, MEAS=original / 'inputs', CFG=out / 'FROZEN_GLOBAL_VIDEO8.json')
ns['main']()
