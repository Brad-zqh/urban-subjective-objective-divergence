"""Same29-feature quadrature attributions on the new video8 model states."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from types import SimpleNamespace
import os, json, time
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), MKL_THREADING_LAYER='SEQUENTIAL', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
import numpy as np, pandas as pd, torch
import run_video8 as v

def main():
    source = v.BASE / 'author_revision_20261127/compute_numeric_ig.py'
    text = source.read_text(encoding='utf8')
    old = "folder=R/'benchmark/runs'/spec['case']/'MM';m=read(folder/'COMPLETE.json')"
    assert text.count(old) == 1
    text = text.replace(old, "folder=VIDEO8_RUN/'runs'/spec['case']/'MM_VIDEO8';m=read(folder/'COMPLETE.json')").replace('1/.15-1', '1/.30-1')
    ns = {'__file__': str(source), '__name__': 'video8_numeric_IG_implementation'}
    exec(compile(text, str(source), 'exec'), ns)
    out = v.OUT / 'postprocess/numeric_ig'
    out.mkdir(parents=True, exist_ok=True)
    cfg = v.cfg()
    proto = json.loads((v.BASE / 'postprocess/numeric_ig_20261127/PROTOCOL.json').read_bytes())
    for key in ['results_sha256', 'worker_sha256', 'resource']:
        proto.pop(key, None)
    proto.update(date='2026-12-09', model='MM_VIDEO8', protocol_sha256=v.sha(v.OUT / 'FROZEN_MATCHED_VIDEO8.json'), operator_source_sha256=v.sha(source), adapter_sha256=v.sha(__file__), source_prediction_manifest={r['case']: v.sha(v.OUT / 'runs' / r['case'] / 'MM_VIDEO8/PREDICTIONS.npz') for r in cfg['case_specs']}, resource=dict(CUDA_required=True, allocator_fraction=0.1, duty_cap=0.3, CPU_threads=1, foreign_processes_modified=False), held_Y_read=False)
    pf = out / 'PROTOCOL.json'
    if pf.exists():
        assert json.loads(pf.read_bytes()) == proto
    else:
        v.save(pf, proto)
    ns.update(OUT=out, VIDEO8_RUN=v.OUT, R=v.BASE)
    v.w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.1)
    v.recovered.configure()
    v.w.author.authors()
    v.w.old.original_worker()

    def load(spec, which):
        data = v.load(spec, which)
        data['video_auxiliary'] = data['video8']
        return data
    entry = SimpleNamespace(recovered=SimpleNamespace(w=v.w, load=load, make_model=v.recovered.make_model), mapped=lambda spec: spec)
    one = ns['one']
    budget = ns['Budget']()
    records = []
    lock = out / 'RUN.lock'
    begin = time.perf_counter()
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        for (i, spec) in enumerate(cfg['case_specs']):
            records.append(one(spec, cfg, entry, budget, admission=i == 0))
            v.save(out / 'PROGRESS.json', dict(status='running', completed=len(records), total=64, CUDA_event_seconds=budget.seconds, cooldown_seconds=budget.cooldown, PID=os.getpid()))
        assert len(records) == 64 and sum((r['held_rows'] for r in records)) == 42840
        v.save(out / 'COMPLETE.json', dict(status='complete', cases=64, held_instances=42840, features=29, checkpoint_replays=192, records=records, protocol_sha256=v.sha(pf), seconds=time.perf_counter() - begin, new_training=0, held_targets_opened=False))
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
