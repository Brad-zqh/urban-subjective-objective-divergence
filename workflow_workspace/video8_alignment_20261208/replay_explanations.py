"""Replay the unchanged eight-domain explanation operators on video8 states."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from types import SimpleNamespace
import os, sys, json, time, gc, hashlib
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
import numpy as np, pandas as pd, torch
import run_video8 as v

def main():
    assert (v.OUT / 'TRAINING_COMPLETE.json').exists()
    assert torch.cuda.is_available()
    v.w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.1)
    v.w.author.authors()
    v.w.old.original_worker()
    source = v.BASE / 'postprocess/infer8.py'
    text = source.read_text(encoding='utf8')
    old = "folder=MODEL/'runs'/name/'MM';modelrec=read(folder/'COMPLETE.json')"
    assert text.count(old) == 1
    text = text.replace(old, "folder=MODEL/'runs'/name/'MM_VIDEO8';modelrec=read(folder/'COMPLETE.json')")
    namespace = {'__file__': str(source), '__name__': 'video8_explanation_implementation'}
    exec(compile(text, str(source), 'exec'), namespace)
    here = v.OUT / 'postprocess/inference'
    here.mkdir(parents=True, exist_ok=True)
    cfg = v.cfg()
    protocol = dict(model='MM_VIDEO8', dimensions=cfg['dimensions'], cases=64, seeds=cfg['seeds'], source_operator_sha256=v.sha(source), adapter_sha256=v.sha(__file__), training_protocol_sha256=v.sha(v.OUT / 'FROZEN_MATCHED_VIDEO8.json'), video8_input_manifest_sha256=v.sha(v.R / 'INPUTS_COMPLETE.json'), changes_to_operators='Only model folder MM to MM_VIDEO8; loaded video auxiliary replaced by registered18-field input.', held_outcomes_opened=False, new_health_fits=0, original_limits_and_masks_retained=True)
    pf = here / 'FROZEN_EXPLANATION_PROTOCOL.json'
    if pf.exists():
        assert json.loads(pf.read_bytes()) == protocol
    else:
        v.save(pf, protocol)
    v.recovered.configure()
    v.w.R = v.OUT

    def load(spec, which):
        data = v.load(spec, which)
        data['video_auxiliary'] = data['video8']
        return data
    original_make = v.recovered.make_model
    namespace.update(HERE=here, MODEL=v.OUT, MEAS=v.BASE / 'inputs', BUNDLE=v.BASE, recovered=SimpleNamespace(w=v.w, load=load, make_model=original_make))
    function = namespace['one_case']
    start = time.perf_counter()
    lock = here / 'RUN.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    rows = []
    try:
        for (i, spec) in enumerate(cfg['case_specs']):
            row = function(spec, cfg, admission=i == 0)
            rows.append(row)
            v.save(here / 'RUN_STATE.json', dict(status='running', PID=os.getpid(), cases=len(rows), last_case=spec['case'], held_outcomes_opened=False))
        assert len(rows) == 64 and sum((r['held_rows'] for r in rows)) == 42840
        v.save(here / 'ALL_EXPLANATIONS_COMPLETE.json', dict(status='complete', cases=rows, held_instances=42840, model='MM_VIDEO8', seeds=3, checkpoint_replays=192, protocol_sha256=v.sha(pf), seconds=time.perf_counter() - start, new_health_fits=0, held_outcomes_opened=False, proxy_analysis=True, formal=False))
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
