"""Finite isolated renderer: real NEW8 source tables only, three CPU lanes."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import os, subprocess, sys, json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT = Path(__file__).resolve().parent
LOG = ROOT / 'render_logs'
LOG.mkdir(exist_ok=True)
jobs = ['draw_community_equity8.py', 'draw_graph_curves8.py', 'draw_planning8.py', 'draw_planning_supplement8.py', 'draw_graph_contrasts8.py', 'draw_configuration8.py', 'draw_graph_spatiotemporal8.py', 'draw_rank_scenarios8.py']

def run(name):
    t = time.time()
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TEMP=_release_path('RUNTIME_ROOT', 'tmp'), TMP=_release_path('RUNTIME_ROOT', 'tmp'))
    with (LOG / (name + '.log')).open('w', encoding='utf-8') as h:
        p = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(ROOT / name)], cwd=ROOT, stdout=h, stderr=subprocess.STDOUT, env=env)
    return dict(script=name, exit_code=p.returncode, elapsed_seconds=round(time.time() - t, 2), log=str(LOG / (name + '.log')))
results = []
with ThreadPoolExecutor(max_workers=3) as pool:
    for f in as_completed([pool.submit(run, n) for n in jobs]):
        r = f.result()
        results.append(r)
        print(json.dumps(r), flush=True)
        (LOG / 'BATCH_RESULTS.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
raise SystemExit(0 if all((r['exit_code'] == 0 for r in results)) else 1)
