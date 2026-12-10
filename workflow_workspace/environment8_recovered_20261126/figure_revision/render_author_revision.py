"""Finite CPU rendering only; no fitting, inference or scoring."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import os, sys, subprocess, json, time
root = Path(__file__).resolve().parent
scripts = ['draw_benchmark_revised.py', 'draw_prediction_atlases_revised.py', 'draw_spatial_aligned.py', 'draw_discrepancy8.py', 'draw_measurement8.py', 'draw_calibration8.py', 'draw_graph_curves8.py', 'draw_graph_contrasts8.py', 'draw_graph_spatiotemporal8.py', 'draw_rank_scenarios8.py', 'draw_configuration8.py', 'draw_residual8.py', 'draw_annual_diagnostics.py', 'draw_measurement_maps8.py', 'draw_community_equity8.py', 'draw_planning_atlas_revised.py']
out = root / 'render_logs'
out.mkdir(exist_ok=True)
if len(sys.argv) > 1:
    scripts = sys.argv[1:]
env = os.environ.copy()
env.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')

def draw(script):
    start = time.monotonic()
    path = out / ('author_' + script + '.log')
    with path.open('w', encoding='utf8') as log:
        done = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(root / script)], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    return dict(script=script, exit_code=done.returncode, seconds=time.monotonic() - start, log=str(path))
results = []
with ThreadPoolExecutor(max_workers=3) as pool:
    for future in as_completed([pool.submit(draw, s) for s in scripts]):
        r = future.result()
        results.append(r)
        print(json.dumps(r), flush=True)
(out / ('AUTHOR_RENDER_RESULTS.json' if len(sys.argv) == 1 else 'AUTHOR_RENDER_FOLLOWUP.json')).write_text(json.dumps(results, indent=2), encoding='utf8')
assert all((r['exit_code'] == 0 for r in results)), results
