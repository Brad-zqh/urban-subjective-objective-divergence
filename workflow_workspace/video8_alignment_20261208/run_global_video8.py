"""Same pre-existing global-reference sensitivity specification with video8 inputs."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import os, sys, json, ast, hashlib, shutil, time
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), CUBLAS_WORKSPACE_CONFIG=':4096:8')
import numpy as np, pandas as pd, torch
import run_video8 as v
import run_matched_video8 as matched
OUT = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs/video8_global_reference_20261208'))
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = v.BASE / 'model_refinement_20261127/run_registered_refinement.py'

def operators():
    text = SOURCE.read_text(encoding='utf8')
    tree = ast.parse(text)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ['reference_design', 'load', 'make_model']]
    assert len(functions) == 3
    pieces = '\n\n'.join((ast.get_source_segment(text, n) for n in functions))
    old = "with np.load(R/'benchmark/runs'/spec['case']/'Ridge/PREDICTIONS.npz')as old:expected=old['predictions'][0]"
    assert old in pieces
    pieces = pieces.replace(old, 'expected=(full[n:].double()@beta).cpu().numpy()')
    v.recovered.configure()
    mm = v.w.old.original_worker()
    scope = dict(np=np, torch=torch, json=json, OUT=OUT, R=v.BASE, F={'mm_models': ['MM']}, mm=mm, original_load=matched.load, choices={}, write=v.save, B=type('Bundle', (), {'shared': v.w})())
    exec(compile(pieces, str(SOURCE), 'exec'), scope)
    return scope

def configuration():
    base = v.cfg()
    recipes = [dict(lr=0.0005, magnitude=0.005), dict(lr=0.001, magnitude=0.01), dict(lr=0.002, magnitude=0.025)]
    protocol = dict(version='video8_global_reference_sensitivity_r1', reference='Same existing global multimodal Ridge reference; exact original equations and recipes, only registered video input changes from51 to18fields.', case_count=64, seeds=base['seeds'], recipes=recipes, max_epochs=384, inner_selection='Same frozen I1, Ridge penalty selected from original five values on inner labels only; same early stopping.', primary_analysis='Local-reference MM_VIDEO8 remains the registered primary; this is reference sensitivity.', operator_source_sha256=v.sha(SOURCE), entry_sha256=v.sha(__file__), video8_manifest_sha256=v.sha(v.R / 'INPUTS_COMPLETE.json'), original_inputs_preserved=True, outer_health_targets_opened=False, new_independent_test=False)
    p = OUT / 'PROTOCOL.json'
    if p.exists():
        assert json.loads(p.read_bytes()) == protocol
    else:
        v.save(p, protocol)
    c = dict(base, classical=[], author_models=[], mm_models=['MM'], mm_recipes=recipes, output=str(OUT), worker_sha256=v.sha(__file__))
    c['case_specs'] = [dict(s, **{which + '_sha256': hashlib.sha256((s[which + '_sha256'] + v.sha(p)).encode()).hexdigest() for which in ['inner', 'outer']}) for s in base['case_specs']]
    target = OUT / 'FROZEN_GLOBAL_VIDEO8.json'
    if target.exists():
        assert json.loads(target.read_bytes()) == c
    else:
        v.save(target, c)
    return c

def main():
    c = configuration()
    v.w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.08)
    scope = operators()
    w = v.w
    w.R = OUT
    w.load = scope['load']
    w.make_model = scope['make_model']
    w.MM_MODELS = ['MM']
    w.SEEDS = c['seeds']
    shutil.copyfile(v.BASE / 'FINITE_CHECKPOINT_POLICY_REVISION_5.json', OUT / 'FINITE_CHECKPOINT_POLICY_REVISION_5.json')
    lock = OUT / 'RUN.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        for spec in c['case_specs']:
            v.stable.run_case(spec, c, {}, scope['mm'])
        v.save(OUT / 'TRAINING_COMPLETE.json', dict(status='COMPLETE_64_global_reference_video8_predictions', cases=64, seeds=3, outer_outcomes_opened=False))
    except Exception as exc:
        v.save(OUT / 'FAILED.json', dict(error_type=type(exc).__name__, outer_outcomes_opened=False))
        raise
    finally:
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
