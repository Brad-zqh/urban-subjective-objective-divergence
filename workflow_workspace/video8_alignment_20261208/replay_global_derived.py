"""Global-reference explanation and planning replay, using the same operators."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from types import SimpleNamespace
import os, json, time, gc, ast
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), CUBLAS_WORKSPACE_CONFIG=':4096:8')
import numpy as np, pandas as pd, torch
import run_video8 as v
import run_global_video8 as global_module

def main():
    while not (global_module.OUT / 'TRAINING_COMPLETE.json').exists():
        if (global_module.OUT / 'FAILED.json').exists():
            raise RuntimeError('Global fit failed')
        time.sleep(15)
    v.w.author.admission()
    torch.cuda.set_per_process_memory_fraction(0.08)
    scope = global_module.operators()
    cfg = global_module.configuration()
    source = v.BASE / 'postprocess/infer8.py'
    text = source.read_text(encoding='utf8')
    old = "st,dist,anchor=w.old.prepare((block,n,data['relation_sizes']),'x',(.5,.5),1.,mm)"
    assert old in text
    text = text.replace(old, "st,dist=data['_geometry'];anchor=data['_reference']['MM'][2]")
    ns = {'__file__': str(source), '__name__': 'global_video8_explanation'}
    exec(compile(text, str(source), 'exec'), ns)
    out = global_module.OUT / 'postprocess/inference'
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(model='MM_VIDEO8_GLOBAL', dimensions=cfg['dimensions'], cases=64, seeds=cfg['seeds'], operator_source_sha256=v.sha(source), adapter_sha256=v.sha(__file__), model_protocol_sha256=v.sha(global_module.OUT / 'FROZEN_GLOBAL_VIDEO8.json'), new_health_fits=0, held_outcomes_opened=False, scope='Same operators; global fitted reference remains factual during held numeric perturbations.')
    pf = out / 'FROZEN_EXPLANATION_PROTOCOL.json'
    if pf.exists():
        assert json.loads(pf.read_bytes()) == protocol
    else:
        v.save(pf, protocol)
    ns.update(HERE=out, MODEL=global_module.OUT, MEAS=v.BASE / 'inputs', BUNDLE=v.BASE, recovered=SimpleNamespace(w=v.w, load=scope['load'], make_model=scope['make_model']))
    records = []
    for (i, spec) in enumerate(cfg['case_specs']):
        scope['load'](spec, 'inner')
        records.append(ns['one_case'](spec, cfg, admission=i == 0))
    v.save(out / 'ALL_EXPLANATIONS_COMPLETE.json', dict(status='complete', cases=records, checkpoint_replays=192, new_health_fits=0, held_outcomes_opened=False, held_instances=42840, model='MM_VIDEO8_GLOBAL', protocol_sha256=v.sha(pf)))
    source = v.R / 'replay_planning.py'
    text = source.read_text(encoding='utf8')
    tree = ast.parse(text)
    node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main'))
    function = ast.get_source_segment(text, node)
    replacements = {"out=v.OUT/'postprocess/planning7'": "out=global_module.OUT/'postprocess/planning7'", "model='MM_VIDEO8'": "model='MM_VIDEO8_GLOBAL'", "v.sha(v.OUT/'FROZEN_MATCHED_VIDEO8.json')": "v.sha(global_module.OUT/'FROZEN_GLOBAL_VIDEO8.json')", 'v.recovered.configure();source=v.w.author.authors();mm=v.w.old.original_worker();cfg=v.cfg()': "v.recovered.configure();scope=global_module.operators();source={};mm=scope['mm'];cfg=global_module.configuration()", "data=v.load(spec,'outer');": "scope['load'](spec,'inner');data=scope['load'](spec,'outer');", "folder=v.OUT/'runs'/case/'MM_VIDEO8'": "folder=global_module.OUT/'runs'/case/'MM'", "v.recovered.make_model(data,'MM'": "scope['make_model'](data,'MM'", "st,dist,anchor=v.w.old.prepare((block,n,data['relation_sizes']),'x',(.5,.5),1.,mm)": "st,dist=data['_geometry'];anchor=data['_reference']['MM'][2]"}
    for (old, new) in replacements.items():
        assert old in function, old
        function = function.replace(old, new)
    context = dict(Path=Path, SimpleNamespace=SimpleNamespace, os=os, json=json, time=time, gc=gc, np=np, pd=pd, torch=torch, v=v, global_module=global_module, __file__=__file__)
    exec(compile(function, str(source), 'exec'), context)
    context['main']()
if __name__ == '__main__':
    main()
