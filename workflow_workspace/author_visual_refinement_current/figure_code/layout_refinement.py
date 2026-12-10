def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import importlib.util
path = Path(_release_path('STUDY_WORKSPACE', 'video8_alignment_20261208/figure_code/layout_refinement.py'))
spec = importlib.util.spec_from_file_location('retained_geo_layout', path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

def refine(fig, stem, compactify, helvetica):
    for a in fig.axes:
        if getattr(a, '_community_baseline', False):
            a.set_ylabel('')
        if getattr(a, '_community_graph', False):
            a.set_ylabel('')
            a.set_xlabel('Contrast', labelpad=1)
    return base.refine(fig, stem, compactify, helvetica)
