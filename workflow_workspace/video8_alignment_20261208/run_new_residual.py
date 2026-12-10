def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import os, sys
X = Path(__file__).resolve().parent
OLD = X.parent / 'environment8_recovered_20261126'
RUN = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs/video8_alignment_20261208'))
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'))
source = OLD / 'manuscript_revision/run_eight_residual.py'
s = source.read_text(encoding='utf8')
s = s.replace("R=Path(__file__).resolve().parents[1];G=R.parent;O=Path(__file__).resolve().parent/'residual';O.mkdir(exist_ok=True)", 'R=Path(' + repr(str(RUN)) + ');G=Path(' + repr(str(X.parent)) + ");O=R/'manuscript_revision/residual';O.mkdir(parents=True,exist_ok=True)")
s = s.replace("measurement_version='environment8_recovered_20261126'", "measurement_version='video8_alignment_20261208'")
exec(compile(s, str(source), 'exec'), dict(__file__=str(source), __name__='__main__'))
