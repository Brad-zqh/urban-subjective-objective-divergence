def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import importlib.util
_source = Path(_release_path('STUDY_WORKSPACE', 'environment8_recovered_20261126/figure_revision/editorial_common.py'))
_spec = importlib.util.spec_from_file_location('accepted_eight_figure_grammar', _source)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
globals().update({k: v for (k, v) in vars(_module).items() if not k.startswith('__')})
ROOT = Path(_release_path('PROJECT_ROOT', 'figures/video8_alignment_current'))
RUN = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model/runs/video8_alignment_20261208'))
from matplotlib.figure import Figure as _Figure
_savefig_before_font_floor = _Figure.savefig

def _savefig_with_font_floor(self, *args, **kwargs):
    for _artist in self.findobj(mpl.text.Text):
        if _artist.get_text() and _artist.get_fontsize() < 5.8:
            _artist.set_fontsize(5.8)
    return _savefig_before_font_floor(self, *args, **kwargs)
_Figure.savefig = _savefig_with_font_floor
