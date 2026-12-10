"""Keep statistical paths vector and avoid page-size gradient raster buffers."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

def activate():
    previous = Figure.savefig

    def save(self, *args, **kw):
        for a in self.findobj():
            if hasattr(a, 'set_rasterized'):
                a.set_rasterized(False)
            if hasattr(a, 'set_rasterization_zorder'):
                a.set_rasterization_zorder(None)
            if isinstance(a, AxesImage):
                a.set_interpolation('none')
                a.set_resample(False)
        if kw.get('dpi', 300) > 300:
            kw['dpi'] = 300
        return previous(self, *args, **kw)
    Figure.savefig = save
