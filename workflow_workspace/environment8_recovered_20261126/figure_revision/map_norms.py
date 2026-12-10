"""Full-range monotone map colour scales; no values are imputed or clipped."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import numpy as np
from matplotlib.colors import Normalize

class AnchorNorm(Normalize):

    def __init__(self, values, positions):
        x = np.asarray(values, float)
        y = np.asarray(positions, float)
        unique = np.unique(x)
        self.anchor_values = unique
        self.anchor_colours = np.array([y[x == v].mean() for v in unique])
        if len(unique) < 2:
            raise ValueError('A constant field has no relative colour distribution')
        super().__init__(float(unique[0]), float(unique[-1]), clip=False)

    def __call__(self, value, clip=None):
        (result, scalar) = self.process_value(value)
        out = np.ma.masked_invalid(np.ma.array(np.interp(result.data, self.anchor_values, self.anchor_colours), mask=result.mask))
        return out[0] if scalar else out

    def inverse(self, value):
        return np.interp(value, self.anchor_colours, self.anchor_values)

    def receipt(self):
        return dict(raw_values=self.anchor_values.tolist(), colour_positions=self.anchor_colours.tolist(), full_range=True, no_value_clipping=True)

def relative_norm(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return AnchorNorm(np.quantile(v, [0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1]), [0, 0.03, 0.13, 0.28, 0.5, 0.72, 0.87, 0.97, 1])

def signed_norm(values):
    v = np.asarray(values, float)
    v = np.abs(v[np.isfinite(v)])
    q = np.quantile(v, [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1])
    q[0] = 0
    return AnchorNorm(np.r_[-q[:0:-1], q], np.r_[1 - np.array([0.63, 0.75, 0.86, 0.93, 0.98, 1])[::-1], [0.5, 0.63, 0.75, 0.86, 0.93, 0.98, 1]])
