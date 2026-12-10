def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import sys, os, json, hashlib, string
os.environ['MPLCONFIGDIR'] = _release_path('RUNTIME_ROOT', 'geo-current-figures-mpl')
os.environ['TEMP'] = os.environ['TMP'] = _release_path('RUNTIME_ROOT', '.')
U = Path(_release_path('PROJECT_ROOT', 'figures/video8_alignment_current'))
G = Path(_release_path('STUDY_WORKSPACE', '.'))
R = Path(_release_path('STUDY_WORKSPACE', 'environment8_recovered_20261126'))
sys.path.insert(0, str(R / 'figure_revision'))
import editorial_common as C
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np, pandas as pd
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica'], 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.5, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
BLUE = C.BLUE
RED = C.RED
DIV = C.DIV
outputs = []

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def axes(f, x, y, w, h, title, letter):
    (W, H) = f.get_size_inches() * 25.4
    a = f.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    a.set_title(title, loc='left', fontsize=7, pad=4)
    a.text(-0.12, 1.07, letter, transform=a.transAxes, fontsize=9, fontweight='bold')
    a.tick_params(width=0.5, length=2, pad=2)
    return a

def finish(f, folder, stem, label, sources):
    folder.mkdir(exist_ok=True, parents=True)
    C.helvetica.apply(f)
    for ext in ['pdf', 'svg', 'png']:
        f.savefig(folder / (stem + '.' + ext), dpi=320, facecolor='white')
    with __import__('fitz').open(folder / (stem + '.pdf')) as d:
        d[0].get_pixmap(dpi=150).save(folder / (stem + '_preview.png'))
    r = dict(label=label, pdf=str(folder / (stem + '.pdf')), svg=str(folder / (stem + '.svg')), png=str(folder / (stem + '.png')), width_mm=float(f.get_size_inches()[0] * 25.4), height_mm=float(f.get_size_inches()[1] * 25.4), primary_panels=len(f.axes), source_data={str(p): sha(p) for p in sources}, code=str(Path(__file__)), export_sha256={ext: sha(folder / (stem + '.' + ext)) for ext in ['pdf', 'svg', 'png']})
    (folder / (stem + '_QA.json')).write_text(json.dumps(r, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    r['qa'] = str(folder / (stem + '_QA.json'))
    outputs.append(r)
    plt.close(f)
D = Path(_release_path('PROJECT_ROOT', 'figures/video8_alignment_current/figures/annual_atlases/source_data'))
p = D / 'Annual_Spatial_Agreement.csv'
q = D / 'Annual_High_Burden_Recovery.csv'
an = pd.read_csv(p)
hi = pd.read_csv(q)
f = plt.figure(figsize=(180 / 25.4, 106 / 25.4))
a = axes(f, 18, 14, 66, 70, 'Annual agreement', 'a')
for (name, col, mark) in [('pearson', BLUE, 'o'), ('spearman', RED, 'D')]:
    a.plot(an.year, an[name], color=col, marker=mark, ms=3, lw=1, label=name.title())
a.set(xlabel='Year', ylabel='Correlation', xticks=range(2014, 2024), ylim=(min(an[['pearson', 'spearman']].min()) - 0.025, 1))
a.tick_params(axis='x', rotation=90)
a.legend(frameon=False, loc='lower left')
a = axes(f, 112, 14, 66, 70, 'High-burden recovery', 'b')
for (j, (fraction, z)) in enumerate(hi.groupby('top_fraction')):
    a.plot(z.year, z.recall, color=[BLUE, '#7D8AA5', RED][j], marker=['o', 's', 'D'][j], ms=3, lw=1, label=f'Top {fraction:.0%}')
a.set(xlabel='Year', ylabel='Recall', xticks=range(2014, 2024), ylim=(0, 1.03))
a.tick_params(axis='x', rotation=90)
a.legend(frameon=False, loc='lower left')
finish(f, U / 'figures/si20', 'Annual_Agreement_Taller', 'Supplementary Fig. 20', [p, q])
