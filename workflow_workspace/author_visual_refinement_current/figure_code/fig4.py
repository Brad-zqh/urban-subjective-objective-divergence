"""Thirteen-panel importance and conditional response plate; frozen values only."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import os, sys
from pathlib import Path
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['TEMP'] = os.environ['TMP'] = _release_path('RUNTIME_ROOT', '.')
sys.dont_write_bytecode = True
sys.path.insert(0, _release_path('STUDY_WORKSPACE', 'environment8_recovered_20261126/figure_revision'))
sys.path.insert(0, _release_path('STUDY_WORKSPACE', 'video8_alignment_20261208/figure_code'))
from editorial_common import *
sys.path.insert(0, str(Path(__file__).resolve().parent))
from low_memory_export import activate
activate()
from matplotlib.patches import Wedge
from matplotlib.collections import PolyCollection
from scipy.stats import rankdata
import fitz
import base64
sys.path.insert(0, _release_path('EXTERNAL_ASSET_ROOT', 'assets'))
from nature_style import landed_report
OUT = Path(__file__).resolve().parent.parent / 'fig4'
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = OUT / 'source_data'
SOURCE.mkdir(exist_ok=True)
DATA = ROOT / 'figures/numeric_importance/source_data'
RUNIG = RUN / 'postprocess/numeric_ig'
files = [DATA / 'Pooled_Importance29.csv', DATA / 'Annual_Importance29.csv', DATA / 'Numeric_Branch_Integrated_Gradients.parquet', RUNIG / 'COMPLETE.json']
pins = {str(p): sha(p) for p in files}
pooled = pd.read_csv(files[0])
annual = pd.read_csv(files[1])
long = pd.read_parquet(files[2])
done = json.loads(files[3].read_bytes())
assert pins == json.loads(Path(_release_path('STUDY_WORKSPACE', 'video8_alignment_20261208/figure_code/Fig4_SOURCE_PINS.json')).read_bytes())
assert done['checkpoint_replays'] == 192 and len(pooled) == 29 and (len(annual) == 290)
families = [('Perception gap', 'Perception gaps', '#B35C75'), ('Shared level', 'Shared levels', '#4E79A7'), ('Community', 'Community attributes', '#8796B2')]
family_ids = {name: pooled[pooled.group.eq(name)].sort_values('mean_absolute_pp', ascending=False).feature_index.tolist() for (name, _, _) in families}
meta = pooled.set_index('feature_index')
order = sum([family_ids[g] for (g, _, _) in families], [])
scale = Normalize(0, 100)
angles = {}
width = np.deg2rad((308 - 12) / 29)
cursor = np.deg2rad(26)
arcs = []
for (group, label, colour) in families:
    start = cursor
    for j in family_ids[group]:
        angles[j] = cursor + width / 2
        cursor += width
    arcs.append((start, cursor, label, colour))
    cursor += np.deg2rad(6)
pooled['relative_group_max100'] = pooled.mean_absolute_pp / pooled.groupby('group').mean_absolute_pp.transform('max') * 100
annual['group_year_rank100'] = annual.groupby(['year', 'group']).mean_absolute_pp.transform(lambda x: (rankdata(x) - 1) / max(len(x) - 1, 1) * 100)
direction = long.groupby(['case', 'feature_index'], as_index=False).absolute_contribution_pp.mean()
assert direction.groupby('feature_index').size().eq(64).all()
variation = direction.groupby('feature_index').absolute_contribution_pp.agg(q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75))
pooled = pooled.merge(variation, on='feature_index', validate='one_to_one')
meta = pooled.set_index('feature_index')
pooled.to_csv(SOURCE / 'Editorial5_Pooled_Display.csv', index=False)
annual.to_csv(SOURCE / 'Editorial5_Annual_Display.csv', index=False)
HEIGHT = 249
f = plt.figure(figsize=(180 / 25.4, HEIGHT / 25.4))
f.patch.set_facecolor('white')
data_axes = []
leaders = []
bar_audit = []

def rect(x, y, w, h):
    return [x / 180, 1 - (y + h) / HEIGHT, w / 180, h / HEIGHT]

def add(x, y, w, h, letter):
    a = f.add_axes(rect(x, y, w, h))
    data_axes.append(a)
    f.text((x - 1.8) / 180, 1 - (y + 1) / HEIGHT, letter, fontsize=8, fontweight='bold', va='top')
    return a

def circle(a, centre):
    a.set(xlim=(-190, 190), ylim=(-190, 190), aspect='equal')
    a.set_axis_off()
    for (row, ((group, label, colour), name)) in enumerate(zip(families, ['Perception gaps', 'Shared levels', 'Community'])):
        y = 14 - 14 * row
        a.plot([-40, -31], [y, y], c=colour, lw=2, solid_capstyle='butt')
        a.text(-25, y, name, ha='left', va='center', fontsize=6.2, fontweight='normal', color='black')

def position(theta, r):
    return np.array([np.sin(theta), np.cos(theta)]) * r

def radial_radius(value):
    return 57 + 68 * np.sqrt(np.asarray(value) / 100)

def feature_labels(a, kind):
    for j in order:
        th = angles[j]
        d = position(th, 1)
        t = np.array([np.cos(th), -np.sin(th)])
        start = float(radial_radius(meta.loc[j, 'relative_group_max100'])) + 1.5 if kind == 'radial' else 137.3
        (p1, p2) = (d * start, d * 138.2)
        (cap1, cap2) = (p2 - 2.1 * t, p2 + 2.1 * t)
        a.plot([p1[0], p2[0]], [p1[1], p2[1]], c='#707070', lw=0.32, zorder=2)
        a.plot([cap1[0], cap2[0]], [cap1[1], cap2[1]], c='#707070', lw=0.32, zorder=2)
        leaders.append(dict(panel=kind, feature_index=int(j), start_radius=start, end_radius=138.2, cap_width=4.2))
        (x, y) = position(th, 143)
        deg = np.degrees(th)
        rotation = 90 - deg
        ha = 'left'
        if 180 < deg < 360:
            rotation += 180
            ha = 'right'
        name = meta.loc[j, 'feature']
        name = name.replace(' ', '\n', 1) if len(name) > 12 and ' ' in name else name
        a.text(x, y, name, rotation=rotation, rotation_mode='anchor', ha=ha, va='center', fontsize=6.1, fontweight='normal', color='black', clip_on=False, linespacing=1.03)

def group_bands(a, radius):
    for (start, end, label, colour) in arcs:
        a.add_patch(Wedge((0, 0), radius, np.degrees(np.pi / 2 - end), np.degrees(np.pi / 2 - start), width=3.7, fc=colour, ec='white', lw=0.25))

def family_braces(a):
    for (start, end, label, colour) in arcs:
        theta = np.linspace(start, end, 160)
        radius = 138.2
        a.plot(radius * np.sin(theta), radius * np.cos(theta), c=colour, lw=0.7, zorder=1.7)
        for th in [start, end]:
            (q1, q2) = (position(th, 135.8), position(th, 140.6))
            a.plot([q1[0], q2[0]], [q1[1], q2[1]], c=colour, lw=0.7, zorder=1.7)

def right_bar(x, y, h, norm, label, left=False):
    ca = f.add_axes(rect(x, y, 1.35, h))
    c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=ca)
    c.solids.set_rasterized(False)
    c.solids.set_edgecolor('face')
    c.solids.set_linewidth(0.5)
    c.set_ticks([norm.vmin, (norm.vmin + norm.vmax) / 2, norm.vmax])
    c.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}' if norm.vmax == 100 else f'{v:.2f}'))
    c.ax.tick_params(labelsize=6.0, length=0.7, pad=0.6)
    c.outline.set_linewidth(0.3)
    if label == 'pp':
        c.ax.set_title('pp', fontsize=5.5, pad=2)
    else:
        c.set_label(label, fontsize=6.0, labelpad=1)
        if left:
            c.ax.yaxis.set_label_position('left')
    return c
a = add(5.3, 3, 76, 76, 'a')
circle(a, 'Relative\ncontribution')
group_bands(a, 53)
a.text(0, -34, 'Square-root\nscale', ha='center', va='center', fontsize=6.2, color='black', linespacing=1.08)
for value in [0, 25, 50, 75, 100]:
    radius = float(radial_radius(value))
    th = np.linspace(np.deg2rad(24), np.deg2rad(338), 500)
    a.plot(radius * np.sin(th), radius * np.cos(th), c='#DDE2E4', lw=0.32, zorder=0)
    a.text(0, radius, str(value), ha='center', va='center', fontsize=6.2, color='black')
segments = []
values = []
for j in order:
    theta = angles[j]
    d = np.array([np.sin(theta), np.cos(theta)])
    t = np.array([np.cos(theta), -np.sin(theta)])
    value = float(meta.loc[j, 'relative_group_max100'])
    rr = np.linspace(57, float(radial_radius(value)), 97)
    for (k, (r1, r2)) in enumerate(zip(rr[:-1], rr[1:])):
        r2 = min(float(radial_radius(value)), r2 + (rr[-1] - rr[0]) / 96 * 0.025)
        segments.append([r1 * d - 2.3 * t, r1 * d + 2.3 * t, r2 * d + 2.3 * t, r2 * d - 2.3 * t])
        values.append((k + 0.5) / 96 * 100)
collection = PolyCollection(segments, array=np.array(values), cmap=DIV, norm=scale, edgecolors='none', antialiaseds=False, rasterized=False)
a.add_collection(collection)
family_braces(a)
feature_labels(a, 'radial')
right_bar(82, 14, 58, scale, 'Within spoke (%)', left=False)
b = add(95, 3, 76, 76, 'b')
circle(b, 'Annual\nrank')
group_bands(b, 49)
for (ring, year) in enumerate(range(2014, 2024)):
    part = annual[annual.year.eq(year)].set_index('feature_index')
    inner = 52 + 8.0 * ring
    for j in order:
        theta = angles[j]
        b.add_patch(Wedge((0, 0), inner + 7.7, np.degrees(np.pi / 2 - theta - width * 0.47), np.degrees(np.pi / 2 - theta + width * 0.47), width=7.7, fc=DIV(scale(part.loc[j, 'group_year_rank100'])), ec='white', lw=0.22))
    b.text(14 if ring % 2 == 0 else -11, inner + 3.85, str(year), ha='center', va='center', fontsize=6.2)
family_braces(b)
feature_labels(b, 'annual')
b.text(0, 148, 'Year', ha='center', va='center', fontsize=6.2)
right_bar(171.3, 14, 58, scale, 'Within-group rank (%)', left=False)
for (panel, (group, label, colour)) in enumerate(families):
    x = 25.5 + 56 * panel
    a = add(x, 90, 28, 45, chr(99 + panel))
    part = meta.loc[family_ids[group]]
    maximum = float(part.mean_absolute_pp.max())
    pnorm = Normalize(0, maximum)
    f.texts[-1].set_position(((x - 23) / 180, 1 - 84 / HEIGHT))
    for (row, item) in enumerate(part.itertuples()):
        xx = np.linspace(0, item.mean_absolute_pp, 129)
        polygons = [[(lo, row - 0.15), (min(item.mean_absolute_pp, hi + item.mean_absolute_pp / 128), row - 0.15), (min(item.mean_absolute_pp, hi + item.mean_absolute_pp / 128), row + 0.15), (lo, row + 0.15)] for (lo, hi) in zip(xx[:-1], xx[1:])]
        a.add_collection(PolyCollection(polygons, array=np.linspace(0, 100, 128), cmap=DIV, norm=scale, edgecolors='none', antialiaseds=False, rasterized=False, zorder=1))
        bar_audit.append(dict(feature_index=int(item.Index), mean_absolute_pp=float(item.mean_absolute_pp), drawn_endpoint_pp=float(xx[-1]), q25=float(item.q25), q75=float(item.q75), colour_start=0, colour_end=100))
        a.plot([item.q25, item.q75], [row, row], c='#687078', lw=0.55, zorder=3)
        a.scatter(item.mean_absolute_pp, row, s=7, fc='white', ec='#555F66', lw=0.45, zorder=4)
    a.set(ylim=(len(part) - 0.4, -0.6), yticks=range(len(part)), yticklabels=part.feature.tolist(), xlim=(0, max(float(part.q75.max()), maximum) * 1.12), xlabel='Mean absolute\ncontribution (pp)', ylabel='')
    a.set_title(label, loc='left', fontsize=6.8, fontweight='normal', pad=3)
    a.spines[['top', 'right', 'left']].set_visible(False)
    a.tick_params(axis='y', length=0, labelsize=6.2, pad=1.1)
    a.tick_params(axis='x', labelsize=6.0, length=1.4, pad=1)
    a.xaxis.set_major_locator(MaxNLocator(3))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'))
    right_bar(x + 31.5, 90, 45, scale, 'Within bar (%)')
curvefile = RUN / 'postprocess/aggregate/source_data/conditional_curves.csv'
pins[str(curvefile)] = sha(curvefile)
curve_source = pd.read_csv(curvefile)
curve_source['xsum'] = curve_source.discrepancy * curve_source.n
curve_source['ysum'] = curve_source.change * curve_source.n
casepoints = curve_source.groupby(['case', 'dimension_code', 'point'], as_index=False).agg(n=('n', 'sum'), xsum=('xsum', 'sum'), ysum=('ysum', 'sum'))
casepoints['realized_D'] = casepoints.xsum / casepoints.n
casepoints['change_pp'] = casepoints.ysum / casepoints.n
casepoints.to_csv(SOURCE / 'Conditional_Curve_All_Case_Points.csv', index=False)
summaries = []
shape_rows = []
codes = ['D1', 'D2', 'D3', 'D4', 'D6', 'D7', 'D8', 'D10']
domains = ['Natural space', 'Urban form', 'Walkability', 'Safety', 'Vitality', 'Heat', 'Air quality', 'Traffic']
f.text(0.5, 1 - 148 / HEIGHT, 'Direction and shape of conditional model responses', ha='center', va='center', fontsize=7.0)
curve_norm = TwoSlopeNorm(vmin=-0.55, vcenter=0, vmax=0.55)
curve_bar = right_bar(171.3, 160, 76, curve_norm, 'Gap D')
curve_bar.set_ticks([-0.5, 0, 0.5])
curve_bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))

def response_strip(a, x, lo, hi):
    dense = np.concatenate([np.linspace(l, r, 41, endpoint=False) for (l, r) in zip(x[:-1], x[1:])] + [x[-1:]])
    low = np.interp(dense, x, lo)
    high = np.interp(dense, x, hi)
    verts = [[(l, low[k]), (r, low[k + 1]), (r, high[k + 1]), (l, high[k])] for (k, (l, r)) in enumerate(zip(dense[:-1], dense[1:]))]
    colours = DIV(curve_norm((dense[:-1] + dense[1:]) / 2))
    colours[:, :3] = colours[:, :3] * 0.23 + 0.77
    colours[:, 3] = 1
    bands = PolyCollection(verts, facecolors=colours, edgecolors='face', linewidths=0.05, antialiaseds=False, zorder=1, rasterized=False)
    a.add_collection(bands)
    a.set_ylim(float(np.min(lo)), float(np.max(hi)))
    return dense

def response_line(a, dense, x, y, linewidth=1.2, alpha=1, zorder=4):
    from matplotlib.collections import LineCollection
    yy = np.interp(dense, x, y)
    points = np.column_stack([dense, yy])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    line = LineCollection(segments, array=(dense[:-1] + dense[1:]) / 2, cmap=DIV, norm=curve_norm, linewidths=linewidth, alpha=alpha, capstyle='round', joinstyle='round', zorder=zorder, rasterized=False)
    a.add_collection(line)
    return line
cache = {}
inner_rows = []
for (code, domain) in zip(codes, domains):
    z = casepoints[casepoints.dimension_code.eq(code)]
    items = []
    for (point, part) in z.groupby('point'):
        item = dict(dimension=code, domain=domain, point=int(point), realized_D=float(part.xsum.sum() / part.n.sum()), change_pp=float(part.ysum.sum() / part.n.sum()), q25=float(part.change_pp.quantile(0.25)), q75=float(part.change_pp.quantile(0.75)), directions=len(part), instances=int(part.n.sum()))
        items.append(item)
        inner_rows.append(dict(dimension=code, point=int(point), q40=float(part.change_pp.quantile(0.4)), q60=float(part.change_pp.quantile(0.6))))
    q = pd.DataFrame(items).sort_values('point')
    summaries.extend(items)
    cache[code] = q
    x = q.realized_D.to_numpy()
    y = q.change_pp.to_numpy()
    chord = y[0] + (y[-1] - y[0]) * (x - x[0]) / (x[-1] - x[0])
    shape_rows.append(dict(dimension=code, end_to_end_slope=float((y[-1] - y[0]) / (x[-1] - x[0])), maximum_deviation_from_end_chord_pp=float(abs(y - chord).max()), response_range_pp=float(np.ptp(y)), interpretation='Descriptive pooled model-response geometry;no nonlinearity significance test'))
inner = pd.DataFrame(inner_rows)
inner.to_csv(SOURCE / 'Conditional_Curve_Inner20_Interval.csv', index=False)
f.text(0.5, 1 - 152 / HEIGHT, 'Bands: middle 50% and 20% across spatial comparisons', ha='center', va='center', fontsize=6.0)
placements = [(code, 13 + 42 * (i % 4), 160 + 45 * (i // 4), 30, 31) for (i, code) in enumerate(codes)]
for (index, (code, px, py, pw, ph)) in enumerate(placements):
    q = cache[code]
    domain = q.domain.iloc[0]
    letter = chr(102 + index)
    a = add(px, py, pw, ph, letter)
    f.texts[-1].set_position(((px - 3.5) / 180, 1 - (py - 4) / HEIGHT))
    x = q.realized_D.to_numpy()
    y = q.change_pp.to_numpy()
    dense = response_strip(a, x, q.q25.to_numpy(), q.q75.to_numpy())
    qi = inner[inner.dimension.eq(code)].sort_values('point')
    low = np.interp(dense, x, qi.q40)
    high = np.interp(dense, x, qi.q60)
    verts = [[(l, low[k]), (r, low[k + 1]), (r, high[k + 1]), (l, high[k])] for (k, (l, r)) in enumerate(zip(dense[:-1], dense[1:]))]
    cc = DIV(curve_norm((dense[:-1] + dense[1:]) / 2))
    cc[:, :3] = cc[:, :3] * 0.43 + 0.57
    cc[:, 3] = 1
    a.add_collection(PolyCollection(verts, facecolors=cc, edgecolors='face', linewidths=0.05, antialiaseds=False, zorder=1.5, rasterized=False))
    response_line(a, dense, x, q.q25.to_numpy(), 0.35, 0.4, 2)
    response_line(a, dense, x, q.q75.to_numpy(), 0.35, 0.4, 2)
    pad = (x.max() - x.min()) * 0.045
    a.set_xlim(x.min() - pad, x.max() + pad)
    a.plot(x, y, c='white', lw=2.1, zorder=3, solid_capstyle='round')
    a.plot(x, y, c='#88919D', lw=1.55, zorder=3.1, solid_capstyle='round')
    response_line(a, dense, x, y, 1.26, 1, 3.2)
    marker_colours = DIV(curve_norm(x))
    marker_colours[:, :3] = marker_colours[:, :3] * 0.9 + np.array(mpl.colors.to_rgb('#566779')) * 0.1
    a.scatter(x, y, s=11, fc='white', ec=marker_colours, lw=0.85, zorder=4)
    a.axhline(0, color='#8E99A5', lw=0.4, zorder=0)
    a.axvline(0, color='#D9DDE3', lw=0.35, zorder=0)
    a.set_title(domain, loc='left', fontsize=6.6, pad=3)
    a.set_xlabel('Realized gap, D', fontsize=6.1, labelpad=1.4)
    a.set_ylabel('Δ burden (pp)' if index % 4 == 0 else '', fontsize=6.1, labelpad=1.2)
    a.tick_params(labelsize=5.8, pad=0.7, length=1.4)
    a.xaxis.set_major_locator(MaxNLocator(3))
    a.yaxis.set_major_locator(MaxNLocator(3))
    a.spines[['top', 'right']].set_visible(False)
pd.DataFrame(summaries).to_csv(SOURCE / 'Conditional_Curve_Display.csv', index=False)
pd.DataFrame(shape_rows).to_csv(SOURCE / 'Conditional_Curve_Shape_Description.csv', index=False)
for axis in data_axes[5:]:
    for direction in ['x', 'y']:
        (lo, hi) = sorted(getattr(axis, 'get_' + direction + 'lim')())
        ticks = getattr(axis, 'get_' + direction + 'ticks')()
        getattr(axis, 'set_' + direction + 'ticks')([t for t in ticks if lo <= t <= hi])
helvetica.apply(f)
f.canvas.draw()
helvetica.apply(f)
renderer = f.canvas.get_renderer()
outside = []
bold_text = []
nonblack_text = []
visible_sizes = []
for artist in f.findobj(mpl.text.Text):
    if not artist.get_visible() or not artist.get_text().strip():
        continue
    box = artist.get_window_extent(renderer)
    visible_sizes.append(float(artist.get_fontsize()))
    if artist.get_fontweight() in ['bold', 'heavy', 'semibold', 700, 800, 900]:
        bold_text.append(artist.get_text())
    if mpl.colors.to_hex(artist.get_color()) != '#000000':
        nonblack_text.append(artist.get_text())
    if box.x0 < -0.7 or box.y0 < -0.7 or box.x1 > f.bbox.width + 0.7 or (box.y1 > f.bbox.height + 0.7):
        outside.append(dict(text=artist.get_text(), bbox=list(box.bounds)))
assert not outside, outside
assert sorted(bold_text) == list('abcdefghijklm'), bold_text
assert not nonblack_text, nonblack_text
(landed_rows, landed_fails) = landed_report(f, 180)
assert landed_fails == 0
for (path, digest) in pins.items():
    assert sha(path) == digest, path
stem = 'Fig4_Radial_Readability'
for extension in ['pdf', 'svg']:
    f.savefig(OUT / (stem + '.' + extension), facecolor='white')
svgpath = OUT / (stem + '.svg')
svg = svgpath.read_text(encoding='utf8')
css = ''
for key in ['regular', 'bold']:
    b64 = base64.b64encode(helvetica.FILES[key].read_bytes()).decode()
    css += f"@font-face{{font-family:'Helvetica';font-style:normal;font-weight:{('700' if key == 'bold' else '400')};src:url(data:font/ttf;base64,{b64}) format('truetype');}}"
svgpath.write_text(svg.replace('<defs>', '<defs><style type="text/css">' + css + '</style>', 1), encoding='utf8')
helvetica.save_proof(f, OUT / (stem + '_FONT_PROOF.json'))
f.savefig(OUT / (stem + '.png'), dpi=600, facecolor='white')
f.savefig(OUT / (stem + '_preview.png'), dpi=180, facecolor='white')
f.savefig(OUT / (stem + '_current_preview.png'), dpi=180, facecolor='white')
caption = 'Environmental perceptions, shared conditions and community attributes contribute differently to primary-model predictions. a, Thin radial spokes summarize all 29 continuous numeric predictors, grouped as eight perception discrepancies, eight shared environmental levels and 13 community attributes. Radial extension uses a square-root display scale for mean absolute integrated-gradient contributions relative to the largest contribution within each group (100%). Radial ticks report true relative contributions; each spoke spans the blue–white–red ramp according to physical position from its own base (0%) to endpoint (100%). This decorative within-spoke gradient does not encode signed effect or contribution magnitude. Each group has its own maximum, so spoke lengths compare features within a group. Fine capped leaders connect feature names to spoke endpoints. b, Ten annual rings summarize the same features, from 2014 inside to 2023 outside. Colour gives their rank within each feature group and year, rescaled from 0 (lowest) to 100 (highest). Both centres identify perception gaps, shared levels and community attributes with matching red, blue and blue-grey group keys; these group colours do not encode response direction. c–e, Bar length shows the actual pooled mean absolute contribution in percentage points for the three groups. Each bar spans the full blue–white–red ramp, encoding position along that individual bar from 0% at the baseline to 100% at its mean endpoint; this fill does not encode absolute contribution or signed effect. White circles mark the pooled means; grey lines show the empirical middle 50% (25th–75th percentiles) of the 64 direction-specific mean absolute contributions. Each right-hand colourbar states its panel’s colour quantity. f–m, Eight equally sized conditional response panels in two rows of four: natural space, urban form, walkability and safety in the first row; vitality, heat, air quality and traffic in the second. Seven saved conditional responses for each environmental gap. Each point changes that gap input while holding its shared environmental level and other inputs fixed. The x coordinate is the mean realized signed gap after enforcing feasible O/S rank bounds; y is mean predicted burden change from the factual inputs. Blue-to-red lines connect the seven executed settings without an additional fit; colour encodes signed gap D on the same scale across all eight facets. Outer and inner ribbons show the middle50% and20% of direction-level response means, not confidence intervals. Grids derive from fitting-side 5th–95th percentiles. These curves describe conditional model responses, not causal effects or a formal test of nonlinearity. All panels use the same three-seed saved ensemble; raw points, supports and original projection receipts remain in Source Data.'
(OUT / (stem + '_CAPTION.md')).write_text(caption + '\n', encoding='utf8')
with fitz.open(OUT / (stem + '.pdf')) as d:
    fonts = sorted({x[3] for x in d[0].get_fonts()})
    assert all(('Helvetica' in x for x in fonts))
qa = dict(data_axes=13, primary_panels=13, panels=13, panel_kind='statistical data axes', width_mm=180, height_mm=HEIGHT, features=29, years=list(range(2014, 2024)), source_manifest=pins, source_values_unchanged=True, checkpoint_replays=192, held_instances=42840, plot_code_sha256=sha(__file__), pdf_fonts=fonts, text_outside=outside, radial_bar_geometry='Parallel-sided slim spokes,4.6data-coordinate width; no pie wedges', colourbar_placement='Right side of every data panel', bar_fill='Continuous blue-white-red gradient calibrated to relative contribution or actualpp', annual_colour='Within-group within-year rank rescaled0–100', intervals='Middle50%of actual direction means, not inferential confidence intervals', layout_reference=str(RUN / 'visual_redesign_20261127/work/teamrouter_diagnostics/image_transport/importance_slender_style_20261127.json'), new_training=0, new_IG_inference=0)
with fitz.open(OUT / (stem + '.pdf')) as d:
    pdf_dimensions = [d[0].rect.width / 72 * 25.4, d[0].rect.height / 72 * 25.4]
assert abs(pdf_dimensions[0] - 180) < 0.001
qa.update(response_colour=dict(palette='Existing DIV blue-white-red', quantity='Realized signed gap D', normalization=[-0.55, 0, 0.55], same_for_all_eight_facets=True, mean_line_pt=1.26, neutral_edge_pt=1.55, IQR_white_blend=0.23, markers_pt_squared=11, guide='One shared signed-gap guide on the right, aligned to the two-row response block', piecewise_interpolation_only=True), original_four_IG_sources_match_preround2_receipt=True, conditional_response_source_already_executed=True, pdf_dimensions_mm=pdf_dimensions, svg_fonts_embedded=True, svg_text_editable=True, all_data_marks_vector=True, visible_font_range_pt=[min(visible_sizes), max(visible_sizes)], landed_report=landed_rows, landed_font_failures=landed_fails, typography='All visible text black, regular weight except panel letters a–m', bold_text=bold_text, nonblack_text=nonblack_text, radial_scale='r = 57 + 68 sqrt(p/100); p is true within-group relative contribution (%)', radial_tick_values=[0, 25, 50, 75, 100], radial_colour='Physical position along each spoke,0–100%; contribution encoded only by endpoint and radial ticks', feature_label_leaders=leaders, bar_fill='Each c–e bar spans blue–white–red from 0 to 100% within-bar position; not absolute pp', horizontal_bar_audit=bar_audit, panel_geometry=[dict(panel=chr(97 + i), rectangle_mm=[a.get_position().x0 * 180, (1 - a.get_position().y1) * HEIGHT, a.get_position().width * 180, a.get_position().height * HEIGHT], placed_width_mm=a.get_position().width * 180, draw_scale=1) for (i, a) in enumerate(data_axes)], skill='nature-figure-production; actual landed_report used; approved layout/font/palette retained', author_override='Full within-bar gradient and capped leaders explicitly requested by author', visual_review_status='Pending actual-PDF review of author two-row four-column composition', output_file_sizes_bytes={ext: (OUT / (stem + '.' + ext)).stat().st_size for ext in ['pdf', 'svg', 'png']})
(OUT / (stem + '_QA.json')).write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding='utf8')
plt.close(f)
print(json.dumps(dict(panels=13, output=str(OUT / (stem + '.pdf')))))
