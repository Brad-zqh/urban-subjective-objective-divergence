def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import os, sys, json, shutil, hashlib
U = Path(__file__).resolve().parent.parent
G = U.parent
PREV = G / 'figure_readability_current/figures/figures/community'
X = G / 'video8_alignment_20261208'
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), MPLCONFIGDIR=_release_path('RUNTIME_ROOT', 'geo_community_mpl'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MKL_THREADING_LAYER='SEQUENTIAL')
sys.path.insert(0, str(X / 'figure_code'))
sys.path.insert(0, str(U / 'figure_code'))
import editorial_common as ec
ec.ROOT = U / 'figures'
from editorial_common import *
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
U = Path(__file__).resolve().parent.parent
G = U.parent
PREV = G / 'figure_readability_current/figures/figures/community'
OUT = ROOT / 'figures/community'
(OUT / 'source_data').mkdir(parents=True, exist_ok=True)
for name in ['All13_All8_Baseline_Profiles.csv', 'All13_All8_Graph_Inequality.csv']:
    shutil.copyfile(PREV / 'source_data' / name, OUT / 'source_data' / name)
bins = pd.read_csv(OUT / 'source_data/All13_All8_Baseline_Profiles.csv', float_precision='round_trip')
contrast = pd.read_csv(OUT / 'source_data/All13_All8_Graph_Inequality.csv', float_precision='round_trip')
pins = json.loads((PREV / 'Graph_Socioeconomic21_QA.json').read_bytes())['source_manifest']
assert all((sha(p) == h for (p, h) in pins.items()))
assert bins.groupby(['attribute', 'dimension_code']).ngroups == 104
DIV = LinearSegmentedColormap.from_list('RetainedRedBlueStrongerNeutral', [BLUE, '#8DB0D5', '#8F9BA8', '#E6A6A1', RED])
pnorm = Normalize(0, 100)
MARKERS = ['o', 's', '^', 'D']
SIZES = [10, 15, 17, 18]
FILL = [True, False, True, False]
PATTERNS = [None, [7.0, 3.5], [0.7, 2.8], [4.7, 2.0, 0.7, 2.0]]
STYLES = ['-', (0, (7, 3.5)), (0, (0.7, 2.8)), (0, (4.7, 2, 0.7, 2))]
CODES = ['NS', 'UF', 'W', 'S', 'V', 'H', 'AQ', 'T']
CODE = dict(zip(DIM, CODES))
FULL = dict(zip(DIM, DN))
RC = [BLUE, '#8795A6', RED]
RM = ['o', 's', 'D']
labels = ['Income', 'Poverty', 'Education', 'Unemployment', 'Black population', 'Hispanic / Latino', 'Male population', 'Age under 18', 'Age 65 and over', 'Transit commuting', 'Walking commuting', 'Rent burden', 'Population']
xlabels = ['Household income (US$1,000)', 'Below poverty (%)', 'Bachelor’s degree or higher (%)', 'Unemployed (%)', 'Black population (%)', 'Hispanic / Latino (%)', 'Male population (%)', 'Population under 18 (%)', 'Population age 65+ (%)', 'Transit commuting (%)', 'Walking commuting (%)', 'Rent ≥30% of income (%)', 'Population (1,000)']

def gradient_line(a, z, j):
    x = z.x.to_numpy(float)
    y = z['median'].to_numpy(float)
    v = z.percentile.to_numpy(float)
    pattern = PATTERNS[j]
    screen = a.transData.transform(np.c_[x, y]) * 72 / a.figure.dpi
    lengths = np.linalg.norm(np.diff(screen, axis=0), axis=1)
    travel = 0.0
    paths = []
    colors = []
    for (k, length) in enumerate(lengths):
        if length <= 0:
            continue
        cuts = list(np.linspace(0, length, max(3, int(np.ceil(length / 0.7)) + 1)))
        if pattern:
            period = sum(pattern)
            edges = np.cumsum([0.0] + pattern)
            for cycle in range(int(np.floor(travel / period)) - 1, int(np.ceil((travel + length) / period)) + 1):
                cuts.extend((float(cycle * period + e - travel) for e in edges if 0 < cycle * period + e - travel < length))
        cuts = sorted(set(cuts))
        for (lo, hi) in zip(cuts[:-1], cuts[1:]):
            on = np.searchsorted(np.cumsum(pattern), (travel + (lo + hi) / 2) % sum(pattern), side='right') % 2 == 0 if pattern else True
            if on:
                (l, r) = (lo / length, hi / length)
                p = np.array([x[k], y[k]])
                d = np.array([x[k + 1] - x[k], y[k + 1] - y[k]])
                paths.append([p + l * d, p + r * d])
                colors.append(v[k] + (l + r) / 2 * (v[k + 1] - v[k]))
        travel += length
    line = LineCollection(paths, cmap=DIV, norm=pnorm, linewidths=1.25, capstyle='round' if j in [0, 2] else 'butt', zorder=3)
    line.set_array(np.asarray(colors))
    line.set_path_effects([pe.Stroke(linewidth=2.15, foreground='white'), pe.Stroke(linewidth=1.52, foreground='#68727E', alpha=0.45), pe.Normal()])
    a.add_collection(line)
    cols = DIV(pnorm(z.percentile.to_numpy(float)))
    a.scatter(x, y, s=SIZES[j], marker=MARKERS[j], facecolors=cols if FILL[j] else 'white', edgecolors='white' if FILL[j] else cols, linewidths=0.45 if FILL[j] else 0.8, zorder=5)
    return dict(dimension=str(z.dimension_code.iloc[0]), x=x.tolist(), y=y.tolist(), marker=MARKERS[j], filled=FILL[j], marker_area_pt2=SIZES[j], line_pattern_pt=pattern)

def endpoint_labels(a, curves):
    order = []
    for (j, z) in enumerate(curves):
        xx = float(z.x.iloc[-1])
        yy = float(z['median'].iloc[-1])
        fraction = a.transAxes.inverted().transform(a.transData.transform((xx, yy)))[1]
        order.append([fraction, j, xx, yy])
    order.sort()
    gap = 7.4 / (a.get_window_extent().height * 72 / a.figure.dpi)
    q = np.array([x[0] for x in order])
    q = np.clip(q, 0.07, 0.93)
    for k in range(1, len(q)):
        q[k] = max(q[k], q[k - 1] + gap)
    if q[-1] > 0.94:
        q -= q[-1] - 0.94
    for k in range(len(q) - 2, -1, -1):
        q[k] = min(q[k], q[k + 1] - gap)
    if q[0] < 0.06:
        q += 0.06 - q[0]
    targets = []
    for (dest, (_, j, xx, yy)) in zip(q, order):
        txt = a.annotate(CODE[str(curves[j].dimension_code.iloc[0])], xy=(xx, yy), xycoords='data', xytext=(1.025, float(dest)), textcoords='axes fraction', ha='left', va='center', fontsize=5.8, color='black', annotation_clip=False, arrowprops=dict(arrowstyle='-', color='#939CA6', lw=0.45, shrinkA=1.4, shrinkB=1.1, connectionstyle='arc3,rad=0'))
        txt.set_path_effects([pe.Stroke(linewidth=1.4, foreground='white'), pe.Normal()])
        targets.append(dict(code=txt.get_text(), label_y_fraction=float(dest), true_endpoint=[xx, yy]))
    return targets
mark_proof = []
for (page, ids) in enumerate([range(7), range(7, 13)], 1):
    h = 267 if page == 1 else 246
    step = 35 if page == 1 else 37
    top = 20
    f = fig(h)
    f._target_height_mm = h
    f._letter_offset_mm = 1.5
    deferred = []
    for (row, i) in enumerate(ids):
        attr = ATTR[i]
        y = top + row * step
        for (col, dims) in enumerate([DIM[:4], DIM[4:]]):
            a = ax(f, 15 + 63 * col, y, 44, 26, '', f'{labels[i]}: factual baseline perception-discrepancy sensitivity for ' + ', '.join((FULL[d] for d in dims)))
            a._community_baseline = True
            curves = []
            for (j, dim) in enumerate(dims):
                z = bins[bins.attribute.eq(attr) & bins.dimension_code.eq(dim)].sort_values('bin')
                curves.append(z)
                gradient_band(a, z.x, z.q25, z.q75, z.percentile, pnorm, 0.075)
            z = bins[bins.attribute.eq(attr) & bins.dimension_code.isin(dims)]
            lo = min(0, float(z.q25.min()))
            hi = max(0, float(z.q75.max()))
            pad = (hi - lo) * 0.07
            a.set(ylim=(lo - pad, hi + pad), xlabel=xlabels[i])
            a.tick_params(labelsize=5.8)
            a.xaxis.set_major_locator(MaxNLocator(3))
            a.yaxis.set_major_locator(MaxNLocator(3))
            zero(a, 'y')
            a.set_ylabel('')
            xmin = float(z.x.min())
            xmax = float(z.x.max())
            xpad = (xmax - xmin) * 0.045
            a.set_xlim(xmin - xpad, xmax + xpad)
            if row == 0:
                handles = [Line2D([], [], c='#414952', ls=STYLES[j], marker=MARKERS[j], mfc='#414952' if FILL[j] else 'white', mec='#414952', mew=0.8, ms=3.2, lw=1.2) for j in range(4)]
                a.legend(handles, [FULL[d] + ' (' + CODE[d] + ')' for d in dims], ncol=2, loc='lower left', bbox_to_anchor=(-0.02, 1.025), fontsize=5.8, frameon=False, handlelength=2.2, handletextpad=0.3, columnspacing=0.65, labelspacing=0.3, borderaxespad=0)
            deferred.append((a, curves, attr))
        a = ax(f, 148, y, 29, 26, '', f'{labels[i]}: graph-induced highest25% minus lowest25% discrepancy-sensitivity changes, all eight environmental dimensions, three relations after message removal')
        a._community_graph = True
        z = contrast[contrast.attribute.eq(attr)]
        lim = float(np.abs(z[['q25', 'q75']]).to_numpy().max()) * 1.06
        for (k, rel) in enumerate(REL[:3]):
            q = z[z.relation.eq(rel) & z.message_strength.eq(0)].set_index('dimension_code').reindex(DIM)
            for (di, r) in enumerate(q.itertuples()):
                yy = di + (k - 1) * 0.23
                a.plot([r.q25, r.q75], [yy, yy], c=RC[k], lw=0.8, alpha=0.85, ls=['-', '--', ':'][k])
                a.scatter(r.median, yy, s=13, fc=RC[k], ec='white', lw=0.35, marker=RM[k], zorder=4)
        zero(a)
        sym(a, threshold=0.1, ticks=[-10, -1, 0, 1, 10])
        a.set(xlim=(-lim, lim), ylim=(7.65, -0.65), yticks=range(8), yticklabels=[FULL[d] for d in DIM], xlabel='Contrast')
        a.tick_params(axis='y', length=0, pad=0.9)
        a.spines['left'].set_visible(False)
        if row == 0:
            a.legend([Line2D([], [], c=c, marker=RM[j], mfc=c, mec='white', mew=0.3, ms=3.1, lw=0.8, ls=['-', '--', ':'][j]) for (j, c) in enumerate(RC)], ['Adjacent', 'Road', 'Commute'], ncol=3, loc='lower left', bbox_to_anchor=(-0.06, 1.045), fontsize=5.8, frameon=False, handlelength=0.55, handletextpad=0.18, columnspacing=0.32, borderaxespad=0)
        f.text(2.6 / 180, 1 - (y + 13) / h, labels[i], fontsize=6.5, ha='center', va='center', rotation=90)
    f.text(68.5 / 180, 1 - 1.8 / h, 'Baseline gap sensitivity', ha='center', va='top', fontsize=7.1)
    f.text(68.5 / 180, 1 - 5.4 / h, 'pp per 0.1 gap rank', ha='center', va='top', fontsize=5.8)
    f.text(160.5 / 180, 1 - 1.8 / h, 'Graph-removal contrast', ha='center', va='top', fontsize=6.7)
    f.text(160.5 / 180, 1 - 5.4 / h, 'milli-pp per 0.1 gap rank', ha='center', va='top', fontsize=5.8)
    f.canvas.draw()
    for (a, curves, attr) in deferred:
        records = [gradient_line(a, z, j) for (j, z) in enumerate(curves)]
        tags = endpoint_labels(a, curves)
        mark_proof.append(dict(page=page, attribute=attr, profiles=records, end_labels=tags))
    stem = 'Graph_Socioeconomic21' if page == 1 else 'Graph_Demographic21'
    caption = (PREV / (stem + '_CAPTION.md')).read_text(encoding='utf8')
    save(f, OUT, stem, caption, pins, archetype='Gradient profiles with redundant marker/line/endpoint encoding; graph-removal contrasts', all13_attributes_across_two_plates=ATTR, displayed_attributes=[ATTR[i] for i in ids], all_eight_dimensions=True, baseline_profiles=len(ids) * 8, new_curve_fits=0, baseline_gradient_unit='pp per 0.1 gap rank', graph_contrast_unit='milli-pp per 0.1 gap rank', displayed_strengths=[0], all624_contrasts_retained_in_supplement=True, marker_styles=['filled circle', 'open square', 'filled triangle', 'open diamond'], curve_source_points_unchanged=True, ribbon_IQR_values_unchanged=True, ribbon_alpha=0.075, endpoint_labels='Abbreviated dimension labels with straight leaders; endpoints remain factual', marker_area_pt2=SIZES, colour='Retained red-blue community-percentile gradients; darker neutral improves contrast; relation hues unchanged')
(OUT / 'PROFILE_MARKS_QA.json').write_text(json.dumps(dict(profiles=mark_proof, total_profiles=sum((len(r['profiles']) for r in mark_proof)), new_training=0, new_inference=0), ensure_ascii=False, indent=2) + '\n', encoding='utf8')
print('Exported two redesigned community figures;104 profiles unchanged')
