"""Author-reference radial bars, derived from complete frozen-checkpoint IG."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
from scipy.stats import rankdata
from matplotlib.patches import Patch
import fitz
SOURCE = RUN / 'postprocess/numeric_ig_20261127'
OUT = ROOT / 'figures/numeric_importance'
OUT.mkdir(parents=True, exist_ok=True)
receipt = json.loads((SOURCE / 'COMPLETE.json').read_bytes())
assert receipt['cases'] == 64 and receipt['checkpoint_replays'] == 192
protocol = json.loads((SOURCE / 'PROTOCOL.json').read_bytes())
features = protocol['features']
frames = []
pins = {str(SOURCE / 'PROTOCOL.json'): sha(SOURCE / 'PROTOCOL.json'), str(SOURCE / 'COMPLETE.json'): sha(SOURCE / 'COMPLETE.json')}
for path in sorted(SOURCE.glob('C*/ATTRIBUTIONS.npz')):
    rec = json.loads((path.parent / 'COMPLETE.json').read_bytes())
    assert sha(path) == rec['array_sha256']
    pins[str(path)] = sha(path)
    with np.load(path, allow_pickle=False) as z:
        for (j, meta) in enumerate(features):
            okay = z['support'][:, j]
            frames.append(pd.DataFrame(dict(case=path.parent.name, numeric_row=z['ids'][okay], year=z['years'][okay], feature_index=j, feature=meta['name'], group=meta['group'], contribution_pp=z['ig'][okay, j])))
long = pd.concat(frames, ignore_index=True)
long['absolute_contribution_pp'] = long.contribution_pp.abs()
assert long.case.nunique() == 64 and long.feature_index.nunique() == 29
source = OUT / 'source_data'
source.mkdir(exist_ok=True)
long.to_parquet(source / 'Numeric_Branch_Integrated_Gradients.parquet', index=False)
annual = long.groupby(['year', 'feature_index', 'feature', 'group'], as_index=False).agg(mean_absolute_pp=('absolute_contribution_pp', 'mean'), mean_signed_pp=('contribution_pp', 'mean'), held_instances=('numeric_row', 'size'), unique_tract_years=('numeric_row', 'nunique'))
annual['relative_max100'] = annual.groupby('year').mean_absolute_pp.transform(lambda z: z / z.max() * 100)
annual['importance_rank_percentile'] = annual.groupby('year').mean_absolute_pp.transform(lambda z: (rankdata(z) - 0.5) / len(z) * 100)
annual['share_percent'] = annual.mean_absolute_pp / annual.groupby('year').mean_absolute_pp.transform('sum') * 100
annual.to_csv(source / 'Annual_Importance29.csv', index=False)
pooled = long.groupby(['feature_index', 'feature', 'group'], as_index=False).agg(mean_absolute_pp=('absolute_contribution_pp', 'mean'), mean_signed_pp=('contribution_pp', 'mean'), held_instances=('numeric_row', 'size'), unique_tract_years=('numeric_row', 'nunique'))
pooled['share_percent'] = pooled.mean_absolute_pp / pooled.mean_absolute_pp.sum() * 100
pooled.to_csv(source / 'Pooled_Importance29.csv', index=False)
direction = long.groupby(['case', 'year', 'feature_index', 'feature', 'group'], as_index=False).absolute_contribution_pp.mean()
direction.to_csv(source / 'Direction_Year_Importance29.csv', index=False)
assert len(annual) == 290 and np.allclose(annual.groupby('year').share_percent.sum(), 100)
order = list(range(13, 21)) + list(range(21, 29)) + list(range(13))
groups = [('Shared level', order[:8], '51868A'), ('Perception gap', order[8:16], 'B88E51'), ('Community', order[16:], '8B7DA5')]
angles = {}
width = np.deg2rad((310 - 12) / 29)
cursor = np.deg2rad(25)
for (group, ids, colour) in groups:
    for j in ids:
        angles[j] = cursor + width / 2
        cursor += width
    cursor += np.deg2rad(6)
f = plt.figure(figsize=(180 / 25.4, 190 / 25.4))
f.patch.set_facecolor('white')
norm = Normalize(0, 100)
positions = [(3, 2), (94, 2), (3, 99), (94, 99)]
axes = []

def polar(index):
    (x, y) = positions[index]
    a = f.add_axes([x / 180, 1 - (y + 80) / 190, 80 / 180, 80 / 190], projection='polar')
    a.set_theta_offset(np.pi / 2)
    a.set_theta_direction(-1)
    a.set_ylim(0, 270)
    a.set_xticks([])
    a.set_yticks([])
    a.spines['polar'].set_visible(False)
    a.grid(False)
    axes.append(a)
    f.text((x - 1) / 180, 1 - (y + 3) / 190, chr(97 + index), fontsize=11, fontweight='bold', va='top')
    return a

def labels(a):
    for j in order:
        theta = angles[j]
        degrees = np.degrees(theta)
        rotation = 90 - degrees
        if 180 < degrees < 360:
            rotation += 180
            ha = 'right'
        else:
            ha = 'left'
        a.text(theta, 180, features[j]['name'], rotation=rotation, rotation_mode='anchor', ha=ha, va='center', fontsize=5.8, fontweight='bold' if features[j]['group'] == 'Perception gap' else 'normal', clip_on=False)

def category_bands(a):
    for (group, ids, colour) in groups:
        start = angles[ids[0]] - width / 2
        end = angles[ids[-1]] + width / 2
        a.bar((start + end) / 2, 6, bottom=64, width=end - start, color='#' + colour, ec='white', lw=0.3)
        label = {'Shared level': 'Level', 'Perception gap': 'Gap', 'Community': 'Community'}[group]
        steps = np.deg2rad(5.1)
        chars = np.linspace((start + end) / 2 - steps * (len(label) - 1) / 2, (start + end) / 2 + steps * (len(label) - 1) / 2, len(label))
        for (char, theta) in zip(label, chars):
            a.text(theta, 57, char, rotation=-np.degrees(theta), ha='center', va='center', fontsize=5.7, color='#' + colour, fontweight='bold')
bar_records = []
for (panel, (group, ids, colour)) in enumerate([groups[1], groups[0], groups[2]]):
    a = polar(panel)
    q = pooled[pooled.group.eq(group)].set_index('feature_index')
    ids = q.sort_values('mean_absolute_pp', ascending=False).index.tolist()
    q['relative_max100'] = q.mean_absolute_pp / q.mean_absolute_pp.max() * 100
    q['rank'] = (rankdata(q.mean_absolute_pp) - 0.5) / len(q) * 100
    local_width = np.deg2rad(310 / len(ids))
    local_angles = {j: np.deg2rad(25) + (k + 0.5) * local_width for (k, j) in enumerate(ids)}
    a.bar(np.deg2rad(180), 6, bottom=64, width=np.deg2rad(310), color='#' + colour, ec='white', lw=0.3)
    for r in [72, 97, 122, 147, 172]:
        theta = np.linspace(np.deg2rad(23), np.deg2rad(337), 600)
        a.plot(theta, np.repeat(r, len(theta)), c='#DCE1E3', lw=0.35, zorder=0)
        a.text(0, r, str(r - 72), ha='center', va='center', fontsize=5.2, color='#58636A')
    for j in ids:
        v = q.loc[j]
        theta = local_angles[j]
        a.bar(theta, v.relative_max100, bottom=72, width=local_width * 0.67, color=DIV(norm(v['rank'])), ec='white', lw=0.25, zorder=2)
        degrees = np.degrees(theta)
        rotation = 90 - degrees
        ha = 'left'
        if 180 < degrees < 360:
            rotation += 180
            ha = 'right'
        label = features[j]['name']
        label = label.replace(' ', '\n', 1) if len(label) > 11 and ' ' in label else label
        a.text(theta, 184, label, rotation=rotation, rotation_mode='anchor', ha=ha, va='center', fontsize=6.5, fontweight='bold' if group == 'Perception gap' else 'normal', clip_on=False)
        bar_records.append(dict(panel=chr(97 + panel), group=group, feature=features[j]['name'], raw_pp=v.mean_absolute_pp, length_max100=v.relative_max100, rank_percentile=v['rank']))
    centre = {'Perception gap': 'Perception\ngaps', 'Shared level': 'Shared\nlevels', 'Community': 'Community\nattributes'}[group]
    a.text(0, 0, centre, ha='center', va='center', fontsize=7.1, fontweight='bold')
    a.text(np.pi, 36, f'Max = {q.mean_absolute_pp.max():.3f} pp', ha='center', va='center', fontsize=5.6)
    a.text(0, 205, 'Bar length\nmax = 100', ha='center', va='center', fontsize=5.5, color='#394750')
a = polar(3)
for (ring, year) in enumerate(range(2014, 2024)):
    q = annual[annual.year.eq(year)].set_index('feature_index')
    inner = 45 + 12.5 * ring
    for j in order:
        a.bar(angles[j], 12.1, bottom=inner, width=width * 0.94, color=DIV(norm(q.loc[j].importance_rank_percentile)), ec='white', lw=0.22)
    a.text(0, inner + 6.1, str(year), ha='center', va='center', fontsize=5.1)
labels(a)
a.text(0, 0, 'Annual\nranks', ha='center', va='center', fontsize=7.3, fontweight='bold')
for (panel, (x, y)) in enumerate(positions):
    ca = f.add_axes([(x + 8) / 180, 1 - (y + 85) / 190, 64 / 180, 1.5 / 190])
    c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=ca, orientation='horizontal')
    c.set_ticks([0, 50, 100])
    c.ax.tick_params(labelsize=5.6, length=1, pad=0.7)
    c.set_label('Within-group importance rank (%)' if panel < 3 else 'Within-year importance rank (%)', fontsize=5.8, labelpad=0.6)
    c.outline.set_linewidth(0.3)
pd.DataFrame(bar_records).to_csv(source / 'Radial_Bar_Values.csv', index=False)
helvetica.apply(f)
f.canvas.draw()
renderer = f.canvas.get_renderer()
outside = []
for artist in f.findobj(mpl.text.Text):
    if not artist.get_visible() or not artist.get_text().strip():
        continue
    bbox = artist.get_window_extent(renderer)
    if bbox.x0 < -0.5 or bbox.y0 < -0.5 or bbox.x1 > f.bbox.width + 0.5 or (bbox.y1 > f.bbox.height + 0.5):
        outside.append(artist.get_text())
assert not outside, outside
stem = 'Numeric_Importance_Radial4'
f.savefig(OUT / (stem + '.pdf'), facecolor='white')
f.savefig(OUT / (stem + '.svg'), facecolor='white')
f.savefig(OUT / (stem + '.png'), dpi=600, facecolor='white')
f.savefig(OUT / (stem + '_preview.png'), dpi=180, facecolor='white')
caption = 'Feature contributions to mental-distress predictions. a–c, Radial bars summarize eight perception discrepancies, eight shared environmental levels and13community attributes, respectively. Bar length is the pooled mean absolute integrated-gradient contribution divided by the largest contribution within that feature group and multiplied by100. Each centre reports the group maximum in percentage points, allowing its absolute scale to be recovered. Bars are ordered by contribution, and colour denotes within-group importance rank. d, Ten annual rings show all29features from2014at the inside to2023at the outside; colour denotes importance rank among all29features within each year. Bold environmental labels identify perception discrepancies; the other environmental sector represents shared levels and the remaining sector community attributes. Blue indicates lower rank and red higher rank, without encoding an effect sign. Contributions are calculated from all64saved development directions and three-seed ensembles, conditional on factual source context, video, relation messages, geometry, year, support flags and ridge anchors. Unsupported environmental features retain their factual input and are excluded from that feature’s summary denominator. Source Data retain raw contributions, support counts and integration checks. Conditional numeric-branch attributions are distinct from local discrepancy sensitivities and causal intervention effects.'
(OUT / (stem + '_CAPTION.md')).write_text(caption, encoding='utf8')
with fitz.open(OUT / (stem + '.pdf')) as doc:
    fonts = sorted({row[3] for row in doc[0].get_fonts()})
    assert all(('Helvetica' in s for s in fonts)), fonts
qa = dict(data_axes=4, primary_panels=4, panels=4, panel_kind='statistical data axes', width_mm=180, height_mm=190, features=29, years=list(range(2014, 2024)), checkpoint_replays=192, held_instances=42840, groups=[g[0] for g in groups], reference='Author supplied grouped radial feature-importance figure; four panels are intentional, no repeated axes added', importance='Frozen-checkpoint conditional numeric integrated gradients, not coefficient heatmap or SHAP', bar_encoding='Actual pooled mean absolute contribution scaled to within-group maximum100; group maximumpp shown', colour_encoding='Within-group rank for bars; within-year rank among29features for annual rings; unsigned', source_manifest=pins, pdf_fonts=fonts, plot_code_sha256=sha(__file__), new_health_training=0, held_targets_opened=False, maximum_completeness_pp=max((s['completeness_pp'] for c in receipt['records'] for s in c['seeds'])), text_outside=[])
(OUT / (stem + '_QA.json')).write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding='utf8')
plt.close(f)
print(json.dumps(dict(output=str(OUT), panels=4, top_features=pooled.nlargest(5, 'mean_absolute_pp')[['feature', 'group', 'mean_absolute_pp']].to_dict('records'))))
