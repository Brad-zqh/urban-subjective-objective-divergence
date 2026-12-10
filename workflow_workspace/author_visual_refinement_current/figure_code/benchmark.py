def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import sys, os
V = Path(__file__).resolve().parent.parent
X = Path(_release_path('STUDY_WORKSPACE', 'video8_alignment_20261208'))
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), MPLCONFIGDIR=_release_path('RUNTIME_ROOT', 'geo_visual_refine_mpl'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MKL_THREADING_LAYER='SEQUENTIAL')
sys.path.insert(0, str(X / 'figure_code'))
sys.path.insert(0, str(V / 'figure_code'))
import editorial_common as ec
ec.ROOT = V / 'figures'
'Case ranks, retained density calibration and annual component responses.'
from editorial_common import *
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from low_memory_export import activate
activate()
from scipy.stats import rankdata
from matplotlib.colors import LogNorm
OUT = ROOT / 'figures/benchmark'
OUT.mkdir(parents=True, exist_ok=True)
V = Path(_release_path('PROJECT_ROOT', 'figures/video8_alignment_current/source_data/benchmark'))
names = ['SourceData_Held_Predictions.parquet', 'SourceData_All_Direction_Metrics.csv', 'SourceData_All_Annual_Direction_Metrics.csv', 'SourceData_Scatter_Display_Support.csv']
files = [V / n for n in names]
pins = {str(p): sha(p) for p in files}
pred = pd.read_parquet(files[0])
metrics = pd.read_csv(files[1])
annual = pd.read_csv(files[2])
pooled = pd.read_csv(files[3]).set_index('model')
models = ['MM', 'Ridge', 'GTWR', 'OLS', 'GWR', 'GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR', 'MM_no_GTGNN', 'MM_no_GTNNWR', 'MM_no_D', 'MM_no_video', 'MM_video_coverage_only', 'MM_no_2020_fill']
labels = ['MM-GTGNNWR', 'Ridge', 'GTWR', 'OLS', 'GWR', 'GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR', 'No graph', 'No ST weights', 'No discrepancy', 'No video', 'Coverage only', 'No completion']
label = dict(zip(models, labels))
assert len(metrics) == 960 and len(pred) == 642600
f = fig(262)
f._target_height_mm = 262
f._letter_offset_mm = 1.2
rank_rows = []
ranknorm = Normalize(1, 15)
for (col, (metric, name)) in enumerate([('rmse', 'RMSE'), ('mae', 'MAE'), ('r2', 'R²')]):
    a = ax(f, 23 + 56 * col, 7, 32, 32, name + ' ranks', 'All15methods and all64direction ranks for ' + name)
    wide = metrics.pivot(index='case', columns='model', values=metric).reindex(columns=models)
    ranks = rankdata(wide.to_numpy() * (1 if metric != 'r2' else -1), method='average', axis=1)
    for (row, model) in enumerate(models):
        (values, count) = np.unique(ranks[:, row], return_counts=True)
        (lo, hi) = np.quantile(ranks[:, row], [0.25, 0.75])
        a.plot([lo, hi], [row, row], c='#7A8794', lw=0.85, alpha=0.75, zorder=1)
        a.scatter(values, np.repeat(row, len(values)), s=65 * count / 64, c=values, cmap=DIV, norm=ranknorm, ec='white', lw=0.25, zorder=2)
        mean = float(ranks[:, row].mean())
        a.scatter(mean, row, s=10, marker='D', fc='#202730', ec='white', lw=0.3, zorder=4)
        rank_rows.extend((dict(metric=metric, model=model, case=str(case), rank=float(v)) for (case, v) in zip(wide.index, ranks[:, row])))
    a.set(xlim=(0.5, 15.5), ylim=(14.65, -0.65), xticks=[1, 5, 10, 15], yticks=range(15), yticklabels=labels, xlabel='Rank (1 = best)', ylabel='Model')
    a.tick_params(axis='y', length=0, pad=0.5, labelsize=5.3)
    a.tick_params(axis='x', labelsize=5.4)
    a.spines['left'].set_visible(False)
    a.legend([Line2D([], [], marker='o', c='#7F97C5', ls='', ms=2.8), Line2D([], [], marker='D', c='#7A8794', mfc='#202730', lw=0.85, ms=2.4)], ['Frequency', 'Mean + middle 50%'], ncol=1, loc='upper left', bbox_to_anchor=(-0.03, -0.22), frameon=False, fontsize=5.2, handlelength=1.2, handletextpad=0.3, labelspacing=0.3)
    c = f.colorbar(mpl.cm.ScalarMappable(norm=ranknorm, cmap=DIV), cax=a.inset_axes([1.06, 0, 0.055, 1]))
    c.set_ticks([1, 8, 15])
    c.ax.tick_params(labelsize=5.2, length=0.5, pad=0.5)
    c.ax.set_title('Rank', fontsize=5.2, pad=2)
    c.outline.set_linewidth(0.3)
    f._bars += 1
calibrated = ['MM', 'Ridge', 'OLS', 'GWR', 'GTWR', 'GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR']
maximum = 1
marginal_bins = np.linspace(0, 35, 22)
marginal_sources = []
(probe, pa) = plt.subplots()
for model in calibrated:
    z = pred[pred.model.eq(model)]
    keep = z.observed.between(0, 35) & z.predicted.between(0, 35)
    h = pa.hexbin(z.loc[keep, 'observed'], z.loc[keep, 'predicted'], gridsize=35, extent=(0, 35, 0, 35), mincnt=1)
    maximum = max(maximum, float(h.get_array().max()))
    h.remove()
    for column in ['observed', 'predicted']:
        (counts, _) = np.histogram(z[column], bins=marginal_bins)
        maximum = max(maximum, float(counts.max()))
        marginal_sources.extend((dict(model=model, variable=column, bin_left=float(lo), bin_right=float(hi), count=int(count)) for (lo, hi, count) in zip(marginal_bins[:-1], marginal_bins[1:], counts)))
plt.close(probe)
maximum = float(10 ** np.ceil(np.log10(maximum)))
densitynorm = LogNorm(1, maximum)
supports = {}
for (i, model) in enumerate(calibrated):
    a = ax(f, 23 + 56 * (i % 3), 62 + 38 * (i // 3), 25, 25, '', 'Pooled observed–predicted calibration for ' + model)
    z = pred[pred.model.eq(model)]
    keep = z.observed.between(0, 35) & z.predicted.between(0, 35)
    h = a.hexbin(z.loc[keep, 'observed'], z.loc[keep, 'predicted'], gridsize=35, extent=(0, 35, 0, 35), mincnt=1, cmap=DIV, norm=densitynorm, linewidths=0, rasterized=False)
    a.plot([0, 35], [0, 35], c='#252C35', ls='--', lw=0.6)
    r = pooled.loc[model]
    a.text(0.04, 0.97, f'R² = {r.pooled_r2:.3f}\nRMSE = {r.pooled_rmse:.2f} pp\nMAE = {r.pooled_mae:.2f} pp', transform=a.transAxes, va='top', fontsize=5.2, linespacing=1.08, bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.15))
    a.text(0.97, 0.04, label[model], transform=a.transAxes, ha='right', va='bottom', fontsize=5.9, fontweight='normal', bbox=dict(fc='white', ec='none', alpha=0.92, pad=0.2))
    outside = int((~keep).sum())
    if outside:
        a.text(0.97, 0.18, f'{outside:,} outside', transform=a.transAxes, ha='right', fontsize=5.1, bbox=dict(fc='white', ec='none', alpha=0.9, pad=0.1))
    a.set(xlim=(0, 35), ylim=(0, 35), xticks=[0, 15, 30], yticks=[0, 15, 30], xlabel='Observed (%)', ylabel='Predicted (%)')
    a.set_box_aspect(1)
    a.tick_params(labelsize=5.4, pad=0.6)
    top = a.inset_axes([0, 1.035, 1, 0.1])
    right = a.inset_axes([1.035, 0, 0.1, 1])
    for (marginal, column, horizontal) in [(top, 'observed', False), (right, 'predicted', True)]:
        (count, _) = np.histogram(z[column], bins=marginal_bins)
        centres = (marginal_bins[1:] + marginal_bins[:-1]) / 2
        width = np.diff(marginal_bins)
        if horizontal:
            for (centre, value, binwidth) in zip(centres, count, width):
                if value:
                    rgba = DIV(np.linspace(0, 1, 256))[None, :, :]
                    marginal.imshow(rgba, extent=(0, value, centre - binwidth * 0.34, centre + binwidth * 0.34), origin='lower', aspect='auto', interpolation='none', rasterized=False)
            marginal.set(ylim=(0, 35), xlim=(0, maximum * 1.03), xticks=[], yticks=[])
        else:
            for (centre, value, binwidth) in zip(centres, count, width):
                if value:
                    rgba = DIV(np.linspace(0, 1, 256))[:, None, :]
                    marginal.imshow(rgba, extent=(centre - binwidth * 0.34, centre + binwidth * 0.34, 0, value), origin='lower', aspect='auto', interpolation='none', rasterized=False)
            marginal.set(xlim=(0, 35), ylim=(0, maximum * 1.03), xticks=[], yticks=[])
        marginal.tick_params(length=1, pad=0.4)
        marginal.spines[['top', 'right']].set_visible(False)
        marginal.spines['left' if horizontal else 'bottom'].set_visible(False)
        marginal.set_axis_off()
    c = f.colorbar(h, cax=a.inset_axes([1.205, 0, 0.052, 1]))
    c.set_ticks([1, 100, maximum])
    c.ax.set_yticklabels(['1', '100', f'{maximum / 1000:.0f}k'])
    c.ax.tick_params(labelsize=5.1, length=0.5, pad=0.5)
    c.ax.set_title('Count', fontsize=5.2, pad=2)
    c.outline.set_linewidth(0.3)
    c.minorticks_off()
    f._bars += 1
    supports[model] = dict(total=len(z), inside=int(keep.sum()), outside=outside)
base = annual[annual.model.eq('MM')][['case', 'year', 'rmse']].rename(columns={'rmse': 'full_rmse'})
yearnorm = Normalize(2014, 2023)
contrasts = []
for (i, model) in enumerate(models[9:]):
    a = ax(f, 15 + 56 * (i % 3), 190 + 35 * (i // 3), 40, 20, label[model], 'Annual paired RMSE response to ' + label[model])
    z = annual[annual.model.eq(model)].merge(base, on=['case', 'year'], validate='one_to_one')
    z['difference'] = z.rmse - z.full_rmse
    assert len(z) == 320
    q = z.groupby('year').difference.agg(mean='mean', q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)).reset_index()
    a.scatter(z.year, z.difference, c=z.year, cmap=DIV, norm=yearnorm, s=3.2, alpha=0.24, lw=0, rasterized=False)
    if float(q.q75.max()) > float(q.q25.min()):
        gradient_band(a, q.year, q.q25, q.q75, q.year, yearnorm, 0.2)
    gradient_line(a, q.year, q['mean'], yearnorm, by='x', lw=1.45)
    a.vlines(q.year, q.q25, q.q75, colors=DIV(yearnorm(q.year.to_numpy())), lw=0.65, alpha=0.85, zorder=2)
    a.scatter(q.year, q['mean'], s=14, fc='white', ec=DIV(yearnorm(q.year.to_numpy())), lw=0.75, zorder=4)
    zero(a, 'y')
    a.set_yscale('symlog', linthresh=0.01, linscale=0.8)
    a.set(xlim=(2013.6, 2023.4), xticks=[2014, 2019, 2023], xlabel='Year', ylabel='ΔRMSE (pp)')
    a.yaxis.set_major_locator(MaxNLocator(3))
    a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    a.minorticks_off()
    a.tick_params(labelsize=5.3, pad=0.5)
    contrasts.append(z.assign(comparator=model))
f.text(0.5, 1 - 180 / 262, 'Component removal: ΔRMSE > 0 favours the full model', ha='center', va='center', fontsize=6.6)
f.legend([Line2D([], [], c='#333', marker='o', mfc='white', mec='#333', lw=1, ms=3), Patch(fc='#9DB2D3', alpha=0.25)], ['Annual mean', 'Middle 50% across directions'], ncol=2, loc='lower center', bbox_to_anchor=(0.5, 0.003), frameon=False, fontsize=5.8, handlelength=1.3)
table(OUT, 'All15_Case_Ranks.csv', pd.DataFrame(rank_rows))
table(OUT, 'Annual_Paired_Ablation_Contrasts.csv', pd.concat(contrasts))
table(OUT, 'Calibration_Marginal_Counts.csv', pd.DataFrame(marginal_sources))
assert len(f._roles) == 18
caption = 'Model performance and component contributions. a–c, Direction-specific ranks of all15methods for RMSE,MAE and R²; lower ranks indicate better performance. Dot area is the fraction of64directions at each rank; black diamonds show mean rank and grey segments the empirical middle50%of direction ranks. Raw metric values appear in Table1. d–l, Observed–predicted density calibration with observed-value histograms above and predicted-value histograms at right. Histograms and hexagons share a common logarithmic count colour scale; bar lengths show bin counts. Model names appear at lower right, with1:1lines and pooled metrics across42,840held instances per model. Each marginal retains every value of its own variable within0–35%; values outside the display window remain in the reported metrics and Source Data. m–r, Annual paired RMSE changes after removing or replacing each model component. Small points show direction–year comparisons; open markers and curves show annual means, and vertical intervals and ribbons show the empirical middle50%. Positive ΔRMSE favours the complete model. Colour progresses from2014blue to2023red. All main axes retain their own labels and units.'
caption = caption.replace('Histograms and hexagons share a common logarithmic count colour scale; bar lengths show bin counts.', 'The right-hand logarithmic count scale applies to hexagons. Histogram bar lengths show bin counts, with blue–white–red fills running from each bar base to its endpoint.')
caption = caption.replace('Raw metric values appear in Table1.', 'Raw metric values appear in Supplementary Table 11.')
save(f, OUT, 'Benchmark_Native15', caption, pins, data_axes=18, models=15, direction_metrics=960, calibration_support=supports, rank_observations=2880, annual_component_observations=1920, all_axis_labels=True, new_training=False, new_primary_scoring=False, main_model_public_label='MM-GTGNNWR', marginal_colour_encoding='Blue–white–red relative position from each bar base to its endpoint; count is bar length', hexagon_colour_encoding='Common logarithmic count scale')
