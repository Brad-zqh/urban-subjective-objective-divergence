"""Complementary seven-arm diagnostics: densities,full residual ECDFs and time."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
from matplotlib.colors import LogNorm
OUT = ROOT / 'figures/calibration'
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / 'source_data/benchmark'
paths = [DATA / 'SourceData_Held_Predictions.parquet', DATA / 'SourceData_Annual_Direction_Means.csv']
pins = {str(p): sha(p) for p in paths}
pred = pd.read_parquet(paths[0])
annual = pd.read_csv(paths[1])
models = ['OLS', 'MM_no_GTGNN', 'MM_no_GTNNWR', 'MM_no_D', 'MM_no_video', 'MM_video_coverage_only', 'MM_no_2020_fill']
labels = ['OLS', 'No graph', 'No ST weighting', 'No discrepancy', 'No video', 'Video coverage only', 'No 2020 fill']
(probe, pa) = plt.subplots()
maximum = 1.0
for model in models:
    q = pred[pred.model.eq(model)]
    inside = q.observed.between(0, 35) & q.predicted.between(0, 35)
    h = pa.hexbin(q.loc[inside, 'observed'], q.loc[inside, 'predicted'], gridsize=30, mincnt=1, extent=(0, 35, 0, 35))
    maximum = max(maximum, float(h.get_array().max()))
    h.remove()
plt.close(probe)
norm = LogNorm(1, maximum)
f = fig(225)
f._target_height_mm = 225
stats = []
for (i, (model, name)) in enumerate(zip(models, labels)):
    y = 11 + 29 * i
    q = pred[pred.model.eq(model)]
    obs = q.observed.to_numpy()
    est = q.predicted.to_numpy()
    e = est - obs
    inside = (obs >= 0) & (obs <= 35) & (est >= 0) & (est <= 35)
    a = ax(f, 12, y, 23, 23, name, 'Complete held calibration; full pooled metrics and explicit display tails')
    a.hexbin(obs[inside], est[inside], gridsize=30, mincnt=1, extent=(0, 35, 0, 35), cmap=DIV, norm=norm, linewidths=0, rasterized=True)
    a.plot([0, 35], [0, 35], c='#333', ls='--', lw=0.5)
    a.set(xlim=(0, 35), ylim=(0, 35), xticks=[0, 15, 30], yticks=[0, 15, 30])
    a.set_box_aspect(1)
    r2 = 1 - (e * e).sum() / ((obs - obs.mean()) ** 2).sum()
    rmse = np.sqrt((e * e).mean())
    mae = abs(e).mean()
    outside = int((~inside).sum())
    a.text(0.03, 0.97, f'R² {r2:.3f}\nRMSE {rmse:.2f}\nMAE {mae:.2f}', ha='left', va='top', transform=a.transAxes, fontsize=5.3, bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.2))
    if outside:
        a.text(0.98, 0.03, f'{outside} outside', ha='right', va='bottom', transform=a.transAxes, fontsize=5.2)
    c = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=a.inset_axes([1.045, 0, 0.055, 1]))
    c.set_ticks([1, 10, 100, 1000])
    c.ax.yaxis.set_major_formatter(FuncFormatter(lambda z, _: f'{z:g}'))
    c.ax.tick_params(labelsize=5.3, length=0.6, pad=0.4)
    c.outline.set_linewidth(0.3)
    c.minorticks_off()
    c.ax.set_title('Count', fontsize=5.3, pad=2)
    f._bars += 1
    a.set_ylabel('Predicted (%)')
    if i == 6:
        a.set_xlabel('Observed (%)')
    else:
        a.tick_params(axis='x', labelbottom=False)
    a = ax(f, 73, y, 37, 23, name + ' · residuals', 'Every held signed residual in an empirical cumulative distribution; no tail clipping')
    se = np.sort(e)
    a.plot(se, np.arange(1, len(se) + 1) / len(se), c=BLUE, lw=1)
    zero(a)
    sym(a, threshold=0.2, ticks=[-10, -1, 0, 1, 10])
    a.set(xlim=(min(-0.1, se[0] * 1.03), max(0.1, se[-1] * 1.03)), ylim=(0, 1.02), yticks=[0, 0.5, 1], ylabel='Cumulative fraction')
    a.legend([Line2D([], [], c=BLUE, lw=1)], ['All held residuals'], loc='lower right', frameon=False, fontsize=5.2, handlelength=0.8)
    if i == 6:
        a.set_xlabel('Predicted − observed (pp)')
    else:
        a.tick_params(axis='x', labelbottom=False)
    a = ax(f, 134, y, 37, 23, name + ' · annual error', 'All ten annual equal-direction mean RMSE and MAE values')
    an = annual[annual.model.eq(model)].sort_values('year')
    a.plot(an.year, an.rmse, c=RED, lw=1, marker='o', ms=1.8, label='RMSE')
    a.plot(an.year, an.mae, c=BLUE, lw=0.9, ls='--', marker='s', ms=1.5, label='MAE')
    a.set(xlim=(2013.6, 2023.4), xticks=[2014, 2019, 2023], xticklabels=['14', '19', '23'], ylabel='Error (pp)')
    a.legend(ncol=2, loc='upper left', frameon=False, fontsize=5.3, handlelength=0.9, columnspacing=0.6)
    if i == 6:
        a.set_xlabel('Year')
    else:
        a.tick_params(axis='x', labelbottom=False)
    stats.append(dict(model=model, n=len(q), pooled_r2=r2, pooled_rmse=rmse, pooled_mae=mae, outside_display=outside, residual_min=float(se[0]), residual_max=float(se[-1])))
table(OUT, 'Calibration_And_Complete_Residual_Support.csv', pd.DataFrame(stats))
caption = 'Complementary eight-domain calibration,residual and annual diagnostics. Seven rows retain OLS and the six single-component comparison arms. Left: pooled held observed–predicted density with independent logarithmic count bars,1:1lines and R²,RMSE and MAE calculated on all42,840held instances per arm. Values outside the0–35%display are counted and retained in the metrics. Middle: complete signed-residual empirical cumulative distributions,with symmetric-logarithmic horizontal scales linear within0.2percentage point and no tail removal. Right: all ten annual equal-direction mean RMSE and MAE values. The64directions overlap; annual metrics summarize32direction records per year. These are new eight-domain fits,and are separate from the independent actual-frame F1 experiment.'
save(f, OUT, 'Calibration_Eight_Domains21', caption, pins, new8_models=7, data_axes=21, held_records_per_model=42840, complete_residual_tails=True, count_range=[1, maximum])
