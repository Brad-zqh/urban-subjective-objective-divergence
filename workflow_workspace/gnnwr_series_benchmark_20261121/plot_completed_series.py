"""Complete, source-checked GNNWR-family diagnostic plate, no partial release.

Reuses the project's approved V6 hexbin/count palette and Helvetica contract.
All 15 methods, every registered direction and all sealed predictions appear.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import hashlib, json, os, string, sys, subprocess
os.environ['MPLCONFIGDIR'] = _release_path('RUNTIME_ROOT', 'geo-mental-health-matplotlib-cache')
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from score_completed_series import metric
R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent / 'geo_approved_compositions_20261120'))
from publication_style import typography, export_pdf_svg
DIV = LinearSegmentedColormap.from_list('approved_v6', ['#3B4CC0', '#8DB0D5', '#F7F7F7', '#E6A6A1', '#B40426'])
BLUE = '#3B4CC0'
RED = '#B40426'
INK = '#30343B'
LABEL = {'MM': 'MM-GTGNNWR', 'MM_no_GTGNN': 'No graph messages', 'MM_no_GTNNWR': 'No neural ST weights', 'MM_no_D': 'No explicit D', 'MM_no_video': 'No video', 'MM_video_coverage_only': 'Video coverage only', 'MM_no_2020_fill': 'No 2020 GSV fill'}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    data_dir = R / 'scored'
    report = json.loads((data_dir / 'RESULTS.json').read_bytes())
    assert report['all_cases'] == 64 and len(report['models']) == 15
    raw = pd.read_parquet(data_dir / 'held_predictions.parquet')
    scores = pd.read_csv(data_dir / 'scores_by_case_subset.csv')
    assert raw.groupby('model').size().eq(42840).all() and scores.query("subset=='all'").groupby('model').size().eq(64).all()
    models = ['MM', 'GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR', 'OLS', 'Ridge', 'GWR', 'GTWR', 'MM_no_GTGNN', 'MM_no_GTNNWR', 'MM_no_D', 'MM_no_video', 'MM_video_coverage_only', 'MM_no_2020_fill']
    out = R / 'figures'
    out.mkdir(exist_ok=True)
    (width, height) = (180, 254)
    mpl.rcParams.update({'font.size': 5.5, 'axes.labelsize': 5.5, 'axes.linewidth': 0.4, 'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5})
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor='white')
    axes = []
    bars = []

    def ax(x, y, w, h, title):
        a = fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])
        index = len(axes)
        axes.append(a)
        a.spines[['top', 'right']].set_visible(False)
        a.spines[['left', 'bottom']].set_color('#64717D')
        a.tick_params(length=1.5, pad=1, width=0.4)
        a.text(-0.08, 1.06, string.ascii_lowercase[index], transform=a.transAxes, fontsize=8, weight='bold')
        a.set_title(title, loc='left', fontsize=6, weight='normal', pad=4, x=0.12)
        return a
    (lo, hi) = (0.0, 35.0)
    window_records = []
    (temp, ta) = plt.subplots()
    maximum = 1
    for model in models:
        z = raw.loc[raw.model == model]
        h = ta.hexbin(z.observed, z.predicted, gridsize=35, mincnt=1, extent=(lo, hi, lo, hi))
        maximum = max(maximum, h.get_array().max())
        h.remove()
    plt.close(temp)
    for (i, model) in enumerate(models):
        (row, col) = divmod(i, 5)
        a = ax(9 + 35 * col, 10 + 40 * row, 24, 24, LABEL.get(model, model))
        z = raw.loc[raw.model == model]
        image = a.hexbin(z.observed, z.predicted, gridsize=35, mincnt=1, extent=(lo, hi, lo, hi), cmap=DIV, norm=LogNorm(1, maximum), linewidths=0, rasterized=True)
        a.plot([lo, hi], [lo, hi], ls='--', color='#4A4A4A', lw=0.55)
        a.set(xlim=(lo, hi), ylim=(lo, hi), aspect='equal')
        mm = metric(z.observed.to_numpy(), z.predicted.to_numpy())
        a.text(0.025, 0.985, f"R² {mm['r2']:.2f}\nRMSE {mm['rmse']:.2f}\nMAE {mm['mae']:.2f}", transform=a.transAxes, ha='left', va='top', fontsize=5.5, bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=0.3))
        below = int((z.predicted < lo).sum())
        above = int((z.predicted > hi).sum())
        assert z.observed.between(lo, hi).all()
        window_records.append(dict(model=model, total=len(z), window_lower=lo, window_upper=hi, below=below, above=above, predicted_min=float(z.predicted.min()), predicted_max=float(z.predicted.max()), all_predictions_used_in_statistics=True))
        if below or above:
            a.text(0.98, 0.025, f'<0: {below}\n>35: {above}', ha='right', va='bottom', transform=a.transAxes, fontsize=5.5, color=INK)
        a.set_xticks([10, 20])
        a.set_yticks([10, 20])
        if col == 0:
            a.set_ylabel('Predicted (%)', labelpad=1)
        if row == 2:
            a.set_xlabel('Observed (%)', labelpad=1)
        cb = fig.colorbar(image, cax=a.inset_axes([1.025, 0, 0.045, 1]))
        bars.append(cb.ax)
        ticks = [v for v in [1, 10, 100, 1000] if v <= maximum]
        cb.set_ticks(ticks, labels=[f'$10^{{{int(np.log10(v))}}}$' for v in ticks])
        cb.ax.minorticks_off()
        cb.ax.tick_params(labelsize=5.5, length=1, pad=0.6)
        cb.outline.set_linewidth(0.3)
    compare = ['MM', 'GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR']
    colours = [RED, BLUE, '#6D85CE', '#8DB0D5', '#B4C8DF']
    styles = ['-', '--', '-.', ':', '-']
    yearly = scores[scores.subset.str.startswith('year_')].copy()
    yearly['year'] = yearly.subset.str[5:].astype(int)
    for (j, (field, title)) in enumerate([('rmse', 'Annual RMSE'), ('mae', 'Annual MAE'), ('r2', 'Annual R²'), ('mean_error', 'Annual mean error')]):
        a = ax(13 + j * 43, 133, 29, 28, title)
        for (model, c, ls) in zip(compare, colours, styles):
            z = yearly[yearly.model == model].groupby('year')[field]
            means = z.mean()
            a.plot(means.index, means, color=c, lw=0.9, ls=ls, marker='o', ms=1.5)
            if model == 'MM':
                a.fill_between(means.index, z.quantile(0.25), z.quantile(0.75), color=c, alpha=0.08, lw=0)
        a.set_xticks([2014, 2018, 2023], labels=['14', '18', '23'])
        a.set_xlabel('Year', labelpad=1)
        if field != 'r2':
            a.set_ylabel('pp', labelpad=1)
        if field in ('rmse', 'mae') and yearly.query('model in @compare')[field].max() > 3:
            a.set_yscale('log')
            a.set_yticks([1, 2, 5], labels=['1', '2', '5'])
            a.minorticks_off()
        if field == 'r2' and yearly.query('model in @compare').r2.min() < -5:
            a.set_yscale('asinh', linear_width=1)
            a.set_yticks([-50, -5, 0], labels=['-50', '-5', '0'])
            a.minorticks_off()
    fig.legend([Line2D([0], [0], c=c, lw=0.9, ls=ls) for (c, ls) in zip(colours, styles)], [LABEL.get(m, m) for m in compare], loc='upper center', bbox_to_anchor=(0.51, 1 - 168 / height), ncol=5, frameon=False, fontsize=5.5, columnspacing=0.9, handlelength=1.6)
    a = ax(37, 185, 45, 55, 'Direction RMSE')
    all_scores = scores.query("subset=='all'")
    for (j, model) in enumerate(models):
        values = all_scores[all_scores.model == model].sort_values('case').rmse.to_numpy()
        colour = RED if model == 'MM' else '#CF7486' if model.startswith('MM_') else '#719CC3'
        jitter = (np.arange(64) * 0.61803398875 % 1 - 0.5) * 0.45
        a.scatter(values, j + jitter, s=2.3, c=colour, alpha=0.38, lw=0)
        q = np.quantile(values, [0.25, 0.5, 0.75])
        a.plot(q[[0, 2]], [j, j], c=colour, lw=1.6)
        a.scatter(q[1], j, s=7, fc='white', ec=colour, lw=0.65, zorder=5)
    a.set(yticks=range(15), yticklabels=[LABEL.get(m, m) for m in models], ylim=(14.6, -0.6), xlabel='RMSE (pp)')
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0)
    if all_scores.rmse.max() > 5:
        a.set_xscale('log')
        a.set_xticks([1, 3, 10, 30, 100], labels=['1', '3', '10', '30', '100'])
        a.minorticks_off()
    a = ax(118, 185, 46, 55, 'Paired RMSE differences')
    pivot = all_scores.pivot(index='case', columns='model', values='rmse')
    others = models[1:]
    delta = pivot[others].subtract(pivot.MM, axis=0).T
    a.axvline(0, c='#99A5B1', lw=0.5, zorder=0)
    for (j, model) in enumerate(others):
        values = delta.loc[model].to_numpy()
        jitter = (np.arange(64) * 0.61803398875 % 1 - 0.5) * 0.45
        a.scatter(values, j + jitter, s=2.5, c=np.where(values >= 0, RED, BLUE), alpha=0.28, lw=0, rasterized=True)
        q = np.quantile(values, [0.25, 0.5, 0.75])
        colour = RED if q[1] >= 0 else BLUE
        a.plot(q[[0, 2]], [j, j], c=colour, lw=1.8)
        a.scatter(q[1], j, s=9, fc='white', ec=colour, lw=0.7, zorder=5)
    a.set(yticks=range(14), yticklabels=[LABEL.get(m, m) for m in others], ylim=(13.6, -0.6), xlabel='Comparator - MM RMSE (pp)')
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0)
    if np.max(abs(delta.to_numpy())) > 0.2:
        a.set_xscale('symlog', linthresh=0.01)
        candidates = [-100, -1, -0.01, 0, 0.01, 1, 100]
        bounds = a.get_xlim()
        ticks = [v for v in candidates if bounds[0] <= v <= bounds[1]]
        a.set_xticks(ticks, labels=[f'{v:g}' for v in ticks])
        a.minorticks_off()
    typography(fig)
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    outside = []
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text():
            b = t.get_window_extent(ren)
            if b.x0 < -0.6 or b.y0 < -0.6 or b.x1 > fig.bbox.x1 + 0.6 or (b.y1 > fig.bbox.y1 + 0.6):
                outside.append(t.get_text())
    assert not outside, outside
    for a in axes:
        letter = next((t for t in a.texts if t.get_fontweight() == 'bold'))
        assert letter.get_window_extent(ren).x1 < a._left_title.get_window_extent(ren).x0
    stem = out / 'GNNWR_Series_All_64_Directions'
    export_pdf_svg(fig, stem)
    plt.close(fig)
    pd.DataFrame(window_records).to_csv(out / 'SCATTER_WINDOW_AUDIT.csv', index=False)
    renderer = _release_path('ASSET_CACHE', 'user-cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe')
    subprocess.run([renderer, '-B', '-c', 'import pypdfium2 as p,sys; d=p.PdfDocument(sys.argv[1]); d[0].render(scale=600/72).to_pil().save(sys.argv[2]); d.close()', str(stem.with_suffix('.pdf')), str(stem.with_suffix('.png'))], check=True)
    meta = dict(panels=21, independent_colourbars=15, rectangular_heatmaps=0, models=15, directions=64, held_instances_per_model=42840, font='PDF standard Helvetica', width_mm=180, height_mm=254, overall_header=False, decorative_rules=False, clipping_text=outside, source_results_sha256=sha(data_dir / 'RESULTS.json'), source_predictions_sha256=sha(data_dir / 'held_predictions.parquet'), script_sha256=sha(__file__), design_source='Original approved project V6 red-blue logarithmic-count hexbin + 1:1 line, with paired-direction/all-year diagnostics matching Wu2021 Fig9/11 and Feng2026 Fig8.', scatter_statistics='Pooled repeated held-instance diagnostics; not the macro-direction primary estimand. All source predictions retained.', scatter_window='Fixed 0-35% on both axes. Below/above-window prediction counts appear in affected panels; all observations lie in the window. Full predictions, extrema and counts are supplied as source data; none removed from metrics or direction/annual summaries.', scatter_window_counts=window_records, annual_interval='Full-model empirical IQR across overlapping directions, not an independent-sample confidence interval.', colour_norm='Scatter count bars share LogNorm of all visible-window bin counts, not a quantile range. Direction RMSE uses log x when max>5; annual RMSE/MAE log y when max>3 and annual R2 asinh y when min<-5. Paired contrasts retain every direction and empirical IQR with symmetric-log x, linear threshold .01 pp. No diagnostic-summary observations omitted.', exports={ext: sha(stem.with_suffix('.' + ext)) for ext in ['pdf', 'svg', 'png']})
    (out / 'QA.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(meta, ensure_ascii=False))
if __name__ == '__main__':
    main()
