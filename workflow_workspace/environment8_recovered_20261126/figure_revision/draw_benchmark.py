"""Fifteen native-size evidence panels with square calibration axes."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
from matplotlib.ticker import NullLocator
import ast
s = importlib.util.spec_from_file_location('released_calibration', R / 'figures/benchmark/rich_helpers.py')
old = importlib.util.module_from_spec(s)
s.loader.exec_module(old)
OUT = ROOT / 'figures/benchmark'
OUT.mkdir(parents=True, exist_ok=True)
V = ROOT / 'source_data/benchmark'
names = ['SourceData_Held_Predictions.parquet', 'SourceData_All_Direction_Metrics.csv', 'SourceData_Official_Model_Summary.csv', 'SourceData_All_Paired_RMSE.csv', 'SourceData_Annual_Direction_Means.csv', 'SourceData_Error_Survival.csv', 'SourceData_Scatter_Display_Support.csv']
files = [V / n for n in names]
pins = {str(p): sha(p) for p in files}
pred = pd.read_parquet(files[0])
metrics = pd.read_csv(files[1])
official = pd.read_csv(files[2]).set_index('model')
paired = pd.read_csv(files[3])
annual = pd.read_csv(files[4])
tails = pd.read_csv(files[5])
pooled = pd.read_csv(files[6]).set_index('model')
models = old.MODELS
labels = old.LABELS
codes = dict(zip(models, ['Full', 'Rdg', 'GTW', 'OLS', 'GWR', 'GNN', 'GTN', 'GCN', 'GTC', '−G', '−ST', '−D', '−AV', 'Cov', '−Fill']))
assert len(pred) == 642600 and len(metrics) == 960
f = fig(170)
f._guides = {}
a = ax(f, 24, 6, 43, 48, 'Complete benchmark', 'All15models ×64directions; complete RMSE, median/IQR and primary mean')
for (i, model) in enumerate(models):
    v = metrics.loc[metrics.model.eq(model), 'rmse'].to_numpy()
    c = RED if model == 'MM' else '#718DAE'
    a.scatter(v, i + (np.arange(64) * 0.61803398875 % 1 - 0.5) * 0.35, s=4.2, c=c, alpha=0.5, lw=0)
    q = np.quantile(v, [0.25, 0.5, 0.75])
    a.plot(q[[0, 2]], [i, i], c=c, lw=0.9)
    a.scatter(q[1], i, s=8, fc='white', ec=c, lw=0.5, zorder=3)
    a.scatter(official.loc[model, 'mean_rmse'], i, s=11, marker='D', c=c, ec='white', lw=0.25, zorder=4)
a.set(xscale='log', xlim=(metrics.rmse.min() * 0.9, metrics.rmse.max() * 1.1), ylim=(14.65, -0.65), yticks=range(15), yticklabels=[labels[m] for m in models], xlabel='Direction RMSE (pp)')
a.set_xscale('function', functions=(lambda x: np.arcsinh((np.asarray(x) - 1.4) / 0.22), lambda z: 1.4 + 0.22 * np.sinh(z)))
a.set_xticks([1, 1.5, 2, 5, 20, 100], labels=['1', '1.5', '2', '5', '20', '100'])
a.set_xlabel('RMSE (pp; asinh scale)')
a.xaxis.set_minor_locator(NullLocator())
a.spines['left'].set_visible(False)
a.tick_params(axis='y', length=0, labelsize=5.2)
family = ['MM', 'Ridge', 'GTWR', 'OLS', 'GWR']
sty = {'MM': (RED, '-'), 'Ridge': (BLUE, '-'), 'GTWR': ('#6C99BD', '--'), 'OLS': ('#A59BA3', ':'), 'GWR': ('#7C8995', '-.')}
for (i, (metric, title)) in enumerate([('rmse', 'Annual RMSE'), ('mae', 'Annual MAE'), ('r2', 'Annual R²')]):
    (x, y) = [(84, 6), (136, 6), (84, 37)][i]
    a = ax(f, x, y, 35, 20, title, 'Predefined MM plus4classical methods; all neural diagnostics in SI17')
    for model in family:
        q = annual[annual.model.eq(model)].sort_values('year')
        (c, ls) = sty[model]
        a.plot(q.year, q[metric], c=c, ls=ls, lw=1.15 if model in ['MM', 'Ridge'] else 0.85, marker='o' if model in ['MM', 'Ridge'] else None, ms=1.5)
    a.set(xlim=(2013.6, 2023.4), xticks=[2014, 2019, 2023], xticklabels=['14', '19', '23'])
    a.yaxis.set_major_locator(MaxNLocator(2))
    if i == 2:
        a.set_xticks([2014, 2019, 2023], labels=['2014', '2019', '2023'])
    else:
        a.tick_params(axis='x', labelbottom=False)
(_probe, _pa) = plt.subplots()
_maximum = 1.0
for _m in ['MM', 'Ridge', 'GWR', 'GTWR', 'GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR']:
    _v = pred[pred.model.eq(_m)]
    _mask = _v.observed.between(0, 35) & _v.predicted.between(0, 35)
    _h = _pa.hexbin(_v.loc[_mask, 'observed'], _v.loc[_mask, 'predicted'], gridsize=35, extent=(0, 35, 0, 35), mincnt=1)
    _maximum = max(_maximum, float(_h.get_array().max()))
    _h.remove()
plt.close(_probe)
old.DENSITY_MAX = _maximum
_tree = ast.parse(Path(old.__file__).read_text(encoding='utf8'))
for _name in ['density_bar', 'calibration']:
    _node = next((_n for _n in _tree.body if isinstance(_n, ast.FunctionDef) and _n.name == _name))
    _source = ast.get_source_segment(Path(old.__file__).read_text(encoding='utf8'), _node).replace('1590', 'DENSITY_MAX')
    exec(compile(_source, str(old.__file__), 'exec'), old.__dict__)
support = {}
for (i, model) in enumerate(['MM', 'Ridge', 'GWR', 'GTWR', 'GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR']):
    a = ax(f, 12 + 42 * (i % 4), 70 + 38 * (i // 4), 27, 27, labels[model], 'Square pooled observed-predicted density, all42840held instances, explicit overflow')
    r = pooled.loc[model]
    support[model] = old.calibration(f, a, pred[pred.model.eq(model)], {'r2': r.pooled_r2, 'rmse': r.pooled_rmse, 'mae': r.pooled_mae})
    a.set_box_aspect(1)
    a.get_legend().remove()
    a.set_ylabel('Predicted (%)' if i % 4 == 0 else '')
    a.set_xlabel('Observed (%)' if i >= 4 else '')
for (j, group) in enumerate([models[1:9], models[9:]]):
    a = ax(f, [22, 113][j], 145, [62, 54][j], 19, 'Reference ΔRMSE' if j == 0 else 'Component ΔRMSE', 'All64paired comparator-minus-Full RMSE contrasts, medians and IQRs; complete tails')
    limit = float(np.abs(paired[group]).to_numpy().max()) * 1.06
    for (i, model) in enumerate(group):
        v = paired[model].to_numpy()
        q = np.quantile(v, [0.25, 0.5, 0.75])
        c = RED if q[1] > 0 else BLUE
        a.scatter(v, i + (np.arange(64) * 0.61803398875 % 1 - 0.5) * 0.35, s=2.3, c=c, alpha=0.25, lw=0)
        a.plot(q[[0, 2]], [i, i], c=c, lw=0.7)
        a.scatter(q[1], i, s=7, fc='white', ec=c, lw=0.5, zorder=3)
    zero(a)
    sym(a, threshold=0.02, ticks=[-1, 0, 1, 100])
    a.set(xlim=(-limit, limit), ylim=(len(group) - 0.65, -0.65), yticks=range(len(group)), yticklabels=[codes[m] for m in group], xlabel='ΔRMSE (pp)')
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0, labelsize=5)
a = ax(f, 136, 37, 35, 20, 'Neural error tails', 'Full absolute-error survival for MM,Ridge and all4GNNWR-family methods; no tail clipping')
tailmodels = ['MM', 'Ridge', 'GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR']
linestyles = ['-', '--', ':', '-.', (0, (4, 1, 1, 1)), (0, (1, 2))]
for (i, model) in enumerate(tailmodels):
    q = tails[tails.model.eq(model)]
    a.plot(q.threshold_pp, q.fraction, c=RED if model == 'MM' else BLUE if model == 'Ridge' else '#819BB8', ls=linestyles[i], lw=1.15 if model in ['MM', 'Ridge'] else 0.85, marker='o' if model in ['MM', 'Ridge'] else None, ms=1.55)
sym(a, threshold=1, ticks=[0, 10, 100])
a.set_yscale('log')
a.set(xlabel='|Error| (pp)', ylabel='Fraction ≥ x', yticks=[1, 0.01, 0.0001], yticklabels=['1', '.01', '.0001'])
a.yaxis.set_minor_locator(NullLocator())
f.legend([Line2D([], [], c=sty[m][0], ls=sty[m][1], lw=1) for m in family] + [Line2D([], [], c='#819BB8', ls=linestyles[i], lw=0.9) for i in range(2, 6)] + [Line2D([], [], c='black', ls='--', lw=0.7)], ['Full MM', 'Ridge', 'GTWR', 'OLS', 'GWR', 'GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR', '1:1'], ncol=5, frameon=False, loc='upper center', bbox_to_anchor=(0.51, 1 - 60 / 170), fontsize=5.6, borderaxespad=0, columnspacing=1.1, handlelength=1.6, labelspacing=0.3)
assert len(f._roles) == 15
overflow = ', '.join((labels[m] + ': ' + str(support[m]['outside_display']) for m in ['GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR']))
caption = 'New eight-domain model comparison across all64 overlapping spatial development directions. a, All15 methods and all64 direction RMSEs per method; white circles and bars denote medians and empirical IQRs, and diamonds equal-direction mean RMSEs. b–d, Annual RMSE,MAE and R² for the full multimodal model and four prespecified classical references. e, Full absolute-error survival for the multimodal model,Ridge and all four GNNWR-family references; every tail is retained. f–m, Square pooled observed–predicted calibration with independent logarithmic count bars,1:1 lines and42,840held instances per method,representing8,440native tract-years. Out-of-window predictions are retained in the full metrics and error tails (' + overflow + '). n,o, All64 paired comparator-minus-full RMSE differences for reference methods and ablations. Positive differences favour the full model. Annual neural,seed and direction-outcome diagnostics appear in Supplementary Fig.17. This is a fresh eight-domain fit; the independent actual-frame F1 and synthetic recovery experiments retain their own declared versions.'
save(f, OUT, 'Benchmark_Native15', caption, pins, archetype='Fullbenchmark hero,annual classical reference profiles,square calibration,paired contrasts and full neural tails', models=15, all_held_instances=642600, all_direction_metrics=960, square_calibration_axes=True, calibration_support=support, new_metric_scoring=0)
