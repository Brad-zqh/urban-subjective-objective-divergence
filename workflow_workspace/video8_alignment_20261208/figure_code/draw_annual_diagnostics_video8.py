"""Complete saved annual, seed and direction evidence: 25 native axes."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
from matplotlib.ticker import NullLocator
from importlib.util import spec_from_file_location, module_from_spec
OUT = ROOT / 'figures/annual_diagnostics'
OUT.mkdir(parents=True, exist_ok=True)
V = ROOT / 'source_data/benchmark'
paths = [V / n for n in ['SourceData_All_Annual_Direction_Metrics.csv', 'SourceData_All_Seed_Metrics.csv', 'SourceData_All_Paired_RMSE.csv']]
(d, seed, paired) = [pd.read_csv(p) for p in paths]
pins = {str(p): sha(p) for p in paths}
assert [len(d), len(seed), len(paired)] == [4800, 2880, 64]
s = spec_from_file_location('released_benchmark', R / 'figures/benchmark/rich_helpers.py')
b = module_from_spec(s)
s.loader.exec_module(b)
models = b.MODELS
codes = ['MM', 'Rdg', 'GTW', 'OLS', 'GWR', 'GNN', 'GTN', 'GCN', 'GTC', '−G', '−ST', '−D', '−AV', 'Cov', '−Fill']
mm = d[d.model.eq('MM')]
f = fig(170)
annual_pairs = []

def year(a, last=False):
    a.set(xticks=[2014, 2019, 2023], xticklabels=['14', '19', '23'], xlim=(2013.6, 2023.4))
    if last:
        a.set_xlabel('Year', loc='right')

def ticks(a, values):
    (lo, hi) = a.get_ylim()
    v = [v for v in values if lo <= v <= hi]
    a.set_yticks(v, labels=[f'{x:g}' for x in v])
    a.set_ylim(lo, hi)
    a.yaxis.set_minor_locator(NullLocator())

def component(index, x, y, h=15):
    model = models[9 + index]
    a = ax(f, x, y, 22, h, codes[9 + index] + ' · ΔRMSE', 'All32matched comparator-minus-MM direction values/year, full means/IQRs')
    z = d[d.model.eq(model)].merge(mm[['case', 'year', 'rmse']], on=['case', 'year'], validate='one_to_one', suffixes=('', '_full'))
    assert len(z) == 320
    z['delta_rmse'] = z.rmse - z.rmse_full
    annual_pairs.append(z)
    q = z.groupby('year').delta_rmse.agg(mean='mean', q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)).reset_index()
    a.fill_between(q.year, q.q25, q.q75, color='#B7C8D8', alpha=0.35, lw=0)
    a.plot(q.year, q['mean'], c=BLUE, marker='o', ms=1.5, lw=0.8)
    zero(a, 'y')
    year(a, index >= 4)
    a.set_ylabel('pp', labelpad=0.5)
    a.yaxis.set_major_locator(MaxNLocator(3))
for (row, model) in enumerate(['GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR']):
    for (col, (metric, label)) in enumerate([('rmse', 'RMSE'), ('mae', 'MAE'), ('r2', 'R²'), ('mean_error', 'Bias')]):
        a = ax(f, 14 + 35 * col, 7 + 29 * row, 22, 15, codes[models.index(model)] + ' · ' + label, 'All32direction records/year, full mean and empirical IQR, no tail trimming')
        z = d[d.model.eq(model)].groupby('year')[metric].agg(mean='mean', q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)).reset_index()
        z0 = mm.groupby('year')[metric].mean()
        a.fill_between(z.year, z.q25, z.q75, color='#9AADC3', alpha=0.25, lw=0)
        a.plot(z.year, z['mean'], c='#496783', lw=0.8, marker='o', ms=1.5)
        a.plot(z0.index, z0, c=RED, lw=0.8)
        if metric in ['rmse', 'mae']:
            a.set_yscale('log')
            ticks(a, [1, 2, 5, 10, 100])
        else:
            a.set_yscale('symlog', linthresh=0.1 if metric == 'mean_error' else 1)
            ticks(a, [-100, -1, 0, 1] if metric == 'r2' else [-10, -0.1, 0, 0.1, 10])
        year(a, row == 3)
        if metric != 'r2':
            a.set_ylabel('pp', labelpad=0.5)
    component(row, 154, 7 + 29 * row)
f.legend([Line2D([], [], c=RED, lw=0.9), Line2D([], [], c='#496783', lw=0.9), Patch(fc='#9AADC3', alpha=0.25)], ['Full MM', 'Named comparator', 'Direction IQR'], ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1 - 117 / 170), fontsize=6, borderaxespad=0)
component(4, 14, 133, 27)
component(5, 49, 133, 27)
spread = seed.groupby(['model', 'case']).rmse.agg(low='min', high='max').reset_index()
spread['range'] = spread.high - spread.low
for (col, kind) in [(2, 'seed'), (3, 'spread'), (4, 'sign')]:
    a = ax(f, 14 + 35 * col, 133, 22, 27, {'seed': 'All seeds', 'spread': 'Seed range', 'sign': 'Direction outcomes'}[kind], {'seed': 'All2880seed-direction errors', 'spread': 'All960method-direction ranges across3seeds', 'sign': 'All896paired comparator-direction RMSE signs'}[kind])
    if kind in ['seed', 'spread']:
        for (i, model) in enumerate(models):
            z = (seed[seed.model.eq(model)].rmse if kind == 'seed' else spread[spread.model.eq(model)].range).to_numpy()
            a.scatter(z, i + (np.arange(len(z)) * 0.61803398875 % 1 - 0.5) * 0.45, s=1.7, c=RED if model == 'MM' else '#6B8CAD', alpha=0.28, lw=0, rasterized=True)
        if kind == 'seed':
            a.set_xscale('log')
            a.set_xticks([1, 10, 100], labels=['1', '10', '100'])
            a.set_xlim(seed.rmse.min() * 0.9, seed.rmse.max() * 1.1)
        else:
            sym(a, threshold=0.01, ticks=[0, 1, 100])
        a.set(yticks=range(15), yticklabels=codes if kind == 'seed' else [''] * 15, ylim=(14.7, -0.7), xlabel='RMSE (pp)' if kind == 'seed' else 'Range (pp)')
        a.spines['left'].set_visible(False)
        a.tick_params(axis='y', length=0)
        a.xaxis.set_minor_locator(NullLocator())
    else:
        rows = []
        for (i, model) in enumerate(models[1:]):
            z = paired[model].to_numpy()
            counts = [int((z < -1e-12).sum()), int((abs(z) <= 1e-12).sum()), int((z > 1e-12).sum())]
            assert sum(counts) == 64
            left = 0
            for (count, c) in zip(counts, [BLUE, '#DBE2E9', RED]):
                a.barh(i, count, left=left, color=c, height=0.65)
                left += count
            rows.append(dict(model=model, lower=counts[0], tied=counts[1], higher=counts[2]))
        a.set(xlim=(0, 64), xticks=[0, 32, 64], ylim=(13.7, -0.7), yticks=[], xlabel='Directions')
        a.spines['left'].set_visible(False)
        table(OUT, 'All_Direction_Outcome_Counts.csv', pd.DataFrame(rows))
f.legend([Patch(fc=BLUE), Patch(fc='#DBE2E9'), Patch(fc=RED)], ['Comparator lower', 'Tied', 'Higher RMSE'], ncol=3, loc='lower center', bbox_to_anchor=(0.52, 0.001), frameon=False, fontsize=5.5, borderaxespad=0)
assert len(f._roles) == 25
table(OUT, 'Annual_Component_Contrasts.csv', pd.concat(annual_pairs))
table(OUT, 'Within_Direction_Seed_Ranges.csv', spread)
caption = 'Complete annual neural-family, seed and component diagnostics. First four rows: GNNWR, GTNNWR, GCNNWR and GTCNNWR by RMSE, MAE, R² and bias, followed by four matched component-minus-Full annual RMSE profiles. Final-row first two panels complete the six component profiles. Lines are equal-direction annual means, shading empirical direction IQRs and red the Full MM reference. All32overlapping directions per method-year remain, including negative R² and extreme errors; unsigned errors use log scales, signed metrics symmetric-log scales. Final-row last three panels show all2880seed-direction RMSEs, all960within-direction max-minus-min ranges across three seeds and all896comparator-direction outcomes. Method order follows All seeds; Direction outcomes omits MM itself. Lower means comparator RMSE below Full MM. GNN/GTN/GCN/GTC denote GNNWR/GTNNWR/GCNNWR/GTCNNWR, and −G/−ST/−D/−AV/Cov/−Fill the six component arms. All4800annual source records are retained. New eight-domain saved-score descriptive summaries across overlapping development directions; the full new eight-domain score release is used.'
save(f, OUT, 'Complete_Annual25', caption, pins, all_annual_source_rows=4800, component_contrast_rows=1920, all_seed_rows=2880, seed_spread_rows=960, all_direction_contrasts=896, new_metric_scoring=0)
