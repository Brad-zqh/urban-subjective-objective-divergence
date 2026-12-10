def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
source = RUN / 'postprocess/aggregate/source_data' / 'Graph_All13_D_Contrasts.csv'
q = pd.read_csv(source)
out = ROOT / 'figures/graph_contrasts'
out.mkdir(parents=True, exist_ok=True)
f = fig(250)
limit = float(np.abs(q[['q25', 'q75']]).to_numpy().max()) * 1.05
for (i, (attr, name)) in enumerate(zip(ATTR, AN)):
    (row, col) = divmod(i, 3)
    a = ax(f, 18 + 56 * col, 15 + 46 * row, 40, 31, name, f'All three relations,two strengths,eight dimensions for {name}')
    for (j, dim) in enumerate(DIM):
        for (k, (rel, color)) in enumerate(zip(REL[:3], RC[:3])):
            for (mode, strength) in enumerate([0.5, 0]):
                r = q[q.attribute.eq(attr) & q.dimension_code.eq(dim) & q.relation.eq(rel) & q.message_strength.eq(strength)]
                assert len(r) == 1
                r = r.iloc[0]
                if not np.isfinite(r['median']):
                    continue
                yy = j + (k - 1) * 0.22 + (mode - 0.5) * 0.08
                a.plot([r.q25, r.q75], [yy, yy], c=color, lw=0.7, alpha=0.6)
                a.scatter(r['median'], yy, s=11, fc='white' if mode == 0 else color, ec=color, lw=0.55, marker='o' if mode == 0 else 'D', zorder=3)
    zero(a)
    sym(a, threshold=0.1, ticks=[-100, -1, 0, 1, 100])
    a.set(xlim=(-limit, limit), ylim=(7.6, -0.6), yticks=range(8), yticklabels=DN)
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y', length=0)
    if row == 4:
        a.set_xlabel('Highest − lowest 25% (0.001 pp)', fontsize=5.2)
for (col, strength) in enumerate([0.5, 0], 1):
    a = ax(f, 18 + 56 * col, 15 + 46 * 4, 40, 31, 'Half-strength distribution' if strength == 0.5 else 'Removal distribution', 'All312attribute-relation-dimension median contrasts at this strength')
    for (k, (rel, color)) in enumerate(zip(REL[:3], RC[:3])):
        values = q.loc[q.message_strength.eq(strength) & q.relation.eq(rel), 'median'].dropna().to_numpy()
        assert len(values) == 104
        sortedvalues = np.sort(values)
        a.plot(sortedvalues, np.arange(1, len(values) + 1) / len(values), c=color, lw=1, label=RN[k])
    zero(a)
    sym(a, threshold=0.1, ticks=[-100, -1, 0, 1, 100])
    a.set(xlim=(-limit, limit), ylim=(0, 1.02), yticks=[0, 0.5, 1], xlabel='Median contrast (milli-pp)', ylabel='ECDF')
f.legend([Line2D([], [], c=c, lw=1) for c in RC[:3]] + [Line2D([], [], marker='o', mfc='white', mec='#333333', ls='', ms=3), Line2D([], [], marker='D', c='#333333', ls='', ms=3)], RN[:3] + ['Half strength', 'Removal'], ncol=5, loc='upper center', bbox_to_anchor=(0.51, 0.999), frameon=False, fontsize=6.2, borderaxespad=0, handlelength=1.1, columnspacing=0.8)
save(f, out, 'All13_Graph_Contrasts15', 'Complete community discrepancy-gradient contrasts. Thirteen attribute panels retain every adjacent,road and commuting relation for both half-strength and removal perturbations across all eight dimensions. Points and bars are original medians and empirical direction IQRs; open circles denote half strength and filled diamonds removal. All panels use the same complete symmetric-log range, linear within0.1milli-pp. The final two panels show all312median contrasts per strength as relation-specific ECDFs. All624source rows are retained. The 39 whole-response curves appear in Supplementary Figs. 3 and 11.', {str(source): sha(source)}, all13_attributes=ATTR, all624_contrasts=True, main_curves_duplicated=False)
