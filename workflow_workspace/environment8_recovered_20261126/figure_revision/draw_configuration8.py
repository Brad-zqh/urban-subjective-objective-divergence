"""All eight configuration gradients for all eight environmental dimensions."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
P = RUN / 'postprocess/aggregate/source_data/SOURCE_DATA_Perception_Wheels.csv'
q = pd.read_csv(P)
assert len(q) == 256
OUT = ROOT / 'figures/configuration'
OUT.mkdir(parents=True, exist_ok=True)
pins = {str(P): sha(P)}
schemes = q.scheme.drop_duplicates().tolist()
markers = ['o', 's', '^', 'D', 'v', 'P', 'X', 'h']
bound = float(q[['median_pp', 'pooled_median_pp']].abs().max().max())
norm = SymLogNorm(linthresh=0.005, linscale=0.8, vmin=-bound, vmax=bound)
f = fig(225)
f._target_height_mm = 225
for (row, (dim, name)) in enumerate(zip(DIM, DN)):
    for (col, group) in enumerate(['M', 'D', 'OS']):
        a = ax(f, 20 + 56 * col, 12 + 25 * row, 38, 16, name + ' · ' + {'M': 'shared level', 'D': 'discrepancy', 'OS': 'objective / perception'}[group], f'{name}: every saved configuration gradient and full pooled median')
        if group != 'OS':
            z = q[q.dimension_code.eq(dim) & q.group.eq(group)].set_index('scheme').reindex(schemes)
            for (j, r) in enumerate(z.itertuples()):
                a.scatter(r.median_pp, (j - 3.5) * 0.05, s=15, marker=markers[j], c=[DIV(norm(r.median_pp))], ec='#596777', lw=0.35)
            pooled = z.pooled_median_pp.unique()
            assert len(pooled) == 1
            a.scatter(pooled[0], 0, s=22, marker='D', fc='white', ec='black', lw=0.65, zorder=5)
            zero(a)
            a.set(xlim=(-bound * 1.08, bound * 1.08), ylim=(-0.4, 0.4), yticks=[])
            a.spines['left'].set_visible(False)
            if row == 7:
                a.set_xlabel('Sensitivity (pp / 0.1 rank)')
        else:
            z = q[q.dimension_code.eq(dim)].pivot(index='scheme', columns='group', values='median_pp').reindex(schemes)
            lim = float(np.abs(z[['O', 'S']]).to_numpy().max()) * 1.13
            a.plot([-lim, lim], [-lim, lim], c='#7F8B97', ls='--', lw=0.5)
            zero(a)
            zero(a, 'y')
            for (j, r) in enumerate(z.itertuples()):
                a.scatter(r.O, r.S, s=16, marker=markers[j], c=[DIV(norm(r.D))], ec='#596777', lw=0.35)
            a.set(xlim=(-lim, lim), ylim=(-lim, lim), ylabel='Perception')
            a.xaxis.set_major_locator(MaxNLocator(2))
            a.yaxis.set_major_locator(MaxNLocator(2))
            if row == 7:
                a.set_xlabel('Objective sensitivity')
f.legend([Line2D([], [], marker=m, ls='', mfc='white', mec='#596777', ms=3) for m in markers], [s.replace('·', ' ') for s in schemes], ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1 - 211 / 225), frameon=False, fontsize=5.8, borderaxespad=0, columnspacing=1)
caption = 'Eight environmental dimensions across all eight spatial partition configurations. Each row shows shared-level sensitivity,perception-discrepancy sensitivity,and paired objective/perception sensitivity. Symbol shapes identify configurations; white diamonds in the first two columns mark the corresponding pooled native-row median. Colour encodes signed sensitivity on a common symmetric-logarithmic scale,linear within0.005percentage point per0.1rank. In objective/perception panels colour denotes discrepancy sensitivity and dashed lines denote equal objective and perception sensitivity. All256configuration cells are retained. These are descriptive summaries of the new eight-domain model derivatives; configurations and overlapping directions are not independent replications.'
ca = f.add_axes([172.5 / 180, 1 - 203 / 225, 0.7 / 180, 190 / 225])
ca._shared_guide = 'Signed sensitivity, pp per0.1rank'
bar = f.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=ca)
bar.set_ticks([-bound, 0, bound])
bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2g}'))
bar.ax.tick_params(labelsize=5.3, length=0.6, pad=0.5)
bar.outline.set_linewidth(0.3)
bar.ax.set_title('pp /\n0.1rank', fontsize=5.3, pad=2)
f._bars += 1
save(f, OUT, 'Configuration_Eight_Domains24', caption, pins, data_axes=24, configuration_cells=256, dimensions=8, schemes=8, full_raw_values_retained=True)
