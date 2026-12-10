"""Port approved figure source paths and real data-dependent caption values."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import ast
R = Path(__file__).resolve().parent
G = R.parent.parent
src = G / 'figure_editorial_rebuild_20261123/draw_benchmark_native.py'
text = src.read_text(encoding='utf8').replace("V=G/'visual_reconstruction_20261122/benchmark'", "V=ROOT/'source_data/benchmark'")
text = text.replace('a.get_legend().remove();', 'a.get_legend().remove();')
start = text.index("caption='Model comparison across")
end = text.index('\nsave(f,OUT', start)
text = text[:start] + "overflow=', '.join(labels[m]+': '+str(support[m]['outside_display']) for m in ['GNNWR','GTNNWR','GCNNWR','GTCNNWR'])\ncaption='New eight-domain model comparison across all64 overlapping spatial development directions. a, All15 methods and all64 direction RMSEs per method; white circles and bars denote medians and empirical IQRs, and diamonds equal-direction mean RMSEs. b–d, Annual RMSE,MAE and R² for the full multimodal model and four prespecified classical references. e, Full absolute-error survival for the multimodal model,Ridge and all four GNNWR-family references; every tail is retained. f–m, Square pooled observed–predicted calibration with independent logarithmic count bars,1:1 lines and42,840held instances per method,representing8,440native tract-years. Out-of-window predictions are retained in the full metrics and error tails ('+overflow+'). n,o, All64 paired comparator-minus-full RMSE differences for reference methods and ablations. Positive differences favour the full model. Annual neural,seed and direction-outcome diagnostics appear in Supplementary Fig.17. This is a fresh eight-domain fit; the independent actual-frame F1 and synthetic recovery experiments retain their own declared versions.'\n" + text[end:]
spot = text.index('support={}\n')
text = text[:spot] + "# Match all calibration panels to a common freshly measured count maximum.\n_probe,_pa=plt.subplots();_maximum=1.\nfor _m in ['MM','Ridge','GWR','GTWR','GNNWR','GTNNWR','GCNNWR','GTCNNWR']:\n _v=pred[pred.model.eq(_m)];_mask=_v.observed.between(0,35)&_v.predicted.between(0,35)\n _h=_pa.hexbin(_v.loc[_mask,'observed'],_v.loc[_mask,'predicted'],gridsize=35,extent=(0,35,0,35),mincnt=1)\n _maximum=max(_maximum,float(_h.get_array().max()));_h.remove()\nplt.close(_probe)\nold.DENSITY_MAX=_maximum\n_tree=ast.parse(Path(old.__file__).read_text(encoding='utf8'))\nfor _name in ['density_bar','calibration']:\n _node=next(_n for _n in _tree.body if isinstance(_n,ast.FunctionDef)and _n.name==_name)\n _source=ast.get_source_segment(Path(old.__file__).read_text(encoding='utf8'),_node).replace('1590','DENSITY_MAX')\n exec(compile(_source,str(old.__file__),'exec'),old.__dict__)\n" + text[spot:]
text = text.replace('from matplotlib.ticker import NullLocator', 'from matplotlib.ticker import NullLocator\nimport ast')
(R / 'draw_benchmark.py').write_text(text, encoding='utf8')
compile(text, 'draw_benchmark.py', 'exec')
src = G / 'figure_editorial_rebuild_20261123/draw_complete_annual_native.py'
text = src.read_text(encoding='utf8').replace("V=G/'visual_reconstruction_20261122/benchmark'", "V=ROOT/'source_data/benchmark'")
text = text.replace('Saved-score descriptive summaries', 'New eight-domain saved-score descriptive summaries').replace('no new scoring.', 'the full new eight-domain score release is used.')
(R / 'draw_annual_diagnostics.py').write_text(text, encoding='utf8')
compile(text, 'draw_annual_diagnostics.py', 'exec')
print('Benchmark and complete annual ports prepared')
