"""Retain the original graph20-panel statistical/map grammar on new8 outputs."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from editorial_common import *
import ast
OUT = ROOT / 'figures/graph_spatial'
OUT.mkdir(parents=True, exist_ok=True)
DATA = RUN / 'postprocess/aggregate/source_data'
paths = [DATA / n for n in ['graph_direction_instances.parquet', 'graph_doses.csv', 'tract_year_metadata.csv']]
pins = {str(p): sha(p) for p in paths}
raw = pd.read_parquet(paths[0])
dose = pd.read_csv(paths[1])
meta = pd.read_csv(paths[2], dtype={'tract_geoid_native': 'string'})
assert raw.case.nunique() == 64 and len(raw) == 342720
unique = raw.groupby(['numeric_row', 'year', 'relation', 'message_strength'], as_index=False).agg(change=('change', 'mean'), receives=('receives', 'any'), directions=('case', 'nunique')).merge(meta[['numeric_row', 'year', 'tract_geoid_native', 'boundary_vintage']], on=['numeric_row', 'year'], validate='many_to_one')
assert unique.groupby(['relation', 'message_strength']).size().eq(8440).all()
source = R / 'figures/graph/build.py'
text = source.read_text(encoding='utf8')
node = next((n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'spaceplate'))
body = ast.get_source_segment(text, node)
exec(compile(body, str(source), 'exec'), globals())
spaceplate(raw, dose, meta, unique, pins)
caption = 'Complete new eight-domain graph-message temporal and spatial responses. Columns identify adjacent,road,commuting and temporal relations. Red solid and blue dashed marks denote message removal and half strength. Rows retain all8,440native tract-year response distributions,all64whole-held-block direction means,all ten annual response summaries,and2023receiving-only maps for both strengths. Exact-zero mass remains explicit; KDEs do not convert it into a nonzero response. Temporal receiving support remains zero,so its maps are unavailable and whole-block responses are zero. All tails,annual IQRs and5th–95thpercentile guides are preserved. Upper panels use percentage points; map colourbars use 0.001 percentage-point units. Maps use native-vintage geometry,independent complete signed colourbars and0–10km scales. This figure describes conditional model perturbations,not changes in real resident movement or causal intervention effects.'
(OUT / 'Graph_Spatiotemporal20_CAPTION.md').write_text(caption, encoding='utf8')
