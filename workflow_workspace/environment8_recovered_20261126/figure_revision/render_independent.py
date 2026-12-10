"""Reuse the verified original builders with only native label/layout changes."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import sys, os
ROOT = Path(__file__).resolve().parent
G = ROOT.parent.parent
sys.path.insert(0, str(ROOT))
kind = sys.argv[1]
OUT = ROOT / 'independent_appendix'
OUT.mkdir(exist_ok=True)
if kind in ['simulation', 'fusion']:
    source = G / 'figure_editorial_rebuild_20261123/retained_native_runner.py'
    code = source.read_text(encoding='utf8')
    code = code.replace('N=Path(__file__).resolve().parent;G=N.parent;R=G/', f'N=Path({str(OUT)!r});G=Path({str(G)!r});R=G/')
    code = code.replace('from native_layout import compactify,native_font', 'from legacy_adapter import compactify,native_font')
    code = code.replace("N/'native_render_quantitative.py'", f"Path({(G / 'figure_editorial_rebuild_20261123/native_render_quantitative.py').as_posix()!r})")
    sys.argv = [str(source), kind]
elif kind == 'frame':
    source = G / 'figure_readability_polish_20261124/legacy_native_runner.py'
    code = source.read_text(encoding='utf8')
    code = code.replace('N=Path(__file__).resolve().parent;G=N.parent;R=G/', f'N=Path({str(OUT)!r});G=Path({str(G)!r});R=G/')
    code = code.replace('from native_layout import compactify,native_font', 'from legacy_adapter import compactify,native_font')
    code = code.replace("N/'native_render_quantitative.py'", f"Path({(G / 'figure_readability_polish_20261124/native_render_quantitative.py').as_posix()!r})")
    sys.argv = [str(source), '--kind', 'frame']
else:
    source = G / 'journal_quality_revision_20261124/reviews/communications_methods/repair_si7/rebuild_si7_text_positions.py'
    code = source.read_text(encoding='utf8').replace('HERE=Path(__file__).resolve().parent', f'HERE=Path({str(OUT)!r})')
    code = code.replace('from native_layout import compactify,native_font', 'from legacy_adapter import compactify,native_font')
    code = code.replace("for kind in ['classical']:", f'for kind in [{kind!r}]:')
    code = code.replace("HERE/'TRANSFORMED_BUILDER.py'", f"HERE/'TRANSFORMED_BUILDER_{kind}.py'")
    sys.argv = [str(source)]
exec(compile(code, str(source), 'exec'), {'__name__': '__main__', '__file__': str(source)})
