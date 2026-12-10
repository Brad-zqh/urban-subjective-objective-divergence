"""December author changes are applied only after all source-bound owners exist."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import json, hashlib, re
import fitz
from author_readthrough_bindings import entry
R = Path(__file__).resolve().parent.parent
W = R / 'author_revision_20261201'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
load = lambda p: json.loads(Path(p).read_bytes())

def renumber(s):
    s = s.replace('Supplementary Note 3 and Supplementary Figs. 18–19 provide computational detail.', 'Supplementary Note 3 provides computational detail.')

    def sub(m):
        a = m[1]
        assert not any((int(n) in [18, 19] for n in re.findall('\\d+', a))), m[0]
        b = re.sub('\\d+', lambda z: str(int(z[0]) - 2) if int(z[0]) >= 20 else z[0], a)
        return m[0][:-len(a)] + b
    return re.sub('Supplementary (?:Figures?|Figs?\\.)\\s+(\\d+(?:\\s*(?:[–−,\\-]|and)\\s*\\d+)*)', sub, s)

def bind(figs):
    if not (W / 'READY_BINDINGS.json').exists():
        return figs
    config = load(W / 'READY_BINDINGS.json')
    d = {f['label']: dict(f) for f in figs}
    for (label, item) in config['statistical'].items():
        assert sha(item['qa']) == item['qa_sha256']
        d[label] = entry(d[label], label, item['pdf'], item['png'], item['svg'], item['qa'], item['caption'], item['panels'], item['source_manifest'])
        if item.get('caption_numbering_current'):
            d[label]['_caption_numbering_current'] = True
    for (label, caption_path) in config.get('caption_only', {}).items():
        d[label]['caption_text'] = Path(caption_path).read_text(encoding='utf8').strip()
        d[label]['_caption_numbering_current'] = True
    qpath = Path(config['algorithm'])
    q = load(qpath)
    for f in q['files'].values():
        assert sha(f['path']) == f['sha256']
    a = d['Fig. 1']
    a.update(owner_manifest=str(qpath), owner_manifest_sha256=sha(qpath), qa=str(qpath), pptx=q['files']['pptx']['path'], source_data=q['source_manifest'], native_vector_geometry=True)
    for ext in ['pdf', 'png', 'svg']:
        a[ext] = q['files'][ext]['path']
        a['export_sha256'][ext] = q['files'][ext]['sha256']
    a['approved_native_owner']['current_colour_revision'] = str(qpath)
    a.update(caption_path=q['caption'], caption_text=Path(q['caption']).read_text(encoding='utf8').strip())
    qpath = Path(config['mechanism'])
    q = load(qpath)
    assert q['visual_review_status'] == 'rendered_review_complete'
    a = d['Fig. 10']
    for f in q['files'].values():
        assert sha(f['path']) == f['sha256']
    with fitz.open(q['files']['pdf']['path']) as pdf:
        assert len(pdf) == 1 and (not pdf[0].get_images(full=True))
        (width, height) = [v * 25.4 / 72 for v in [pdf[0].rect.width, pdf[0].rect.height]]
    a.update(owner_manifest=str(qpath), owner_manifest_sha256=sha(qpath), qa=str(qpath), pptx=q['files']['pptx']['path'], source_data=q['source_manifest'], native_vector_geometry=True, width_mm=width, height_mm=height, caption_path=q['caption'], caption_text=Path(q['caption']).read_text(encoding='utf8').strip())
    for ext in ['pdf', 'png', 'svg']:
        a[ext] = q['files'][ext]['path']
        a['export_sha256'][ext] = q['files'][ext]['sha256']
    del d['Supplementary Fig. 18']
    del d['Supplementary Fig. 19']
    result = []
    capdir = W / 'captions'
    capdir.mkdir(exist_ok=True)
    for (old, f) in d.items():
        if not f.pop('_caption_numbering_current', False):
            f['caption_text'] = renumber(f['caption_text'])
        f['label'] = renumber(old)
        if old == 'Supplementary Fig. 9':
            f['caption_text'] = f['caption_text'].replace('the same registered noisy truth', 'the registered noisy truth').replace(' as the previous plate', '')
        if old != f['label']:
            f['previous_label'] = old
        cap = capdir / (f['label'].replace('.', '').replace(' ', '_') + '.md')
        cap.write_text(f['caption_text'] + '\n', encoding='utf8')
        f['caption_path'] = str(cap)
        result.append(f)
    assert len(result) == 34 and len({f['label'] for f in result}) == 34
    return result
