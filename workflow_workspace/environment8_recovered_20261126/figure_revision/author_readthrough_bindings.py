"""Current author-bound figure replacements and exact SI caption corrections."""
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
R = Path(__file__).resolve().parent.parent
O = R / 'author_revision_20261130/full_readthrough'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
load = lambda p: json.loads(Path(p).read_text(encoding='utf8'))

def entry(base, label, pdf, png, svg, qa, caption, panels, sources):
    qpath = Path(qa)
    with fitz.open(pdf) as d:
        assert len(d) == 1
        w = d[0].rect.width * 25.4 / 72
        h = d[0].rect.height * 25.4 / 72
        fonts = sorted({x[3] for x in d[0].get_fonts()})
    s = Path(caption).read_text(encoding='utf8').strip()
    s = re.sub('^(?:Supplementary )?Fig\\.\\s*\\d+\\s*\\|\\s*', '', s)
    out = dict(base)
    out.update(label=label, pdf=str(pdf), png=str(png), svg=str(svg), owner_manifest=str(qpath), qa=str(qpath), owner_manifest_sha256=sha(qpath), caption_text=s, caption_path=str(caption), primary_panels=panels, panel_kind='statistical data axes', source_data=sources, width_mm=w, height_mm=h, pdf_fonts=fonts, export_sha256={e: sha(p) for (e, p) in [('pdf', pdf), ('png', png), ('svg', svg)]})
    return out

def apply_bindings(figs):
    bylabel = {f['label']: f for f in figs}
    f3 = load(O / 'figure3_revision/DELIVERY_MANIFEST.json')
    for key in ['main', 'standalone']:
        q = f3[key]
        label = q['label']
        assert sha(q['qa']) == q['qa_sha256']
        bylabel[label] = entry(bylabel.get(label, bylabel['Fig. 3']), label, q['pdf'], q['png'], q['svg'], q['qa'], q['caption'], q['panels'], q['source_manifest'])
    qa = O / 'si_fig2_revision/MANIFEST.json'
    q = load(qa)
    assert q['data_summary_exactly_equal_to_original'] and q['source_data_hashes_unchanged']
    base = O / 'si_fig2_revision/figures/calibration/Calibration_Eight_Domains21'
    bylabel['Supplementary Fig. 2'] = entry(bylabel['Supplementary Fig. 2'], 'Supplementary Fig. 2', base.with_suffix('.pdf'), base.with_suffix('.png'), base.with_suffix('.svg'), qa, Path(str(base) + '_CAPTION.md'), 21, q.get('source_manifest', bylabel['Supplementary Fig. 2']['source_data']))
    body = load(O / 'input_text/Supplement_BODY.json')
    patches = load(O / 'reviews/SI_PATCHES.json')['patches']
    for item in body:
        text = item['text']
        m = re.match('(Supplementary Fig\\. \\d+) \\| ', text)
        if not m or m[1] == 'Supplementary Fig. 2':
            continue
        chosen = [p for p in patches if p['paragraph'] == item['index']]
        if not chosen:
            continue
        for p in chosen:
            assert text.count(p['original']) == 1, p['id']
            text = text.replace(p['original'], p['replacement'])
        label = m[1]
        caption = text.split(' | ', 1)[1]
        cap = O / 'reviews' / ('Caption_' + label.replace(' ', '_').replace('.', '') + '.md')
        cap.write_text(caption + '\n', encoding='utf8')
        bylabel[label]['caption_text'] = caption
        bylabel[label]['caption_path'] = str(cap)
    caption = 'Annual agreement and high-burden tract recovery for the Fig. 3 predictions. Published values are CDC modelled frequent mental-distress prevalence estimates. a, Annual Pearson and Spearman correlations between published and predicted prevalence. b, Recall of the published highest-burden tracts within predicted highest-burden sets at the highest 10%, 20% and 30% thresholds; percentile ties are retained. Predictions are held-direction ensemble averages for the same 8,440 native tract–years.'
    cap = O / 'reviews/Caption_Supplementary_Fig_26.md'
    cap.write_text(caption + '\n', encoding='utf8')
    bylabel['Supplementary Fig. 26']['caption_text'] = caption
    bylabel['Supplementary Fig. 26']['caption_path'] = str(cap)
    bylabel['Fig. 1']['caption_text'] = bylabel['Fig. 1']['caption_text'].replace('Photographs retain their original aspect ratios. ', '')
    refinement = O / 'mechanism_refinement'
    if (refinement / 'figure4/DELIVERY_MANIFEST.json').exists():
        q = load(refinement / 'figure4/DELIVERY_MANIFEST.json')
        bylabel['Fig. 4'] = entry(bylabel['Fig. 4'], 'Fig. 4', q['main']['pdf'], q['main']['png'], q['main']['svg'], q['qa'], refinement / 'Fig4_CAPTION.md', 5, q['source_manifest'])
        units = refinement / 'units/figures'
        for (label, folder, stem) in [('Fig. 5', 'interpretation_spatial', 'Interpretation_Spatial_A20'), ('Fig. 6', 'interpretation_spatial', 'Interpretation_Spatial_B20'), ('Fig. 7', 'graph', 'Graph_Socioeconomic21'), ('Fig. 8', 'graph', 'Graph_Demographic21')]:
            base = units / folder / stem
            qa = Path(str(base) + '_QA.json')
            data = load(qa)
            assert not data.get('text_outside'), label
            original = bylabel[label]
            assert data['source_manifest'] == original['source_data'], label
            bylabel[label] = entry(original, label, base.with_suffix('.pdf'), base.with_suffix('.png'), base.with_suffix('.svg'), qa, original['caption_path'], int(data['panels']), data['source_manifest'])
        bylabel['Fig. 1']['caption_text'] = (refinement / 'Fig1_CAPTION.md').read_text(encoding='utf8').strip()
        bylabel['Fig. 1']['caption_path'] = str(refinement / 'Fig1_CAPTION.md')
        bylabel['Fig. 1']['complete_operator_legend'] = str(refinement / 'Fig1_COMPLETE_OWNER_LEGEND.md')
    return list(bylabel.values())
