"""Bind the complete NEW8 artwork set; keep independent frozen experiments explicit."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import json, hashlib, html, re
import fitz
ROOT = Path(__file__).resolve().parent
RUN = ROOT.parent
G = RUN.parent
CAP = ROOT / 'captions'
CAP.mkdir(exist_ok=True)
old = json.loads((G / 'journal_quality_revision_20261124/CURRENT_ARTIFACT_CATALOG.json').read_text(encoding='utf8'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf8'))

def readable_caption(s):
    s = re.sub('^Fig\\.\\s*1\\s*\\|\\s*', '', s).replace('\n\n', ' ')
    s = s.replace('Observed and predicted mental-health burden across 2014–2023.', 'Predictions retain between-tract variation in annual mental-health burden across 2014–2023.')
    s = s.replace('Operational planning measures and community responses.', 'Projected average burden and community-gap responses diverge in the primary model.')
    s = s.replace('Community inequality in perception-discrepancy sensitivity.', 'Community composition accompanies differences in perception-discrepancy sensitivity.')
    s = re.sub('\\s*Panel descriptions:.*$', '', s, flags=re.S)
    for (a, b) in [('Green–blue space', 'Natural space'), ('green–blue space', 'natural space'), ('density/openness', 'urban form'), ('Density / openness', 'Urban form'), ('density / openness', 'urban form'), ('safety/disorder', 'safety'), ('Safety / disorder', 'Safety'), ('safety / disorder', 'safety'), ('activity opportunity', 'vitality'), ('surface heat', 'heat'), ('regional traffic conditions', 'traffic'), ('walking access', 'walkability')]:
        s = s.replace(a, b)
    s = s.replace('updated eight-domain main analysis', 'main analysis').replace('newly fitted eight-domain checkpoints', 'saved model checkpoints').replace('Blue, light blue and red identify', 'Blue, grey and red identify')
    s = s.replace('new eight-domain ', '').replace('updated eight-domain ', '')
    s = re.sub('(?<=[a-z])(?=\\d)', ' ', s)
    words = 'and|or|including|fusion|maps|held|directions|direction|whole|dimensions|dimension|community|attributes|curves|curve|points|point|percentile|percentage|perception|tract|sample|observations|bins|schemes|ranks|km|components|component|groups|panels|models|source|records|scenarios|active|of|binned|linear|data|means|predictions|paired|receiving|native|complete|fixed|modalities|rows|channels|fields|features|slots|inputs|unique|continuous|inside|outside|overlapping|seed|within|comparator|annual'
    s = re.sub('(?<=\\d)(?=(?:' + words + '))', ' ', s)
    s = re.sub('(?<=\\d),\\s+(?=\\d{3}\\b)', ',', s)
    s = re.sub('([,;])(?=[^\\s\\d])', '\\1 ', s)
    s = re.sub('(?<=[a-z])\\.(?=[A-Z])', '. ', s)
    s = re.sub('(Figs?\\.)(?=\\d)', '\\1 ', s)
    s = s.replace('1:1lines', '1:1 lines').replace('50%and', '50% and').replace('90%interval', '90% interval').replace('95thpercentile', '95th percentile').replace('Figs.18and19', 'Figs. 18 and 19')
    s = re.sub('(?<=\\d)(?=methods\\b|method\\b|configurations\\b|configuration\\b)', ' ', s)
    s = re.sub('(?<=\\d)(?=blue\\b|red\\b)', ' ', s)
    s = re.sub('(?<=\\d)(?=\\((?:lowest|highest)\\))', ' ', s)
    s = re.sub('(?<=%)(?=[a-z])', ' ', s)
    s = re.sub('(?<=\\))(?=to\\b|and\\b|or\\b|for\\b|from\\b|within\\b|across\\b)', ' ', s)
    s = s.replace('Half-strength contrasts are retained in Supplementary Fig. 16. ', '')
    s = s.replace('No new fitting or simulation was performed.', '').replace('the exact saved, relation-specific p 10 and p 90 locations and responses', 'the saved responses at the relation-specific 10th and 90th percentiles')
    s = s.replace('. saved-score descriptive summaries', '. Saved-score descriptive summaries')
    return s

def own(folder, stem):
    return ROOT / 'figures' / folder / stem
mapping = {'Fig. 2': own('benchmark', 'Benchmark_Native15'), 'Fig. 3': own('annual_atlases', 'Prediction_Atlas_AllYears23'), 'Fig. 4': own('annual_atlases', 'Residual_Atlas_AllYears23'), 'Fig. 5': own('numeric_importance', 'Numeric_Importance_Editorial5'), 'Fig. 6': own('interpretation_spatial', 'Interpretation_Spatial_A20'), 'Fig. 7': own('interpretation_spatial', 'Interpretation_Spatial_B20'), 'Fig. 8': own('graph', 'Graph_Socioeconomic21'), 'Fig. 9': own('graph', 'Graph_Demographic21'), 'Fig. 10': own('planning', 'Planning_Actions16'), 'Supplementary Fig. 1': own('measurement', 'Measurement_Eight_Domains24'), 'Supplementary Fig. 2': own('calibration', 'Calibration_Eight_Domains21'), 'Supplementary Fig. 3': own('graph_removal', 'Graph_Removal_Context21'), 'Supplementary Fig. 4': own('rank_scenarios', 'Rank_Scenario_Spatial24'), 'Supplementary Fig. 5': own('residual', 'Residual_Eight_Domains20'), 'Supplementary Fig. 10': own('graph_spatial', 'Graph_Spatiotemporal20'), 'Supplementary Fig. 11': own('graph_removal', 'Graph_Removal_Demographic18'), 'Supplementary Fig. 14': own('rank_scenarios', 'Rank_Scenario_Complete19'), 'Supplementary Fig. 15': own('configuration', 'Configuration_Eight_Domains24'), 'Supplementary Fig. 16': own('graph_contrasts', 'All13_Graph_Contrasts15'), 'Supplementary Fig. 17': own('annual_diagnostics', 'Complete_Annual25'), 'Supplementary Fig. 18': RUN / 'framework/image26_single_study_current/supplements/Complete_Model_Eight3', 'Supplementary Fig. 19': RUN / 'framework/image26_single_study_current/supplements/Eight_Computational_Details', 'Supplementary Fig. 20': own('planning_supplement', 'Planning_Annual_Spatial18'), 'Supplementary Fig. 21': own('measurement_atlases', 'Objective_Environment24'), 'Supplementary Fig. 22': own('measurement_atlases', 'Subjective_Perception24'), 'Supplementary Fig. 23': own('measurement_atlases', 'Perception_Discrepancy24')}
independent = {6: 'Known-coefficient simulation.', 7: 'Known-coefficient simulation.', 8: 'Controlled-simulation diagnostics.', 9: 'Kernel-reference coefficient recovery.', 12: 'Six-domain audiovisual-fusion experiment.', 13: 'Six-domain actual video-frame experiment.'}
figs = []
for prior in old['figures']:
    label = prior['label']
    new = dict(prior)
    if label == 'Fig. 4':
        continue
    if label == 'Fig. 1':
        binding = RUN / 'author_revision_20261126/ALGORITHM_OWNER_BINDING.json'
        owner = load(Path(load(binding)['manifest']) if binding.exists() else RUN / 'framework/fresh_ccfa_current/CURRENT_DELIVERY.json')
        if binding.exists():
            assert sha(load(binding)['manifest']) == load(binding)['sha256']
        if 'main' in owner:
            for ext in ['pdf', 'png', 'svg']:
                value = owner['main'][ext]
                if isinstance(value, dict):
                    assert sha(value['path']) == value['sha256']
                    owner['main'][ext] = value['path']
            for key in ['verification', 'caption']:
                value = owner[key]
                if isinstance(value, dict):
                    assert sha(value['path']) == value['sha256']
                    owner[key] = value['path']
        elif 'files' in owner and 'review_entry' in owner:
            directory = Path(load(binding)['manifest']).parent
            owner['main'] = {k: str(directory / ('MM-GTGNNWR-compact-review.' + k)) for k in ['png', 'pdf', 'svg']}
            owner['verification'] = str(directory / 'Verification.json')
            owner['caption'] = str(directory / 'Fig1-caption.txt')
        if 'main' not in owner:
            directory = Path(owner['directory'])
            stem = 'MM-GTGNNWR-reference-rebuild' if (directory / 'MM-GTGNNWR-reference-rebuild.pdf').exists() else 'MM-GTGNNWR-Image26'
            owner['main'] = {k: str(directory / (stem + '.' + k)) for k in ['png', 'pdf', 'svg']}
            owner['verification'] = str(directory / 'Figure-verification.json')
            owner['caption'] = str(directory / 'Fig1-caption.txt')
        png = Path(owner['main']['png'])
        pdf = Path(owner['main']['pdf'])
        svg = Path(owner['main']['svg'])
        base = pdf.with_suffix('')
        if not png.exists():
            with fitz.open(pdf) as doc:
                doc[0].get_pixmap(dpi=600, alpha=False).save(png)
        qa = Path(owner['verification'])
        q = load(qa)
        n = owner.get('panel_count', 4 if any((s in str(pdf) for s in ['algorithm_focus', 'algorithm_readability_current'])) else 5 if any((s in str(pdf) for s in ['reference-rebuild', 'compact-review', 'reference-operators', 'dense-reference'])) else 14)
        kind = 'schematic regions'
        caption = Path(owner['caption']).read_text(encoding='utf8').strip()
        if owner.get('kind') == 'author_approved_full_native_pptx_a_d':
            new['pptx'] = owner['pptx']['path']
            new['complete_operator_legend'] = owner['caption']
            new['owner_caption_sha256'] = sha(owner['caption'])
            new['word_embedding_dpi'] = owner['word_embedding_dpi']
            new['approved_native_owner'] = load(binding)
        if 'algorithm_readability_current' in str(pdf):
            full_caption = CAP / 'Fig_1_FULL_OWNER.md'
            full_caption.write_text(caption + '\n\n' + (pdf.parent / 'Algorithm-details.txt').read_text(encoding='utf8'), encoding='utf8')
            new['complete_operator_legend'] = str(full_caption)
            new['owner_caption_sha256'] = sha(owner['caption'])
            caption = (RUN / 'author_revision_20261127/revision_round2/Fig1_PUBLICATION_CAPTION.md').read_text(encoding='utf8').strip()
        if 'algorithm_focus' in str(pdf):
            full_caption = CAP / 'Fig_1_FULL_OWNER.md'
            full_caption.write_text(caption + '\n\n' + (pdf.parent / 'Algorithm-details.txt').read_text(encoding='utf8'), encoding='utf8')
            new['complete_operator_legend'] = str(full_caption)
            new['owner_caption_sha256'] = sha(owner['caption'])
            caption = (RUN / 'author_revision_20261127/Fig1_ALGORITHM_FOCUS_CAPTION.md').read_text(encoding='utf8').strip()
        if any((s in str(pdf) for s in ['reference-operators', 'dense-reference'])):
            full_caption = CAP / 'Fig_1_FULL_OWNER.md'
            full_caption.write_text(caption + '\n', encoding='utf8')
            new['complete_operator_legend'] = str(full_caption)
            new['owner_caption_sha256'] = sha(owner['caption'])
            caption = (RUN / 'author_revision_20261127/Fig1_PUBLICATION_CAPTION.md').read_text(encoding='utf8').strip()
    elif label in mapping:
        base = mapping[label]
        pdf = base.with_suffix('.pdf')
        png = base.with_suffix('.png')
        svg = base.with_suffix('.svg')
        qa = Path(str(base) + '_QA.json')
        if label in ['Supplementary Fig. 18', 'Supplementary Fig. 19']:
            q = load(RUN / ('framework/' + base.name + '_QA.json'))
            qa = base.parent / 'SUPPLEMENT_DELIVERY.json'
            q['owner_label_correction_manifest'] = str(qa)
            q['panel_kind'] = 'schematic regions'
        else:
            q = load(qa)
        n = q.get('panels', q.get('primary_panels', q.get('data_axes', len(q.get('roles', [])))))
        kind = q.get('panel_kind', 'statistical data axes')
        if not n:
            n = len(q.get('axes', []))
        caption = Path(str(base) + '_CAPTION.md').read_text(encoding='utf8').strip()
    else:
        number = int(label.rsplit(' ', 1)[1])
        assert number in independent, label
        pdf = Path(prior['pdf'])
        png = Path(prior['png'])
        svg = Path(prior['svg'])
        qa = Path(prior['qa'])
        q = load(qa)
        n = prior['primary_panels']
        kind = prior.get('panel_kind', 'statistical data axes')
        retained = {6: ('coefficient_neural', 'S06_Neural_Coefficients_24_Panels', 'REPAIR_RECEIPT.json'), 7: ('coefficient_classical', 'S07_Classical_Coefficients_21_Panels', 'REPAIR_RECEIPT.json'), 8: ('simulation_diagnostics', 'S08_Simulation_Diagnostics_20_Panels', 'S08_Simulation_Diagnostics_20_Panels_QA.json'), 9: ('kernel_fields', 'S09_Kernel_Coefficients_21_Panels', 'REPAIR_RECEIPT.json'), 12: ('fusion', 'Fig3_AV51_fusion_24panel', 'FIGURE_QA.json'), 13: ('frame_content', 'Fig_04_Frame_Content_24', 'FIGURE_QA.json')}
        (folder, stem, receipt) = retained[number]
        base = ROOT / 'independent_appendix/figures' / folder / stem
        pdf = base.with_suffix('.pdf')
        png = base.with_suffix('.png')
        svg = base.with_suffix('.svg')
        qa = base.parent / receipt
        q = load(qa)
        caption = independent[number] + ' ' + prior['caption_text']
        new['independent_frozen_experiment'] = True
        new['main_eight_domain_result'] = False
    for p in [pdf, png, svg, qa]:
        assert p.is_file(), (label, p)
    with fitz.open(pdf) as doc:
        assert len(doc) == 1
        w = doc[0].rect.width * 25.4 / 72
        h = doc[0].rect.height * 25.4 / 72
        fonts = sorted({x[3] for x in doc[0].get_fonts()})
        assert any(('Helvetica' in x for x in fonts)), (label, fonts)
    if label == 'Fig. 1' and owner.get('placement_mm'):
        new['source_pdf_canvas_mm'] = [w, h]
        (w, h) = owner['placement_mm']
        assert abs(w / h - 183 / 170) < 1e-07
    if label in mapping or label == 'Fig. 1':
        assert not q.get('text_outside', []), (label, q['text_outside'])
        new['main_eight_domain_result'] = True
        new['independent_frozen_experiment'] = False
    caption = readable_caption(caption)
    if label in mapping:
        Path(str(base) + '_CAPTION.md').write_text(caption + '\n', encoding='utf8')
    if label.startswith('Fig.') and int(label.rsplit(' ', 1)[1]) >= 5:
        label = 'Fig. ' + str(int(label.rsplit(' ', 1)[1]) - 1)
    cap = CAP / (label.replace('.', '').replace(' ', '_') + '.md')
    cap.write_text(caption + '\n', encoding='utf8')
    new.update(label=label, primary_panels=int(n), panel_kind=kind, width_mm=w, height_mm=h, caption_text=caption, caption_path=str(cap), owner_manifest=str(qa), qa=str(qa), owner_manifest_sha256=sha(qa), source_data=q.get('source_manifest', prior.get('source_data', {})), png=str(png), pdf=str(pdf), svg=str(svg), export_sha256={x: sha(p) for (x, p) in [('png', png), ('pdf', pdf), ('svg', svg)]}, pdf_fonts=fonts)
    if label == 'Fig. 1' and owner.get('kind') == 'author_approved_full_native_pptx_a_d':
        new['source_data'] = owner['source_files']
    assert n > 0, (label, q.keys())
    figs.append(new)
base = own('interpretation', 'Discrepancy_Focused21')
qa = Path(str(base) + '_QA.json')
q = load(qa)
extra = dict(next((f for f in figs if f['label'] == 'Fig. 4')))
with fitz.open(base.with_suffix('.pdf')) as doc:
    w = doc[0].rect.width * 25.4 / 72
    h = doc[0].rect.height * 25.4 / 72
caption = readable_caption(Path(str(base) + '_CAPTION.md').read_text(encoding='utf8'))
cap = CAP / 'Supplementary_Fig_24.md'
cap.write_text(caption, encoding='utf8')
extra.update(label='Supplementary Fig. 24', primary_panels=19, width_mm=w, height_mm=h, caption_text=caption, caption_path=str(cap), qa=str(qa), owner_manifest=str(qa), owner_manifest_sha256=sha(qa), source_data=q['source_manifest'], png=str(base.with_suffix('.png')), pdf=str(base.with_suffix('.pdf')), svg=str(base.with_suffix('.svg')), export_sha256={ext: sha(base.with_suffix('.' + ext)) for ext in ['png', 'pdf', 'svg']})
figs.append(extra)
mechanism = RUN / 'visual_redesign_20261127'
native_mechanism = RUN / 'author_revision_20261127/revision_round2/mechanism'
if (RUN / 'author_revision_20261130/mechanism_revision/NATIVE_MECHANISM_MANIFEST.json').exists():
    native_mechanism = RUN / 'author_revision_20261130/mechanism_revision'
if (native_mechanism / 'NATIVE_MECHANISM_MANIFEST.json').exists():
    mechanism = native_mechanism
if (RUN / 'author_revision_20261130/full_readthrough/mechanism_city/native/NATIVE_MECHANISM_MANIFEST.json').exists():
    mechanism = RUN / 'author_revision_20261130/full_readthrough/mechanism_city/native'
if (RUN / 'author_revision_20261130/full_readthrough/mechanism_refinement/native/NATIVE_MECHANISM_MANIFEST.json').exists():
    mechanism = RUN / 'author_revision_20261130/full_readthrough/mechanism_refinement/native'
if (mechanism / 'MECHANISM_MANIFEST.json').exists():
    base = mechanism / 'Urban-perception-landscape'
    pdf = base.with_suffix('.pdf')
    png = base.with_suffix('.png')
    svg = base.with_suffix('.svg')
    qa = mechanism / 'MECHANISM_MANIFEST.json'
    q = load(qa)
    with fitz.open(pdf) as doc:
        w = doc[0].rect.width * 25.4 / 72
        h = doc[0].rect.height * 25.4 / 72
        fonts = sorted({x[3] for x in doc[0].get_fonts()})
    caption = 'Urban conditions, expressed perceptions and mental-health burden. a, Physical measurements and platform-derived perceptions are matched by environmental attribute, place and year across eight dimensions. b, Fitting-reference adverse ranks distinguish shared environmental level, M = (O + S) / 2, from signed discrepancy, D = S − O. Positive discrepancy denotes more adverse platform expression relative to measured conditions. c, Model associations with frequent mental-distress burden vary across places, years and 13 demographic and socioeconomic community attributes. Stress, restoration and daily activity are candidate explanatory pathways; they were not measured as mediators. d, Registered canopy planting, pocket greening and footway infill change raw physical indicators within feasibility limits. Perceptions, graph relations, source context, geometry, model parameters and factual regression anchors remain fixed; the affected objective ranks, shared levels and discrepancies are re-encoded. Mean projected burden and the absolute gap between community groups are assessed together. Solid connections represent model associations and dashed boundaries identify candidate pathways. Conceptual glyphs encode no measured magnitude.'
    caption = (mechanism / 'Mechanism-caption.txt').read_text(encoding='utf8')
    cap = CAP / 'Fig_10.md'
    cap.write_text(caption + '\n', encoding='utf8')
    figs.append(dict(label='Fig. 10', primary_panels=q.get('panels', 3), panel_kind='schematic regions', width_mm=w, height_mm=h, caption_text=caption, caption_path=str(cap), owner_manifest=str(qa), qa=str(qa), owner_manifest_sha256=sha(qa), source_data=q['source_manifest'], pptx=str(base.with_suffix('.pptx')), png=str(png), pdf=str(pdf), svg=str(svg), export_sha256={x: sha(p) for (x, p) in [('png', png), ('pdf', pdf), ('svg', svg)]}, pdf_fonts=fonts, main_eight_domain_result=True, independent_frozen_experiment=False))
elif (mechanism / 'NATIVE_MECHANISM_MANIFEST.json').exists():
    qa = mechanism / 'NATIVE_MECHANISM_MANIFEST.json'
    q = load(qa)
    assert q['visual_review_status'] == 'rendered_review_complete'
    for value in q['files'].values():
        assert sha(value['path']) == value['sha256']
    pdf = Path(q['files']['pdf']['path'])
    png = Path(q['files']['png']['path'])
    svg = Path(q['files']['svg']['path'])
    with fitz.open(pdf) as doc:
        assert len(doc) == 1 and (not doc[0].get_images(full=True))
        w = doc[0].rect.width * 25.4 / 72
        h = doc[0].rect.height * 25.4 / 72
        fonts = sorted({x[3] for x in doc[0].get_fonts()})
    caption = Path(q['caption']).read_text(encoding='utf8')
    cap = CAP / 'Fig_10.md'
    cap.write_text(caption + '\n', encoding='utf8')
    figs.append(dict(label='Fig. 10', primary_panels=q.get('panels', 1), panel_kind='schematic regions', width_mm=w, height_mm=h, caption_text=caption, caption_path=str(cap), owner_manifest=str(qa), qa=str(qa), owner_manifest_sha256=sha(qa), source_data=q['source_manifest'], pptx=q['files']['pptx']['path'], png=str(png), pdf=str(pdf), svg=str(svg), export_sha256={x: sha(p) for (x, p) in [('png', png), ('pdf', pdf), ('svg', svg)]}, pdf_fonts=fonts, main_eight_domain_result=True, independent_frozen_experiment=False, native_vector_geometry=True))
comparison = RUN / 'model_refinement_20261127/postprocess/comparison_figure'
qa = comparison / 'MANIFEST.json'
q = load(qa)
assert q['panels'] == 20 and (not q['text_outside'])
for value in q['export_files'].values():
    assert sha(value['path']) == value['sha256']
pdf = Path(q['export_files']['pdf']['path'])
png = Path(q['export_files']['png']['path'])
svg = Path(q['export_files']['svg']['path'])
with fitz.open(pdf) as doc:
    assert len(doc) == 1
    w = doc[0].rect.width * 25.4 / 72
    h = doc[0].rect.height * 25.4 / 72
    fonts = sorted({x[3] for x in doc[0].get_fonts()})
caption = Path(q['caption']).read_text(encoding='utf8')
cap = CAP / 'Supplementary_Fig_25.md'
cap.write_text(caption + '\n', encoding='utf8')
figs.append(dict(label='Supplementary Fig. 25', primary_panels=20, panel_kind='statistical data axes', width_mm=w, height_mm=h, caption_text=caption, caption_path=str(cap), owner_manifest=str(qa), qa=str(qa), owner_manifest_sha256=sha(qa), source_data=q['source_manifest'], png=str(png), pdf=str(pdf), svg=str(svg), export_sha256={x: sha(p) for (x, p) in [('png', png), ('pdf', pdf), ('svg', svg)]}, pdf_fonts=fonts, main_eight_domain_result=False, independent_frozen_experiment=False, scientific_role='separately_registered_model_specification_sensitivity'))
from author_readthrough_bindings import apply_bindings
figs = apply_bindings(figs)
from author_dec1_bindings import bind as bind_dec1
figs = bind_dec1(figs)
assert len(figs) == (34 if (RUN / 'author_revision_20261201/READY_BINDINGS.json').exists() else 36)
figs.sort(key=lambda f: (f['label'].startswith('Supplementary'), int(f['label'].rsplit(' ', 1)[1])))
dataaxes = sum((f['primary_panels'] for f in figs if f['panel_kind'] != 'schematic regions'))
catalog = dict(status='rendered_eight_domain_review_candidate', figures=figs, figure_count=len(figs), statistical_plate_count=sum((f['panel_kind'] != 'schematic regions' for f in figs)), statistical_data_axes=dataaxes, measurement_dimensions=8, paired_native_tract_years=7584, total_native_tract_years=8440, all_main_dependent_results_refreshed=True, independent_frozen_experiment_figures=[f'Supplementary Fig. {n}' for n in independent], benchmark_receipt=str(RUN / 'benchmark/scored/RESULTS.json'), postprocess_receipt=str(RUN / 'postprocess/NEW8_POSTPROCESS_DELIVERY.json'), residual_receipt=str(RUN / 'manuscript_revision/residual/RESULTS.json'), old_releases_modified=False)
(ROOT / 'CURRENT_ARTIFACT_CATALOG.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding='utf8')
page = ['<!doctype html><meta charset="utf-8"><title>Eight-domain figure review</title><style>body{font:15px Arial;background:#eef1f4;margin:24px}article{background:white;padding:18px;margin:18px auto;max-width:1000px}img{max-width:100%;height:auto}p{line-height:1.5}a{color:#244791}h2{font-size:19px}</style><h1>Complete eight-domain artwork</h1>']
preview_dir = ROOT / 'review_previews'
preview_dir.mkdir(exist_ok=True)
for f in figs:
    preview = preview_dir / (f['label'].replace('.', '').replace(' ', '_') + '.png')
    with fitz.open(f['pdf']) as document:
        document[0].get_pixmap(dpi=140, alpha=False).save(preview)
    f['review_preview'] = str(preview)
    f['review_preview_source_pdf_sha256'] = f['export_sha256']['pdf']
    f['review_preview_sha256'] = sha(preview)
    page.append(f'''<article><h2>{html.escape(f['label'])} · {f['primary_panels']} panels</h2><img loading="lazy" src="{preview.as_uri()}"><p>{html.escape(f['caption_text'])}</p><a href="{Path(f['pdf']).as_uri()}">Editable PDF</a> · <a href="{Path(f['svg']).as_uri()}">SVG</a></article>''')
(ROOT / 'CURRENT_ARTIFACT_CATALOG.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding='utf8')
(ROOT / 'FIGURE_REVIEW.html').write_text('\n'.join(page), encoding='utf8')
print(json.dumps(dict(figures=len(figs), statistical_axes=dataaxes, catalog=str(ROOT / 'CURRENT_ARTIFACT_CATALOG.json')), ensure_ascii=False))
