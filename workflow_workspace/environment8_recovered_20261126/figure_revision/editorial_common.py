"""Reuse the approved native Geo plotting grammar with eight named dimensions."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import importlib.util, sys
G = Path(_release_path('STUDY_WORKSPACE', '.'))
APPROVED = G / 'journal_quality_revision_20261124'
sys.path.insert(0, str(APPROVED))
spec = importlib.util.spec_from_file_location('approved_geo_editorial', APPROVED / 'editorial_common.py')
approved = importlib.util.module_from_spec(spec)
spec.loader.exec_module(approved)
globals().update({k: v for (k, v) in vars(approved).items() if not k.startswith('__')})
ROOT = Path(__file__).resolve().parent
R = G / 'author_code_alignment_20261122'
RUN = G / 'environment8_recovered_20261126'
DIM = ['D1', 'D2', 'D3', 'D4', 'D6', 'D7', 'D8', 'D10']
DN = ['Natural space', 'Urban form', 'Walkability', 'Safety', 'Vitality', 'Heat', 'Air quality', 'Traffic']
FULLNAMES = DN.copy()
import re
DISPLAY_NAMES = {'Green–blue space': 'Natural space', 'Green-blue space': 'Natural space', 'Green / blue': 'Natural space', 'Green–blue': 'Natural space', 'Density / openness': 'Urban form', 'Density /\nopenness': 'Urban form', 'Density': 'Urban form', 'Walking access': 'Walkability', 'Walking': 'Walkability', 'Safety / disorder': 'Safety', 'Safety /\ndisorder': 'Safety', 'Activity opportunity': 'Vitality', 'Activity': 'Vitality', 'Surface heat proxy': 'Heat', 'Surface heat': 'Heat', 'Regional traffic conditions': 'Traffic', 'Regional traffic': 'Traffic', 'Hispanic / Latino': 'Hispanic share'}

def display_text(value):
    for (old, new) in sorted(DISPLAY_NAMES.items(), key=lambda q: -len(q[0])):
        if old in ['Density', 'Walking', 'Activity'] and value != old:
            continue
        value = re.sub('(?<![A-Za-z])' + re.escape(old) + '(?![A-Za-z])', lambda _: new, value)
    return value
_native_ax = ax

def ax(f, x, y, w, h, title, role=None):
    a = _native_ax(f, x, y, w, h, display_text(title), role)
    a._data_role = role or title
    a._role_index = len(f._roles) - 1
    return a
_native_geo_draw = geo_draw

def geo_draw(f, a, values, field, norm, parts, year):
    n = _native_geo_draw(f, a, values, field, norm, parts, year)
    a.set_xlabel('')
    a.set_ylabel('')
    if getattr(f, '_quiet_missing', False):
        for collection in list(a.collections):
            if collection.get_hatch():
                collection.remove()
    return n
_native_save = save

def save(f, out, stem, caption, pins, **extra):
    labels = []
    for a in f.axes:
        if not hasattr(a, '_data_role') or not a.axison:
            continue
        role = a._data_role.lower()
        title = a.get_title(loc='left').lower()
        if 'graph-induced highest25%' in role:
            a.set_xlabel('Contrast (milli-pp)')
            a.set_ylabel('Dimension')
        elif 'all three relations,two strengths,eight dimensions' in role:
            a.set_xlabel('Contrast (milli-pp)')
            a.set_ylabel('Dimension')
        elif 'every saved configuration gradient' in role:
            if 'objective / perception' in title:
                a.set_xlabel('Objective sensitivity (pp)')
                a.set_ylabel('Perception sensitivity (pp)')
            else:
                a.set_xlabel('Sensitivity (pp)')
                a.set_ylabel('Configuration')
        elif 'residual moran indices' in role:
            a.set_xlabel('Year')
            a.set_ylabel("Moran's I")
        elif 'complete held calibration' in role:
            a.set_xlabel('Observed (%)')
        elif 'every held signed residual' in role:
            a.set_xlabel('Error (pp)')
        elif 'all paired native tract-year discrepancy' in role:
            a.set_ylabel('Observations (jittered)')
        elif 'all13attributes×8environmental dimensions' in role:
            a.set_ylabel('Community attribute')
        elif 'all32direction records/year' in role or 'all32matched comparator-minus-mm' in role:
            a.set_xlabel('Year')
            metric = next((s for s in ['ΔRMSE', 'RMSE', 'MAE', 'R²', 'Bias'] if s.lower() in title), None)
            if metric:
                a.set_ylabel(metric + (' (pp)' if metric != 'R²' else ''))
        elif 'all2880seed-direction' in role or 'all960method-direction' in role or 'all896paired comparator-direction' in role:
            a.set_ylabel('Model')
        if not a.get_xlabel():
            if 'annual' in role or 'annual' in title:
                a.set_xlabel('Year')
            elif 'community' in role and 'contrast' in role:
                a.set_xlabel('Group contrast (0.001 pp)')
            elif 'removal-response curve' in role:
                a.set_xlabel('Community percentile')
            elif 'importance' in role:
                a.set_xlabel('Importance (%)')
            elif 'median absolute' in role:
                a.set_xlabel('Absolute sensitivity (pp)')
            elif 'gradient' in role or 'sensitivity' in role:
                a.set_xlabel('Sensitivity (pp)')
        if not a.get_ylabel():
            if getattr(a, '_rich_is_map', False):
                pass
            elif 'contrast' in role or 'importance' in role or 'local discrepancy gradient' in role:
                a.set_ylabel('Dimension')
            elif 'removal-response curve' in role:
                a.set_ylabel('Response (milli-pp)')
        a.tick_params(axis='both', labelbottom=True, labelleft=True)
        labels.append(dict(role=a._data_role, xlabel=a.get_xlabel(), ylabel=a.get_ylabel()))
    for item in f.findobj(mpl.text.Text):
        if item.get_text():
            if item.get_text() == 'Density' and any((item is a.yaxis.label for a in f.axes)):
                continue
            item.set_text(display_text(item.get_text()))
    caption = display_text(caption)
    caption = re.sub('\\b(?:New|new|fresh|updated) eight-domain\\s+', '', caption)
    caption = caption.replace(' under the eight-domain model', '').replace('newly fitted eight-domain checkpoints', 'saved model checkpoints')
    caption = caption.replace('New eight-domain model gradients are displayed; no value filling or boundary transfer is applied.', '')
    from layout_refinement import refine
    refinement = refine(f, stem, compactify, helvetica)
    extra['axis_labels'] = [dict(role=getattr(a, '_data_role', ''), xlabel=a.get_xlabel(), ylabel=a.get_ylabel(), map=getattr(a, '_rich_is_map', False)) for a in f.axes if hasattr(a, '_data_role')]
    extra['author_layout_refinement'] = refinement
    removed = {}
    for r in refinement['removed_titles']:
        if r.get('title') and r.get('letter'):
            removed.setdefault(display_text(r['title']), []).append(r['letter'])
    keys = []
    for (name, letters) in removed.items():
        if name.lower() in caption.lower() or not name:
            continue
        keys.append(', '.join(letters) + ', ' + name.lower())
    if keys:
        caption += ' Panel descriptions: ' + '; '.join(keys) + '.'
    return _native_save(f, out, stem, caption, pins, **extra)
