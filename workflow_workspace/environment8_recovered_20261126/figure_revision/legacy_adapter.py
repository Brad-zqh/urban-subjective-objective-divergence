"""Presentation-only adapter for the six separately registered appendix plates."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import sys, json
sys.path.insert(0, _release_path('STUDY_WORKSPACE', 'journal_quality_revision_20261124'))
from native_layout import compactify as native_compactify, native_font
from layout_refinement import refine

def compactify(fig):
    if getattr(fig, '_author_refined', False):
        return
    native_compactify(fig)
    import provided_helvetica as font
    primary = fig._primary
    (w, h) = fig.get_size_inches() * 25.4
    if not hasattr(fig, '_roles'):
        fig._roles = []
    for (i, a) in enumerate(primary):
        pos = a.get_position()
        rect = [pos.x0 * w, (1 - pos.y1) * h, pos.width * w, pos.height * h]
        if i >= len(fig._roles):
            fig._roles.append(dict(letter=chr(97 + i), role=a.get_title(loc='left'), rectangle_mm=rect))
        else:
            fig._roles[i]['rectangle_mm'] = rect
        a._role_index = i
        a._data_role = fig._roles[i].get('role', a.get_title(loc='left'))
        a._retain_short_title = True
        (lo, hi) = a.get_xlim()
        if 2010 < lo < 2016 and 2020 < hi < 2028:
            a.set_xlabel('Year')
        is_field = any((type(c).__name__ == 'QuadMesh' for c in a.collections))
        if is_field:
            a.set_xlabel('u')
            a.set_ylabel('v')
        if not a.get_xlabel():
            labels = [x.get_text() for x in a.get_xticklabels()]
            role = a._data_role.lower()
            title = a.get_title(loc='left').lower()
            if any((x in ['64 dirs', 'Median', 'Mean'] for x in labels)):
                a.set_xlabel('Summary')
            elif 'paired' in role or any((x in ['Full', 'No AV', 'Cover'] for x in labels)):
                a.set_xlabel('Model')
            elif 'gain' in role or 'gain' in title:
                a.set_xlabel('RMSE gain (pp)' if 'RMSE' in a.get_title(loc='left') or 'no-av' in role else 'Summary')
            elif 'unique evaluation' in role or any((x in ['All', 'Raw', 'Active'] for x in labels)):
                a.set_xlabel('Support')
        if not a.get_ylabel() and is_field:
            a.set_ylabel('v')
    result = refine(fig, 'independent_appendix', lambda f: None, font)
    import matplotlib as mpl
    for a in fig.findobj(mpl.axes.Axes):
        if a.get_title() == 'Year' and 2010 < min(a.get_ylim()) < 2016 and (2020 < max(a.get_ylim()) < 2028):
            a.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: str(int(v))))
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    (w, h) = fig.get_size_inches() * 25.4
    rows = []
    for a in sorted(primary, key=lambda a: -a.get_position().y1):
        top = (1 - a.get_position().y1) * h
        if not rows or abs(top - rows[-1]['top']) > 0.6:
            rows.append(dict(top=top, axes=[]))
        rows[-1]['axes'].append(a)
    previous = None
    for row in rows:
        bounds = [a.get_tightbbox(ren) for a in row['axes']]
        top = min((h - b.y1 / fig.bbox.height * h for b in bounds))
        bottom = max((h - b.y0 / fig.bbox.height * h for b in bounds))
        shift = 0 if previous is None else max(0, previous + 1.4 - top)
        row['shift'] = shift
        previous = bottom + shift
    total = max((r['shift'] for r in rows)) if rows else 0
    if total > 0.01:

        def shift_at(top):
            return min(rows, key=lambda r: abs(r['top'] - top))['shift']
        positions = {a: a.get_position().frozen() for a in fig.axes}
        texts = [(t, *t.get_position()) for t in fig.texts]
        legends = []
        for a in fig.axes:
            leg = a.get_legend()
            if leg is not None:
                b = leg.get_window_extent(ren)
                z = a.get_window_extent(ren)
                if b.y0 < z.y0 - 1 or b.y1 > z.y1 + 1:
                    legends.append((leg, b, shift_at((1 - a.get_position().y1) * h)))
        for leg in fig.legends:
            b = leg.get_window_extent(ren)
            legends.append((leg, b, 0 if b.y1 / fig.bbox.height > 0.8 else total))
        pixelheight = fig.bbox.height
        pixelwidth = fig.bbox.width
        newh = h + total
        fig.set_size_inches(w / 25.4, newh / 25.4)
        for (a, p) in positions.items():
            top = (1 - p.y1) * h
            dy = shift_at(top)
            a.set_position([p.x0, (p.y0 * h + total - dy) / newh, p.width, p.height * h / newh])
        for (t, x, y) in texts:
            top = (1 - y) * h
            dy = 0 if top < rows[0]['top'] - 6 else shift_at(top)
            t.set_position((x, (y * h + total - dy) / newh))
        for (leg, b, dy) in legends:
            leg.borderaxespad = 0
            leg.set_loc('lower left')
            leg.set_bbox_to_anchor((b.x0 / pixelwidth, (b.y0 / pixelheight * h + total - dy) / newh), transform=fig.transFigure)
        fig._H = fig._height = fig._target_height_mm = newh
        fig.canvas.draw()
    for role in fig._roles:
        if 'rect_mm' in role:
            role['rect_mm'] = role['rectangle_mm'].copy()
    fig._author_refined = True
    return result
