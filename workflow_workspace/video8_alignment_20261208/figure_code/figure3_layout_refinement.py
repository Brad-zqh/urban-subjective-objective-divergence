"""Remove empty bands while preserving axes in physical units and all plotted data."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import re
import numpy as np
from matplotlib.text import Text
DOMAINS = {'Natural space', 'Urban form', 'Walkability', 'Safety', 'Vitality', 'Heat', 'Air quality', 'Traffic'}
COMPARATORS = {'OLS', 'Ridge', 'GWR', 'GTWR', 'GNNWR', 'GTNNWR', 'GCNNWR', 'GTCNNWR', 'Full MM', 'No graph', 'No ST weights', 'No ST weighting', 'No discrepancy', 'No video', 'Coverage only', 'No completion', 'No 2020 fill', 'RMSE', 'MAE', 'R²'}
ACTIONS = {'Canopy planting', 'Pocket greening', 'Footway infill'}
ATTRIBUTES = {'Income', 'Poverty', 'Education', 'Unemployment', 'Black share', 'Hispanic share', 'Male share', 'Under 18', 'Age 65+', 'Children', 'Older adults', 'Transit commute', 'Transit use', 'Walk commute', 'Rent burden', 'Population', 'Adjacent', 'Road', 'Commuting', 'Temporal'}

def metric_text(s):
    s = re.sub('(?m)\\b(R²|R\\^2|RMSE|MAE)\\s+(?![=])(?=[−+\\-\\d])', '\\1 = ', s)
    return re.sub('\\bn=(?=\\d)', 'n = ', s)

def short_title(s, is_map=False):
    if is_map:
        m = re.search('\\b20\\d\\d\\b', s)
        return m.group(0) if m else ''
    if s in DOMAINS or s in COMPARATORS or s in ACTIONS or (s in ATTRIBUTES):
        return s
    if s.endswith(' ranks') and s[:-6] in ['RMSE', 'MAE', 'R²']:
        return s[:-6]
    first = s.split(' · ')[0]
    if first in DOMAINS or first in ATTRIBUTES or first in ACTIONS:
        return first
    if re.fullmatch('(?:GNN|GTN|GCN|GTC) · (?:RMSE|MAE|R²|Bias)', s):
        return s
    return ''

def refine(fig, stem, compactify, helvetica):
    original_height = float(fig.get_size_inches()[1] * 25.4)
    removed = []
    map_axes = []
    date_axes = []
    for (i, a) in enumerate(fig.axes):
        if not hasattr(a, '_data_role'):
            continue
        if not a.axison:
            a.set_xticks([])
            a.set_yticks([])
        is_map = getattr(a, '_rich_is_map', False)
        title = a.get_title(loc='left')
        new = title if getattr(a, '_retain_short_title', False) else short_title(title, is_map)
        if title != new:
            removed.append(dict(axis=i, title=title))
        a.set_title(new, loc='left', pad=1)
        if is_map:
            a.set_xlabel('')
            a.set_ylabel('')
            map_axes.append(a)
        else:
            (low, high) = a.get_xlim()
            year_axis = 2010 < low < 2016 and 2020 < high < 2028
            ticks = a.get_xticks()
            labs = [t.get_text() for t in a.get_xticklabels()]
            if year_axis:
                years = list(range(2014, 2024))
                a.set_xticks(years, labels=[str(y) for y in years])
                date_axes.append(i)
            elif len(labs) >= 2 and all((re.fullmatch('20\\d\\d', s) for s in labs)) and (-1 < low < 1) and (high < 15):
                (left, right) = (int(labs[0]), int(labs[-1]))
                locations = np.linspace(ticks[0], ticks[-1], right - left + 1)
                a.set_xticks(locations, labels=[str(y) for y in range(left, right + 1)])
                date_axes.append(i)
            if i in date_axes:
                a.tick_params(axis='x', labelrotation=0 if getattr(a, '_horizontal_year_ticks', False) else 90, labelsize=5.5, pad=0.7)
                a.set_xlabel('Year', labelpad=1)
    for t in fig.findobj(Text):
        if t.get_text():
            t.set_text(metric_text(t.get_text()))
    for t in list(fig.texts):
        s = t.get_text()
        if ' · median ' in s or '  ·  median ' in s:
            removed.append(dict(figure_text=s))
            t.set_text(s.split('·')[0].strip())
        elif s.startswith(('Colour:', 'Units:', 'Curves:', 'Eight rings:', 'Burden and gap changes use', 'Canopy planting: spatial response', 'Baseline sensitivity to', 'Graph-induced group contrast')):
            removed.append(dict(figure_text=s))
            t.remove()
    if map_axes:
        x0 = min((a.get_xlim()[0] for a in map_axes))
        x1 = max((a.get_xlim()[1] for a in map_axes))
        y0 = min((a.get_ylim()[0] for a in map_axes))
        y1 = max((a.get_ylim()[1] for a in map_axes))
        for a in map_axes:
            a.set_xlim(x0, x1)
            a.set_ylim(y0, y1)
    compactify(fig)
    helvetica.apply(fig)
    fig.canvas.draw()
    for a in fig.axes:
        a.set_position(a.get_position())
    for (left, right) in getattr(fig, '_matched_height_axes', []):
        p = left.get_position()
        q = right.get_position()
        right.set_position([q.x0, p.y0, q.width, p.height])
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    (width, height) = fig.get_size_inches() * 25.4
    sy = height / fig.bbox.height
    sx = width / fig.bbox.width
    occupied = []
    axes_positions = {}
    legends = []

    def interval(b):
        if b is not None:
            occupied.append((max(0, b.y0 * sy), min(height, b.y1 * sy)))
    for a in fig.axes:
        p = a.get_position()
        axes_positions[a] = (p.x0 * width, p.y0 * height, p.width * width, p.height * height)
        leg = a.get_legend()
        outside = False
        if leg is not None:
            b = leg.get_window_extent(ren)
            z = a.get_window_extent(ren)
            outside = b.y0 < z.y0 - 1 or b.y1 > z.y1 + 1 or b.x0 < z.x0 - 1 or (b.x1 > z.x1 + 1)
            if outside:
                leg.set_visible(False)
        interval(a.get_tightbbox(ren))
        interval(a.get_window_extent(ren))
        if outside:
            leg.set_visible(True)
            b = leg.get_window_extent(ren)
            interval(b)
            legends.append((leg, b.x0 * sx, b.y0 * sy))
    for leg in fig.legends:
        b = leg.get_window_extent(ren)
        interval(b)
        legends.append((leg, b.x0 * sx, b.y0 * sy))
    texts = []
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            b = t.get_window_extent(ren)
            interval(b)
            (x, y) = t.get_position()
            texts.append((t, x * width, y * height))
    intervals = []
    for (lo, hi) in sorted(occupied):
        if not intervals or lo > intervals[-1][1]:
            intervals.append([lo, hi])
        else:
            intervals[-1][1] = max(intervals[-1][1], hi)
    cuts = []
    gap = 1000.0
    outer = 2.0
    if intervals:
        if intervals[0][0] > outer:
            cuts.append((0, intervals[0][0] - outer))
        for ((_, lo), (hi, _)) in zip(intervals, intervals[1:]):
            if hi - lo > gap:
                cuts.append((lo + gap / 2, hi - gap / 2))
        if height - intervals[-1][1] > outer:
            cuts.append((intervals[-1][1] + outer, height))

    def mapped(y):
        return y - sum((min(max(y - lo, 0), hi - lo) for (lo, hi) in cuts))
    new_height = height - sum((hi - lo for (lo, hi) in cuts))
    assert new_height > 0
    fig.set_size_inches(width / 25.4, new_height / 25.4, forward=True)
    for (a, (x, y, w, h)) in axes_positions.items():
        assert abs(mapped(y + h) - mapped(y) - h) < 1e-05, (stem, 'cut through data axes')
        a.set_position([x / width, mapped(y) / new_height, w / width, h / new_height])
    for (t, x, y) in texts:
        t.set_position((x / width, mapped(y) / new_height))
    for (leg, x, y) in legends:
        leg.borderaxespad = 0
        if hasattr(leg, 'set_loc'):
            leg.set_loc('lower left')
        else:
            leg._loc = 3
        leg.set_bbox_to_anchor((x / width, mapped(y) / new_height), transform=fig.transFigure)
    fig._H = new_height
    fig._target_height_mm = new_height
    if hasattr(fig, '_height'):
        fig._height = new_height
    for a in fig.axes:
        index = getattr(a, '_role_index', None)
        if index is not None:
            p = a.get_position()
            fig._roles[index]['rectangle_mm'] = [round(v, 4) for v in [p.x0 * width, (1 - p.y1) * new_height, p.width * width, p.height * new_height]]
    ordered = sorted(range(len(fig._roles)), key=lambda j: (fig._roles[j]['rectangle_mm'][1], fig._roles[j]['rectangle_mm'][0]))
    lookup = {j: chr(97 + k) if k < 26 else 'a' + chr(97 + k - 26) for (k, j) in enumerate(ordered)}
    for r in removed:
        if 'axis' in r:
            j = getattr(fig.axes[r['axis']], '_role_index', None)
            if j is not None:
                r['letter'] = lookup[j]
    fig.canvas.draw()
    return dict(original_height_mm=original_height, final_height_mm=new_height, removed_empty_band_mm=height - new_height, empty_band_cuts_mm=cuts, axis_heights_preserved=True, year_tick_axes=date_axes, full_year_ticks=list(range(2014, 2024)), map_axis_words_removed=len(map_axes), removed_titles=removed, matched_map_statistic_edges=len(getattr(fig, '_matched_height_axes', [])))
