"""Project timestamped detection boxes into image-plane track candidates."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from archive_citywalk_a800_dynamic_shards_20261109 import FIELDS, digest, read_rows, write_once
from run_citywalk_motion_av_pilot_v1 import associate
ROOT = Path(__file__).resolve().parent / 'citywalk_a800_timestamped_boxes_20261110'
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
VEHICLES = {'car', 'motorcycle', 'bus', 'truck'}

def features(row):
    boxes = row['boxes']
    diagonal = np.hypot(row['box_image_height'], row['box_image_width'])
    detections = [[(np.array(b[1:5]), b[0]) for b in group] for group in boxes]
    (tracks, active) = ([], {})
    for frame in range(49):
        next_active = {}
        for (left, right, label, _) in associate(detections[frame], detections[frame + 1], IDENTITY, diagonal):
            (left, right) = (int(left), int(right))
            idx = active.get(left)
            if idx is None:
                idx = len(tracks)
                tracks.append(dict(label=label, members=[[frame, left]]))
            tracks[idx]['members'].append([frame + 1, right])
            next_active[right] = idx
        active = next_active
    kept = [track for track in tracks if len(track['members']) >= 3]
    counts = Counter()
    seconds = Counter()
    for track in kept:
        members = track['members']
        (start, end) = (members[0][0], members[-1][0])
        duration = round((end - start) / 5, 3)
        track.update(start_nominal_s=row['frames'][start]['nominal_source_time_s'], end_nominal_s=row['frames'][end]['nominal_source_time_s'], visible_span_s=duration, boundary_censored=start == 0 or end == 49)
        counts[track['label']] += 1
        seconds[track['label']] += duration
    return {**{field: row[field] for field in FIELDS}, 'clip_sha256': row['clip_sha256'], 'recipe': 'citywalk-image-plane-iou03-5fps-min3-v1', 'short_tracklets_by_class': dict(counts), 'image_plane_visible_track_seconds_by_class': dict(seconds), 'vehicle_tracklet_candidates': sum((n for (label, n) in counts.items() if label in VEHICLES)), 'tracks': kept, 'camera_motion_corrected': False, 'scientific_admission': 0}

def main():
    for folder in sorted(ROOT.glob('P*_*')):
        status = folder / 'STATUS_NO_PRIVATE_DATA.json'
        source = folder / 'BOXES_LOCAL_ONLY.jsonl'
        result = folder / 'IMAGE_PLANE_TRACKS_NO_PRIVATE_DATA.json'
        if result.exists() or not status.exists() or (not source.exists()):
            continue
        status_row = json.loads(status.read_bytes())
        if status_row['stage'] != 'boxes_archived':
            continue
        before = digest(source.read_bytes())
        assert before == status_row['result']['output_sha256']
        features_out = [features(row) for row in read_rows(source)]
        assert len(features_out) == status_row['result']['accepted']
        data = b''.join((json.dumps(row, allow_nan=False).encode() + b'\n' for row in features_out))
        write_once(folder / 'IMAGE_PLANE_TRACKS_LOCAL_ONLY.jsonl', data)
        counts = Counter()
        for row in features_out:
            counts.update(row['short_tracklets_by_class'])
        report = dict(at=datetime.now().astimezone().isoformat(), windows=len(features_out), counts=dict(counts), windows_with_tracklet=sum((bool(r['tracks']) for r in features_out)), source_sha256=before, output_sha256=digest(data), science_admitted=0)
        write_once(result, (json.dumps(report) + '\n').encode())
        print(folder.name, json.dumps(report), flush=True)
if __name__ == '__main__':
    main()
