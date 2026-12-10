"""Bounded clip-level visible object counts using the verified historical YOLO recipe."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from itertools import islice
import os
from pathlib import Path
import subprocess
import tempfile
import time
ROOT = Path(__file__).resolve().parent
WEIGHTS = Path(_release_path('PUBLIC_ASSET_ROOT', 'data/cache/models/yolo11n.pt'))
WEIGHT_SHA = '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
CLASS_IDS = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
VEHICLES = ('car', 'motorcycle', 'bus', 'truck')
RECIPE = 'citywalk-yolo11n-clip10s-fps5-960-img640-conf025-fp32-v1'
INPUT = ROOT / 'CITYWALK_PANNS_AUDIO_FEATURES_LOCAL_ONLY.jsonl'
OUTPUT = ROOT / 'CITYWALK_DYNAMIC_CLIP_COUNTS_LOCAL_ONLY.jsonl'
STATUS = ROOT / 'CITYWALK_DYNAMIC_CLIP_STATUS_NO_PRIVATE_DATA.json'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda : file.read(2 ** 20), b''):
            h.update(chunk)
    return h.hexdigest()

def run(limit, *, verified_sources=None, prepare_workers=1):
    assert prepare_workers in (1, 2)
    from run_cityscapes_frame_features import commit_headroom
    from run_citywalk_local_modalities import base, save_json, save_rows
    if commit_headroom() < 5 * 2 ** 30:
        save_json(STATUS, {'stage': 'resource_gate', 'new_clips': 0})
        return
    assert digest(WEIGHTS) == WEIGHT_SHA
    os.environ['YOLO_CONFIG_DIR'] = str(ROOT / 'ultralytics_runtime')
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['WANDB_DISABLED'] = 'true'
    import cv2
    import torch
    from ultralytics import YOLO, settings
    settings.update({'sync': False})
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    model = YOLO(str(WEIGHTS))
    sources = {vid: Path(path) for (vid, path, _) in base.load_sources()}
    old = [json.loads(line) for line in OUTPUT.read_text().splitlines()] if OUTPUT.exists() else []

    def key(row):
        return (row['source_sha256'], row['audio_start_s'], row['audio_end_s'])
    known = {key(row) for row in old}
    targets = [json.loads(line) for line in INPUT.read_text().splitlines()]
    chosen = []
    for row in targets:
        k = key(row)
        if k in known or row['audio_end_s'] - row['audio_start_s'] != 10:
            continue
        chosen.append(row)
        known.add(k)
        if len(chosen) == limit:
            break
    new = []
    states = Counter()
    infer_seconds = 0.0
    start_wall = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='citywalk_dynamic_q1_', dir=ROOT) as temp:

        def prepare(n, row):
            source = sources[row['video_id']]
            before = source.stat()
            source_digest = verified_sources.source_sha(source) if verified_sources is not None else digest(source)
            if source_digest != row['source_sha256']:
                return (row, None, None, 'source_sha_mismatch')
            target = Path(temp) / (str(n) + '.mp4')
            start = row['audio_start_s']
            command = [str(base.FFMPEG), '-nostdin', '-hide_banner', '-loglevel', 'error', '-ss', str(start), '-threads', '2', '-i', str(source), '-t', '10.0', '-an', '-vf', 'fps=5,scale=960:-2', '-c:v', 'libx264', '-threads', '2', '-crf', '23', '-y', str(target)]
            try:
                r = subprocess.run(command, capture_output=True, timeout=24, creationflags=subprocess.CREATE_NO_WINDOW)
            except subprocess.TimeoutExpired:
                return (row, None, None, 'clip_timeout')
            after = source.stat()
            if r.returncode or not target.is_file():
                return (row, None, None, 'clip_failed')
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                return (row, None, None, 'source_changed')
            cap = cv2.VideoCapture(str(target))
            fps = cap.get(cv2.CAP_PROP_FPS)
            images = []
            try:
                while len(images) <= 50:
                    (ok, image) = cap.read()
                    if not ok:
                        break
                    images.append(image)
            finally:
                cap.release()
            if len(images) != 50 or abs(fps - 5) > 0.01 or any((image.shape[1] != 960 for image in images)):
                return (row, None, None, 'clip_frame_contract')
            return (row, images, digest(target), None)

        def prepared():
            if prepare_workers == 1:
                for (n, row) in enumerate(chosen):
                    yield prepare(n, row)
                return
            work = iter(enumerate(chosen))
            with ThreadPoolExecutor(max_workers=prepare_workers) as pool:
                pending = deque((pool.submit(prepare, *item) for item in islice(work, prepare_workers)))
                while pending:
                    result = pending.popleft().result()
                    following = next(work, None)
                    if following is not None:
                        pending.append(pool.submit(prepare, *following))
                    yield result
        for (row, images, clip_sha, failure) in prepared():
            if failure is not None:
                states[failure] += 1
                continue
            start = row['audio_start_s']
            counts = []
            begun = time.perf_counter()
            for offset in range(0, 50, 16):
                outputs = model.predict(images[offset:offset + 16], imgsz=640, conf=0.25, classes=list(CLASS_IDS), device='cuda:0', half=False, verbose=False)
                assert model.predictor.device.type == 'cuda'
                for (j, item) in enumerate(outputs):
                    row_counts = {name: 0 for name in CLASS_IDS.values()}
                    for value in item.boxes.cls.cpu().numpy().astype(int):
                        row_counts[CLASS_IDS[int(value)]] += 1
                    k = offset + j
                    counts.append(dict(frame_index=k, nominal_source_time_s=start + k / 5, **row_counts))
            torch.cuda.synchronize()
            infer_seconds += time.perf_counter() - begun
            assert len(counts) == 50
            totals = [sum((x[name] for name in VEHICLES)) for x in counts]
            result = {k: row[k] for k in ('video_id', 'source_sha256', 'video_stream', 'decoded_pts', 'time_base', 'reference_JPEG_SHA256', 'audio_start_s', 'audio_end_s')}
            result.update(recipe=RECIPE, clip_sha256=clip_sha, frames=counts, mean_visible_vehicles=sum(totals) / 50, mean_absolute_vehicle_count_change=sum((abs(x - y) for (x, y) in zip(totals, totals[1:]))) / 49, visible_vehicle_frame_fraction=sum((x > 0 for x in totals)) / 50, tracking_run=False, camera_coordinates_verified=False)
            new.append(result)
            states['completed'] += 1
    if new:
        save_rows(OUTPUT, old + new)
    info = dict(UTC=datetime.now(timezone.utc).isoformat(), stage='bounded_complete', recipe=RECIPE, weights_sha256=WEIGHT_SHA, target_clips=len(chosen), new_clips=len(new), total_clips=len(old) + len(new), new_frame_rows=sum((len(x['frames']) for x in new)), states=dict(states), wall_s=round(time.perf_counter() - start_wall, 3), inference_s=round(infer_seconds, 3), peak_cuda_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2 ** 20, 2), device=torch.cuda.get_device_name(0), tracking_run=False, external_media_calls=0)
    save_json(STATUS, info)
    print(json.dumps(info))
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.limit <= 32:
        parser.error('--limit must be in 1..32')
    lock = ROOT / 'citywalk_dynamic_clip.lock'
    with lock.open('x', encoding='utf8') as f:
        f.write(str(os.getpid()))
    try:
        run(args.limit)
    finally:
        lock.unlink()
