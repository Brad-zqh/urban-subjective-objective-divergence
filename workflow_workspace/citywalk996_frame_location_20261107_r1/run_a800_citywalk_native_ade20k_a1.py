"""Run a finite, versioned Citywalk batch under the AIStation task supervisor."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
RECIPE = 'ade20k-upernet-swin-base-fp32-pyav-native-rgb-bicubic960-v1'

def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda : source.read(2 ** 20), b''):
            checksum.update(block)
    return checksum.hexdigest()

def decode(media, requested):
    import av
    from PIL import Image
    frames = []
    with av.open(str(media)) as video:
        streams = {stream.index: stream for stream in video.streams.video}
        for stream in streams.values():
            stream.thread_count = 1
        for (stream_id, pts, time_base) in requested:
            stream = streams.get(stream_id)
            if stream is None:
                continue
            video.seek(pts, stream=stream, backward=True, any_frame=False)
            for frame in video.decode(stream):
                if frame.pts is None or frame.pts < pts:
                    continue
                if frame.pts == pts and str(frame.time_base) == time_base:
                    image = frame.to_image()
                    if image.width > 960:
                        height = round(image.height * 960 / image.width)
                        image = image.resize((960, height), Image.BICUBIC)
                    payload = image.tobytes()
                    row = json.dumps([stream_id, pts, time_base, image.width, image.height, len(payload)])
                    sys.stdout.buffer.write(row.encode('ascii') + b'\n' + payload)
                break

def load_source(row, manifest, timing):
    from PIL import Image
    path = (Path(manifest['data_root']) / row['relative']).resolve()
    path.relative_to(Path(manifest['data_root']).resolve())
    before = path.stat()
    if before.st_size != row['bytes']:
        return ('source_hash_mismatch', [])
    t = time.perf_counter()
    actual_hash = digest(path)
    timing['source_hash_s'] = time.perf_counter() - t
    if actual_hash != row['sha256']:
        return ('source_hash_mismatch', [])
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        return ('source_changed', [])
    t = time.perf_counter()
    child = subprocess.run([manifest['decode_python'], '-B', __file__, '--decode', str(path)], input=json.dumps(row['native']).encode('ascii'), capture_output=True, timeout=85)
    timing['decode_subprocess_s'] = time.perf_counter() - t
    if child.returncode:
        return ('source_decode_error', [])
    t = time.perf_counter()
    decoded = []
    raw = io.BytesIO(child.stdout)
    expected = set(map(tuple, row['native']))
    while True:
        header = raw.readline()
        if not header:
            break
        (stream_id, pts, time_base, width, height, size) = json.loads(header)
        native = (stream_id, pts, time_base)
        if native not in expected or size != width * height * 3 or (not 0 < size < 12000000):
            raise RuntimeError('invalid_decoder_record')
        expected.remove(native)
        payload = raw.read(size)
        if len(payload) != size:
            raise RuntimeError('truncated_decoder_record')
        decoded.append((native, Image.frombytes('RGB', (width, height), payload)))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        return ('source_changed', [])
    timing['rgb_unpack_s'] = time.perf_counter() - t
    return ('checked', decoded)

def atomic_json(path, payload):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(payload, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)

def collect_gpu(stop, samples):
    while not stop.is_set():
        try:
            q = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,utilization.decoder,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=4, check=True)
            samples.append([int(value.strip()) for value in q.stdout.strip().split(',')])
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        stop.wait(0.5)

def run(job):
    manifest = json.loads((job / 'manifest.json').read_text(encoding='utf-8'))
    manifest_sha = digest(job / 'manifest.json')
    assert manifest_sha == os.environ['CITYWALK_MANIFEST_SHA256']
    if not 1 <= manifest['batch'] <= 8:
        raise ValueError('unsupported_batch')
    n_prefetch = int(manifest['prefetch_sources'])
    if n_prefetch not in (2, 3, 6):
        raise ValueError('unsupported_prefetch_budget')
    started = time.perf_counter()
    (stop, samples) = (threading.Event(), [])
    sampler = threading.Thread(target=collect_gpu, args=(stop, samples), daemon=True)
    sampler.start()
    db = sqlite3.connect(str(job / 'features.sqlite'))
    db.executescript('\n        CREATE TABLE IF NOT EXISTS run(manifest_sha TEXT PRIMARY KEY, recipe TEXT NOT NULL);\n        CREATE TABLE IF NOT EXISTS frame_shares(\n            source_sha TEXT, stream INTEGER, pts INTEGER, time_base TEXT, counts_json TEXT NOT NULL,\n            PRIMARY KEY(source_sha,stream,pts,time_base));\n        CREATE TABLE IF NOT EXISTS sources(\n            source_sha TEXT PRIMARY KEY, state TEXT NOT NULL, requested INTEGER, written INTEGER);\n    ')
    old = db.execute('SELECT manifest_sha, recipe FROM run').fetchone()
    if old is not None and old != (manifest_sha, RECIPE):
        raise RuntimeError('manifest_changed')
    with db:
        db.execute('INSERT OR IGNORE INTO run VALUES (?,?)', (manifest_sha, RECIPE))
    try:
        import torch
        from transformers import AutoImageProcessor, UperNetForSemanticSegmentation
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 8 * 2 ** 30:
            raise RuntimeError('ade20k_cuda_headroom')
        torch.cuda.set_per_process_memory_fraction(8 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats()
        model_dir = Path(manifest['model_dir'])
        for (name, expected) in manifest['model_files'].items():
            if digest(model_dir / name) != expected:
                raise ValueError('model_asset_hash_mismatch')
        cold_started = time.perf_counter()
        processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True, use_fast=False)
        model = UperNetForSemanticSegmentation.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, dtype=torch.float32).eval().to('cuda')
        torch.cuda.synchronize()
        cold = time.perf_counter() - cold_started
        assert model.config.num_labels == 150

        def count_pixels(images):
            inputs = processor(images=images, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                logits = model(**inputs).logits
                counts = []
                for (index, image) in enumerate(images):
                    pixels = image.height * image.width
                    labels = torch.nn.functional.interpolate(logits[index:index + 1], size=(image.height, image.width), mode='bilinear', align_corners=False).argmax(dim=1)
                    by_class = torch.bincount(labels.flatten(), minlength=150).cpu().tolist()
                    if len(by_class) != 150 or sum(by_class) != pixels:
                        raise ValueError('invalid_ADE20K_pixel_counts')
                    counts.append({'pixels': pixels, 'counts': by_class})
                return counts
        completed = set((row[0] for row in db.execute('SELECT source_sha FROM sources')))
        remaining = [row for row in manifest['sources'] if row['sha256'] not in completed]
        inference = 0.0
        source_wait = 0.0
        source_timings = [{} for _ in remaining]
        with ThreadPoolExecutor(max_workers=n_prefetch) as prefetch:
            pending = {index: prefetch.submit(load_source, row, manifest, source_timings[index]) for (index, row) in enumerate(remaining[:n_prefetch])}
            for queue_position in range(len(remaining)):
                wait_started = time.perf_counter()
                index = queue_position
                if manifest['role'] == 'primary':
                    completed = wait(pending.values(), return_when=FIRST_COMPLETED).done
                    index = min((i for (i, future) in pending.items() if future in completed))
                row = remaining[index]
                try:
                    (state, images) = pending.pop(index).result()
                except (OSError, subprocess.TimeoutExpired):
                    (state, images) = ('source_read_or_decode_timeout', [])
                source_wait += time.perf_counter() - wait_started
                next_index = queue_position + n_prefetch
                if next_index < len(remaining):
                    pending[next_index] = prefetch.submit(load_source, remaining[next_index], manifest, source_timings[next_index])
                values = []
                start = time.perf_counter()
                for offset in range(0, len(images), manifest['batch']):
                    batch = images[offset:offset + manifest['batch']]
                    pixels = [image for (_, image) in batch]
                    shares = count_pixels(pixels)
                    if queue_position == 0 and offset == 0 and (count_pixels(pixels) != shares):
                        raise RuntimeError('native_ADE20K_replay_mismatch')
                    values.extend(((row['sha256'], *native, json.dumps(value, allow_nan=False)) for ((native, _), value) in zip(batch, shares)))
                inference += time.perf_counter() - start if images else 0.0
                if len(values) != len(row['native']) and state == 'checked':
                    state = 'partial_native_pts_match'
                with db:
                    db.executemany('INSERT INTO frame_shares VALUES (?,?,?,?,?)', values)
                    db.execute('INSERT INTO sources VALUES (?,?,?,?)', (row['sha256'], state, len(row['native']), len(values)))
                counts = db.execute('SELECT COUNT(*), SUM(written) FROM sources').fetchone()
                atomic_json(job / 'progress.json', {'stage': 'running', 'role': manifest['role'], 'processed_sources': counts[0], 'planned_sources': len(manifest['sources']), 'written_frames': counts[1], 'planned_frames': manifest['planned_frames'], 'recipe': RECIPE})
        stop.set()
        sampler.join(timeout=5)
        counts = dict(db.execute('SELECT state,COUNT(*) FROM sources GROUP BY state'))
        total = db.execute('SELECT COUNT(*) FROM frame_shares').fetchone()[0]
        wall = time.perf_counter() - started
        atomic_json(job / 'result.json', {'stage': 'bounded_formal_complete', 'role': manifest['role'], 'recipe': RECIPE, 'sources': counts, 'planned_sources': len(manifest['sources']), 'written_frames': total, 'planned_frames': manifest['planned_frames'], 'wall_s': round(wall, 3), 'effective_frames_per_s': round(total / wall, 3), 'torch_model_load_s': round(cold, 3), 'inference_s_current_process': round(inference, 3), 'source_ready_wait_s': round(source_wait, 3), 'summed_source_stage_s_not_wall': {name: round(sum((sample.get(name, 0.0) for sample in source_timings)), 3) for name in ('source_hash_s', 'decode_subprocess_s', 'rgb_unpack_s')}, 'timed_sources': sum((bool(sample) for sample in source_timings)), 'transport': 'rgb_bytes', 'prefetch_sources': n_prefetch, 'peak_torch_cuda_gib': round(torch.cuda.max_memory_allocated() / 2 ** 30, 3), 'GPU_samples': len(samples), 'GPU_compute_pct_avg': round(sum((s[0] for s in samples)) / len(samples), 2) if samples else None, 'GPU_compute_pct_peak': max((s[0] for s in samples), default=None), 'GPU_decoder_pct_peak': max((s[1] for s in samples), default=None), 'GPU_memory_used_MiB_peak': max((s[2] for s in samples), default=None), 'local_JPEG_equivalence_verified': False})
    finally:
        stop.set()
        db.close()
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--decode', type=Path)
    mode.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.decode:
        decode(args.decode, json.load(sys.stdin))
    else:
        try:
            run(args.job)
        except Exception as error:
            atomic_json(args.job / 'failure.json', {'stage': 'formal_worker', 'error_type': type(error).__name__})
            sys.exit(1)
