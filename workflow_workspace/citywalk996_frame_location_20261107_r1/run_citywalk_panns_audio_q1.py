"""Bounded offline Cnn14 inference for exact-key Citywalk windows."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from threading import Lock
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import types
ROOT = Path(__file__).resolve().parent
HISTORY = Path(_release_path('PUBLIC_ASSET_ROOT', '.'))
WEIGHT = HISTORY / 'data/cache/models/panns_Cnn14_mAP_0.431.pth'
PACKAGE = HISTORY / '.venv-mm/Lib/site-packages/panns_inference'
LABELS = HISTORY / 'data/cache/models/audioset_class_labels_indices.csv'
WEIGHT_SHA = '0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31'
MODEL_SHA = '91f99e879bd42d93850f819914086dd1167f1067f26550a0561f25c4eefa157f'
RECIPE = 'citywalk-panns-cnn14-10s-mono16k-poly2-fp32-b1-v1'
STATUS = ROOT / 'CITYWALK_PANNS_AUDIO_STATUS_NO_PRIVATE_DATA.json'
OUTPUT = ROOT / 'CITYWALK_PANNS_AUDIO_FEATURES_LOCAL_ONLY.jsonl'
LOCK = ROOT / 'citywalk_panns_audio.lock'
BOUNDARIES = ROOT / 'CITYWALK_PANNS_PCM_BOUNDARIES_LOCAL_ONLY.jsonl'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda : f.read(2 ** 20), b''):
            h.update(chunk)
    return h.hexdigest()

def pcm(ffmpeg, path, start):
    command = [str(ffmpeg), '-nostdin', '-hide_banner', '-loglevel', 'error', '-threads', '1', '-ss', f'{start:.6f}', '-i', str(path), '-t', '10.000000', '-map', '0:a:0', '-vn', '-sn', '-dn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', '-threads', '1', '-f', 's16le', 'pipe:1']
    result = subprocess.run(command, capture_output=True, timeout=18, creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, 'ffmpeg')
    if len(result.stdout) != 320000:
        raise ValueError('pcm_boundary')
    return result.stdout

def open_read_locked(path):
    """Open the Windows source for reading while denying write and delete sharing."""
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    handle = create(str(path), 2147483648, 1, None, 3, 134217728, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        close = kernel.CloseHandle
        close.argtypes = (wintypes.HANDLE,)
        close.restype = wintypes.BOOL
        close(handle)
        raise
    return os.fdopen(fd, 'rb')

class VerifiedSourceReads:
    """Keep each verified source read-locked until all of this batch's decodes finish."""

    def __init__(self):
        self.entries = {}
        self.lock = Lock()

    def source_sha(self, path):
        with self.lock:
            if path not in self.entries:
                self.entries[path] = [open_read_locked(path), Lock(), None]
            entry = self.entries[path]
        with entry[1]:
            if entry[2] is None:
                h = hashlib.sha256()
                for chunk in iter(lambda : entry[0].read(2 ** 20), b''):
                    h.update(chunk)
                entry[2] = h.hexdigest()
            return entry[2]

    def close(self):
        for (stream, _, _) in self.entries.values():
            stream.close()

def prepare_pcm(ffmpeg, path, start, expected_source_sha, sources=None):
    before = path.stat()
    source_sha = sources.source_sha(path) if sources is not None else digest(path)
    if expected_source_sha is not None and source_sha != expected_source_sha:
        raise RuntimeError('source_changed_since_first_window')
    try:
        payload = pcm(ffmpeg, path, start)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError):
        return (source_sha, None, True)
    except ValueError:
        payload = None
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError('source_changed')
    return (source_sha, payload, False)

def ordered_prepare(entries, ffmpeg, workers, sources=None):
    if workers == 1:
        for (row, path, start, expected) in entries:
            yield (row, prepare_pcm(ffmpeg, path, start, expected, sources))
        return
    queue = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (row, path, start, expected) in entries:
            queue.append((row, pool.submit(prepare_pcm, ffmpeg, path, start, expected, sources)))
            if len(queue) == workers:
                (first, future) = queue.popleft()
                yield (first, future.result())
        while queue:
            (first, future) = queue.popleft()
            yield (first, future.result())

def expansion_items(db, source_paths, old, blocked_keys, key):
    """Pick a distinct 30-second midpoint window near each successful source's center."""
    representatives = {}
    for row in old:
        representatives.setdefault(row['source_sha256'], row['video_id'])
    known = {key(row) for row in old} | blocked_keys
    for (source_sha, video_id) in sorted(representatives.items(), key=lambda item: item[1]):
        (_, duration) = source_paths[video_id]
        rows = db.execute("SELECT slot,target_seconds,video_stream,decoded_pts,time_base,jpeg_sha256 FROM samples WHERE video_id=? AND sample_state='extracted' AND video_stream IS NOT NULL AND jpeg_sha256 IS NOT NULL AND abs(target_seconds-15-30*slot)<1e-6 AND target_seconds>5 AND target_seconds+5<? ORDER BY abs(target_seconds-?),slot", (video_id, duration, duration / 2))
        for (slot, target, stream, pts, time_base, jpeg) in rows:
            item = dict(video_id=video_id, slot=slot, video_stream=stream, decoded_pts=pts, time_base=time_base, reference_JPEG_SHA256=jpeg, audio_start_s=target - 5, audio_end_s=target + 5, audio_state='ready', expected_source_sha256=source_sha)
            if key(item) not in known:
                yield item
                break

def run(limit, expand_30s=False, prepare_workers=1):
    from run_cityscapes_frame_features import commit_headroom
    from run_citywalk_local_modalities import AUDIO_ROWS, base, save_json, save_rows
    if commit_headroom() < 5 * 2 ** 30:
        save_json(STATUS, {'stage': 'resource_gate', 'new_windows': 0})
        return
    assert digest(WEIGHT) == WEIGHT_SHA and digest(PACKAGE / 'models.py') == MODEL_SHA
    with LABELS.open(encoding='utf-8-sig') as file:
        labels = [row['display_name'] for row in csv.DictReader(file)]
    assert len(labels) == len(set(labels)) == 527
    speech = labels.index('Speech')
    music = labels.index('Music')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import numpy as np
    from scipy.signal import resample_poly
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError('cuda_unavailable')
    cap = 2500 * 2 ** 20
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    namespace = types.ModuleType('citywalk_panns_local')
    namespace.__path__ = [str(PACKAGE)]
    sys.modules[namespace.__name__] = namespace
    model_class = importlib.import_module('citywalk_panns_local.models').Cnn14
    start_model = time.perf_counter()
    model = model_class(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    weights = torch.load(WEIGHT, map_location='cpu', weights_only=True)
    model.load_state_dict(weights['model'], strict=True)
    del weights
    model.to('cuda', dtype=torch.float32).eval()
    torch.cuda.synchronize()
    model_seconds = time.perf_counter() - start_model
    key_fields = ('video_id', 'video_stream', 'decoded_pts', 'time_base', 'reference_JPEG_SHA256', 'audio_start_s', 'audio_end_s')

    def key(row):
        return tuple((row[field] for field in key_fields))
    old = []
    if OUTPUT.exists():
        index_fields = (*key_fields, 'source_sha256')
        with OUTPUT.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                assert row['recipe'] == RECIPE
                old.append({field: row[field] for field in index_fields})
    old_keys = {key(row) for row in old}
    boundaries = [json.loads(line) for line in BOUNDARIES.read_text(encoding='utf8').splitlines()] if BOUNDARIES.exists() else []
    assert all((row['recipe'] == RECIPE for row in boundaries))
    blocked_keys = {key(row) for row in boundaries}
    assert not old_keys.intersection(blocked_keys)
    new_boundaries = []
    source_paths = {vid: (path, length) for (vid, path, length) in base.load_sources()}
    items = [json.loads(line) for line in AUDIO_ROWS.read_text(encoding='utf8').splitlines()]
    uri = (ROOT / 'frames_local_only.sqlite').as_uri() + '?mode=ro'
    samples = []
    skips = 0
    inference_seconds = 0.0
    selection_rounds = 0
    begun = time.perf_counter()
    with closing(VerifiedSourceReads()) as verified_sources, closing(sqlite3.connect(uri, uri=True)) as db:

        def eligible(queue):
            for row in queue:
                if row['audio_state'] != 'ready' or key(row) in old_keys or key(row) in blocked_keys:
                    continue
                (vid, stream, pts, tb, jpeg, start, end) = key(row)
                if end - start != 10 or start <= 0 or end >= source_paths[vid][1]:
                    continue
                records = db.execute("SELECT target_seconds FROM samples WHERE video_id=? AND slot=? AND sample_state='extracted' AND video_stream=? AND decoded_pts=? AND time_base=? AND jpeg_sha256=?", (vid, row['slot'], stream, pts, tb, jpeg)).fetchall()
                if len(records) != 1 or abs(records[0][0] - 5 - start) > 1e-06:
                    raise RuntimeError('native_window_binding')
                path = Path(source_paths[vid][0])
                yield (row, path, start, row.get('expected_source_sha256') if expand_30s else None)
        for _ in range(16 if expand_30s else 1):
            selection_rounds += 1
            queue = expansion_items(db, source_paths, old + samples, blocked_keys, key) if expand_30s else items
            previous_progress = len(samples) + len(new_boundaries)
            previous_skips = skips
            with closing(ordered_prepare(eligible(queue), base.FFMPEG, prepare_workers, verified_sources if expand_30s and os.name == 'nt' else None)) as decoded:
                for (row, (source_hash, payload, decode_failed)) in decoded:
                    if decode_failed:
                        skips += 1
                        continue
                    if payload is None:
                        missing = {k: row[k] for k in ('video_id', 'video_stream', 'decoded_pts', 'time_base', 'reference_JPEG_SHA256', 'audio_start_s', 'audio_end_s')}
                        missing.update(recipe=RECIPE, source_sha256=source_hash, state='incomplete_exact_10s_pcm16')
                        new_boundaries.append(missing)
                        blocked_keys.add(key(row))
                        continue
                    waveform = np.frombuffer(payload, dtype='<i2').astype(np.float32) / 32768.0
                    converted = resample_poly(waveform, 2, 1).astype(np.float32)
                    assert converted.shape == (320000,)
                    started = time.perf_counter()
                    with torch.inference_mode():
                        scores = model(torch.from_numpy(converted[None]).to('cuda'), None)['clipwise_output'][0].cpu().numpy()
                    torch.cuda.synchronize()
                    inference_seconds += time.perf_counter() - started
                    assert scores.shape == (527,) and np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()
                    result = {k: row[k] for k in ('video_id', 'video_stream', 'decoded_pts', 'time_base', 'reference_JPEG_SHA256', 'audio_start_s', 'audio_end_s')}
                    result.update(recipe=RECIPE, source_sha256=source_hash, source_pcm16_sha256=hashlib.sha256(payload).hexdigest(), scores=scores.tolist(), speech=float(scores[speech]), music=float(scores[music]))
                    samples.append(result)
                    old_keys.add(key(row))
                    if len(samples) == limit:
                        break
            if len(samples) == limit or skips != previous_skips:
                break
            if len(samples) + len(new_boundaries) == previous_progress:
                break
    assert len(old_keys) == len(old) + len(samples)
    if samples:
        save_rows(OUTPUT, samples, append_existing=True)
    if new_boundaries:
        save_rows(BOUNDARIES, boundaries + new_boundaries)
    elapsed = time.perf_counter() - begun
    status = {'UTC': datetime.now(timezone.utc).isoformat(), 'stage': 'bounded_complete', 'recipe': RECIPE, 'new_windows': len(samples), 'requested_windows': limit, 'selection': '30s_center_additional' if expand_30s else 'first_window_existing_quality_inventory', 'total_windows': len(old) + len(samples), 'retryable_decode_failures': skips, 'new_incomplete_pcm': len(new_boundaries), 'incomplete_pcm_total': len(blocked_keys), 'event_scores_per_window': 527, 'labels_sha256': digest(LABELS), 'weights_sha256': WEIGHT_SHA, 'model_source_sha256': MODEL_SHA, 'device': torch.cuda.get_device_name(0), 'model_load_s': round(model_seconds, 3), 'inference_s': round(inference_seconds, 3), 'wall_s': round(elapsed, 3), 'prepare_workers': prepare_workers, 'selection_rounds': selection_rounds, 'locked_source_sha_reads': len(verified_sources.entries), 'peak_cuda_allocated_MiB': round(torch.cuda.max_memory_allocated() / 2 ** 20, 2), 'external_calls': 0}
    save_json(STATUS, status)
    print(json.dumps(status))
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--expand-30s', action='store_true')
    parser.add_argument('--prepare-workers', type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    if not 1 <= args.limit <= 128:
        parser.error('--limit must be in 1..128')
    with LOCK.open('x', encoding='utf8') as handle:
        handle.write(str(os.getpid()))
    try:
        run(args.limit, args.expand_30s, args.prepare_workers)
    finally:
        LOCK.unlink()
