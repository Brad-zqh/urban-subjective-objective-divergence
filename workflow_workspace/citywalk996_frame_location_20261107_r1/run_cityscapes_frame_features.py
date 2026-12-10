"""Bounded, resumable CUDA Cityscapes feature extraction from the live frame ledger."""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import argparse
import ctypes
import hashlib
import io
import json
import math
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import psutil
from PIL import Image, ImageOps
ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT.parent / 'valence_trial_20261018_r1'
PIXELS = ROOT / 'frames_local_only'
DATABASE = ROOT / 'CITYSCAPES_FEATURES_LOCAL_ONLY.sqlite'
STATUS = ROOT / 'CITYSCAPES_FEATURE_STATUS_NO_PRIVATE_DATA.json'
LOCK = ROOT / 'cityscapes_feature.lock'
CLASSES = ('sky', 'vegetation', 'building', 'road', 'sidewalk')
GIB = 2 ** 30
TEST_BATCHES = (1, 4, 8)
TOLERANCE = 0.0001
Frame = tuple[str, int, int, str, str, str]

def publish(data: dict) -> None:
    """Replace the public progress snapshot atomically."""
    temporary = STATUS.with_suffix('.partial')
    data = {'UTC': datetime.now(timezone.utc).isoformat(), **data}
    temporary.write_text(json.dumps(data, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(STATUS)

def images_for(rows: list[Frame]) -> list[Image.Image]:
    """Validate stored JPEG identity before RGB conversion."""
    images = []
    for (_, _, _, _, raw_path, sha) in rows:
        path = Path(raw_path).resolve()
        if not path.is_relative_to(PIXELS.resolve()):
            raise ValueError('frame_outside_project_root')
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != sha:
            raise ValueError('frame_SHA256_mismatch')
        with Image.open(io.BytesIO(payload)) as image:
            images.append(ImageOps.exif_transpose(image).convert('RGB'))
    return images

def commit_headroom() -> int:
    """Return remaining Windows commit capacity, distinct from physical RAM."""

    class PerformanceInformation(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), *((name, ctypes.c_size_t) for name in ('commit_total', 'commit_limit', 'commit_peak', 'physical_total', 'physical_available', 'system_cache', 'kernel_total', 'kernel_paged', 'kernel_nonpaged', 'page_size')), *((name, ctypes.c_ulong) for name in ('handle_count', 'process_count', 'thread_count'))]
    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
        raise OSError('windows_commit_probe_failed')
    return (info.commit_limit - info.commit_total) * info.page_size

def verify_model() -> tuple[Path, str]:
    """Check pinned weights and input processor files against their receipt."""
    receipt = json.loads((MODEL_ROOT / 'segmentation_model.json').read_text(encoding='utf-8'))
    model_path = MODEL_ROOT / 'models' / 'segmentation'
    for (name, expected) in receipt['files'].items():
        data = (model_path / name).read_bytes()
        if len(data) != expected['bytes'] or hashlib.sha256(data).hexdigest() != expected['sha256']:
            raise ValueError('pinned_asset_mismatch')
    recipe = receipt['id'] + '@' + receipt['revision'] + ':fp32_original_pixel_shares_v1'
    return (model_path, recipe)

def run(limit: int, batch_one: bool) -> None:
    """Compare batch sizes on fixed images, then process a bounded resume slice."""
    startup_headroom = commit_headroom()
    if startup_headroom < 5 * GIB:
        publish({'stage': 'resource_gate', 'reason': 'windows_commit_headroom_at_start', 'commit_free_gib': startup_headroom / GIB, 'new_features': 0})
        return
    import numpy as np
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 4 * GIB or not torch.cuda.is_available():
        raise RuntimeError('local_RAM_or_CUDA_gate')
    if torch.cuda.mem_get_info()[0] < 7 * GIB:
        raise RuntimeError('local_free_VRAM_gate')
    (model_path, recipe) = verify_model()
    started = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
    model = SegformerForSemanticSegmentation.from_pretrained(model_path, local_files_only=True, trust_remote_code=False, dtype=torch.float32).eval().to('cuda')
    ids = {label: int(key) for (key, label) in model.config.id2label.items()}
    classes = [ids[label] for label in CLASSES]
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started

    def infer(rows: list[Frame]) -> list[list[float]]:
        """Measure the five shares at each decoded frame's original JPEG dimensions."""
        images = images_for(rows)
        try:
            inputs = processor(images=images, return_tensors='pt').to('cuda')
            sizes = [(image.height, image.width) for image in images]
            with torch.inference_mode():
                output = model(**inputs)
                masks = processor.post_process_semantic_segmentation(output, target_sizes=sizes)
                counts = [np.bincount(mask.cpu().numpy().reshape(-1), minlength=model.config.num_labels)[classes].tolist() for mask in masks]
            return [[count / (height * width) for count in row] for (row, (height, width)) in zip(counts, sizes, strict=True)]
        finally:
            for image in images:
                image.close()
    frame_uri = (ROOT / 'frames_local_only.sqlite').as_uri() + '?mode=ro'
    with closing(sqlite3.connect(frame_uri, uri=True)) as source:
        source.execute('PRAGMA query_only = ON')
        candidates = source.execute("\n            SELECT video_id, video_stream, decoded_pts, time_base, frame_path, jpeg_sha256\n            FROM samples WHERE sample_state = 'extracted'\n            ORDER BY slot, video_id\n        ").fetchall()
    with closing(sqlite3.connect(DATABASE)) as features:
        features.execute('CREATE TABLE IF NOT EXISTS frame_shares (\n            video_id TEXT NOT NULL, stream INTEGER NOT NULL, pts INTEGER NOT NULL,\n            time_base TEXT NOT NULL, jpeg_sha256 TEXT NOT NULL, recipe TEXT NOT NULL,\n            shares_json TEXT NOT NULL,\n            PRIMARY KEY (video_id, stream, pts, time_base, jpeg_sha256, recipe))')
        existing = set(features.execute('SELECT video_id, stream, pts, time_base, jpeg_sha256 FROM frame_shares WHERE recipe = ?', (recipe,)))
        todo = [row for row in candidates if (*row[:4], row[5]) not in existing][:limit]
        if len(todo) < 16:
            raise RuntimeError('not_enough_new_native_frames_for_batch_comparison')
        sample = todo[:24]
        metrics = []
        reference = []
        for batch in (1,) if batch_one else TEST_BATCHES:
            if torch.cuda.mem_get_info()[0] < 6 * GIB:
                break
            infer(sample[:batch])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            results = []
            for offset in range(0, len(sample), batch):
                results.extend(infer(sample[offset:offset + batch]))
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            if batch == 1:
                reference = results
            error = max((abs(a - b) for (left, right) in zip(reference, results, strict=True) for (a, b) in zip(left, right, strict=True)))
            metrics.append({'batch': batch, 'frames_per_s': len(sample) / seconds, 'peak_cuda_allocated_gib': torch.cuda.max_memory_allocated() / GIB, 'max_absolute_share_delta': error})
        passed = [row for row in metrics if row['max_absolute_share_delta'] <= TOLERANCE]
        if not passed:
            raise RuntimeError('batch_equivalence_gate')
        selected = max(passed, key=lambda row: row['frames_per_s'])['batch']
        metadata = {'model_recipe': recipe, 'device': torch.cuda.get_device_name(), 'load_s': load_seconds, 'comparison_frames': len(sample), 'test': metrics, 'selected_batch': selected, 'shares': CLASSES, 'latitude_required': False}
        metadata.update({'pid': os.getpid(), 'snapshot_pending': len(todo)})
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        count = 0
        pending = []
        pause_reason = None
        publish({**metadata, 'stage': 'running', 'new_features': 0, 'total_features': len(existing)})
        for offset in range(0, len(todo), selected):
            if psutil.virtual_memory().available < 3 * GIB or (offset % 16 == 0 and commit_headroom() < 1.5 * GIB) or torch.cuda.mem_get_info()[0] < 4 * GIB:
                pause_reason = 'RAM_commit_or_VRAM_headroom'
                break
            rows = todo[offset:offset + selected]
            try:
                values = infer(rows)
            except (MemoryError, torch.OutOfMemoryError, torch.AcceleratorError):
                pause_reason = 'transient_CPU_or_GPU_allocation_failure'
                break
            if not all((math.isfinite(v) and 0 <= v <= 1 for shares in values for v in shares)):
                raise ValueError('invalid_pixel_share')
            pending.extend(((*row[:4], row[5], recipe, json.dumps(dict(zip(CLASSES, shares)), allow_nan=False)) for (row, shares) in zip(rows, values, strict=True)))
            if len(pending) >= 32:
                features.executemany('INSERT INTO frame_shares VALUES (?,?,?,?,?,?,?)', pending)
                features.commit()
                count += len(pending)
                pending.clear()
                if count % 128 == 0:
                    publish({**metadata, 'stage': 'running', 'new_features': count, 'total_features': len(existing) + count, 'production_frames_per_s': count / (time.perf_counter() - start)})
        if pending:
            features.executemany('INSERT INTO frame_shares VALUES (?,?,?,?,?,?,?)', pending)
            features.commit()
            count += len(pending)
        elapsed = time.perf_counter() - start
        publish({**metadata, 'stage': 'bounded_complete' if count == len(todo) else 'resource_gate', 'new_features': count, 'total_features': len(existing) + count, 'pause_reason': pause_reason, 'commit_free_gib': commit_headroom() / GIB, 'production_s': elapsed, 'production_frames_per_s': count / elapsed, 'peak_cuda_allocated_gib': torch.cuda.max_memory_allocated() / GIB})
        print(STATUS.read_text(encoding='utf-8'), flush=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=256)
    parser.add_argument('--batch-one', action='store_true', help='Use the already validated FP32 batch of one.')
    args = parser.parse_args()
    if not 24 <= args.limit <= 30000:
        parser.error('--limit must be between 24 and 30000')
    with LOCK.open('x', encoding='utf-8') as lock:
        lock.write(str(os.getpid()))
    try:
        run(args.limit, args.batch_one)
    finally:
        LOCK.unlink()
if __name__ == '__main__':
    main()
