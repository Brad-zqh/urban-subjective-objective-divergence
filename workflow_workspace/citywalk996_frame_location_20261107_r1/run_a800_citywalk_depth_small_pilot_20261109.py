"""Test the original metric depth model on cached JPEGs using shape-bucketed CUDA batches."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
import time
from zipfile import ZipFile

def compose(transforms):

    def apply(value):
        for transform in transforms:
            value = transform(value)
        return value
    return apply

def depth_model(code):
    name = 'depth_anything_v2.dpt'
    spec = importlib.util.find_spec(name)
    module = importlib.util.module_from_spec(spec)
    with ZipFile(code) as bundle:
        source = bundle.read('depth_anything_v2/dpt.py').decode('utf8')
    dependency = 'from torchvision.transforms import Compose'
    assert source.count(dependency) == 1
    module.Compose = compose
    sys.modules[name] = module
    exec(compile(source.replace(dependency, ''), spec.origin, 'exec'), module.__dict__)
    return module.DepthAnythingV2

def run(job):
    manifest = json.loads((job / 'manifest.json').read_bytes())
    os.environ.update(CUDA_CACHE_PATH=str(job / 'tmp'), OMP_NUM_THREADS='1')
    sys.path.insert(0, manifest['depth_code'])
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize
    capability = (12, 0) if manifest.get('execution') == 'local_5070ti' else (8, 0)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == capability
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = depth_model(manifest['depth_code'])(encoder='vits', features=64, out_channels=[48, 96, 192, 384], max_depth=80)
    model.load_state_dict(torch.load(manifest['depth_weights'], map_location='cpu', weights_only=True))
    model = model.to('cuda').eval()
    transform = compose([Resize(width=518, height=518, resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14, resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC), NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), PrepareForNet()])
    root = Path(manifest['data_root']).resolve()

    def prepare(row):
        path = (root / row['relative']).resolve()
        path.relative_to(root)
        data = path.read_bytes()
        assert len(data) == row['bytes'] and sha256(data).hexdigest() == row['reference_JPEG_SHA256']
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        tensor = torch.from_numpy(transform({'image': rgb})['image'])
        return (row, tensor, image.shape[:2])

    def summarize(depth):
        valid = depth[np.isfinite(depth) & (depth > 0)]
        assert valid.size and valid.max() <= 80.001
        return [*np.quantile(valid, [0.1, 0.5, 0.9]).tolist(), float(np.mean(valid <= 10)), float(valid.size / depth.size), int(valid.size), int(depth.size)]

    def infer(rows, batch):
        buckets = defaultdict(list)
        ready = []
        result = []
        with ThreadPoolExecutor(max_workers=manifest['prefetch']) as pool:
            for (row, tensor, size) in pool.map(prepare, rows):
                buckets[tuple(tensor.shape)].append((row, tensor, size))
        for group in buckets.values():
            ready.extend((group[i:i + batch] for i in range(0, len(group), batch)))
        begin = time.perf_counter()
        with torch.inference_mode():
            for group in ready:
                values = model(torch.stack([item[1] for item in group]).to('cuda'))
                for (i, (row, _, size)) in enumerate(group):
                    depth = F.interpolate(values[i:i + 1, None], size, mode='bilinear', align_corners=True)[0, 0].cpu().numpy()
                    result.append((row, summarize(depth)))
        return (result, time.perf_counter() - begin)
    refs = [r for r in manifest['rows'] if 'expected' in r]
    targets = [r for r in manifest['rows'] if 'expected' not in r]
    assert len(refs) == 16 and 0 < len(targets) <= 24576
    (qa, _) = infer(refs, 8)
    checked = []
    for (row, values) in qa:
        errors = [abs(x - y) for (x, y) in zip(values[:5], row['expected'], strict=True)]
        limits = [max(0.25, 0.01 * x) for x in row['expected'][:3]] + [0.01, 0.01]
        checked.append(all((error <= limit for (error, limit) in zip(errors, limits, strict=True))))
    if not all(checked):
        publish(job / 'result.json', dict(stage='depth_replay_blocked', passed=sum(checked), target=len(refs)))
        return 2
    begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    fields = ('video_id', 'source_sha256', 'video_stream', 'decoded_pts', 'time_base', 'reference_JPEG_SHA256')
    output = job / 'features.jsonl'
    stop = Event()
    samples = []

    def sample():
        while not stop.is_set():
            p = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw', '--format=csv,noheader,nounits'], text=True, capture_output=True, timeout=5)
            if p.returncode == 0:
                samples.append(tuple((float(x) for x in p.stdout.split(','))))
            stop.wait(0.5)
    watcher = Thread(target=sample, daemon=True)
    watcher.start()
    written = 0
    inference_s = 0.0
    try:
        with output.open('x', encoding='utf8') as stream:
            for start in range(0, len(targets), 256):
                (outputs, timing) = infer(targets[start:start + 256], 8)
                inference_s += timing
                for (row, vals) in outputs:
                    stream.write(json.dumps({**{k: row[k] for k in fields}, 'depth_p10_m': vals[0], 'depth_median_m': vals[1], 'depth_p90_m': vals[2], 'depth_le_10m_fraction': vals[3], 'depth_valid_fraction': vals[4], 'n_depth_valid': vals[5], 'n_pixels': vals[6]}) + '\n')
                stream.flush()
                written += len(outputs)
                publish(job / 'progress.json', dict(accepted=written, target=len(targets)))
    finally:
        stop.set()
        watcher.join(timeout=6)
    elapsed = time.perf_counter() - begin
    publish(job / 'result.json', dict(stage='depth_pilot_complete', passed=len(refs), target=len(targets), frames=written, batch=8, wall_s=round(elapsed, 3), inference_s=round(inference_s, 3), frames_s=round(written / elapsed, 3), peak_cuda_MiB=round(torch.cuda.max_memory_allocated() / 2 ** 20, 2), gpu_mean=round(sum((x[0] for x in samples)) / len(samples), 2) if samples else None, gpu_peak=max((x[0] for x in samples), default=None), memory_used_MiB_peak=max((x[1] for x in samples), default=None), power_W_min=min((x[2] for x in samples), default=None), power_W_max=max((x[2] for x in samples), default=None), output_sha256=sha256(output.read_bytes()).hexdigest()))
    return 0

def publish(path, data):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(data) + '\n', encoding='utf8')
    pending.replace(path)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    job = parser.parse_args().job
    try:
        raise SystemExit(run(job))
    except Exception as exc:
        import traceback
        last = traceback.extract_tb(exc.__traceback__)[-1]
        publish(job / 'result.json', dict(stage='depth_worker_failed', error=type(exc).__name__, where=f'{Path(last.filename).name}:{last.lineno}'))
        raise
