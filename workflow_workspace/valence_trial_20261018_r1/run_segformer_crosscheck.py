"""Independent street-scene segmentation check; disagreement is not accuracy."""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import hashlib
import json
import os
from pathlib import Path
import time
from run_trial_models import ROOT, guard, save_json
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

def main() -> None:
    """Run the same nine GSV images through a second frozen segmenter."""
    lock = ROOT / 'inference.lock.json'
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'stage': 'segformer_crosscheck'}, stream)
    started = time.perf_counter()
    try:
        guard(3)
        torch.set_num_threads(2)
        torch.manual_seed(20261018)
        torch.cuda.reset_peak_memory_stats()
        model_path = ROOT / 'models/segmentation'
        processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
        model = SegformerForSemanticSegmentation.from_pretrained(model_path, local_files_only=True, trust_remote_code=False, dtype=torch.float32).eval().to('cuda')
        labels_by_name = {v: int(k) for (k, v) in model.config.id2label.items()}
        assert all((name in labels_by_name for name in ['sky', 'vegetation', 'building', 'road', 'sidewalk']))
        images = pd.read_parquet(ROOT / 'restricted/gsv_objective_inputs.parquet')
        rows = []
        folder = ROOT / 'restricted/cityscapes_masks'
        folder.mkdir(exist_ok=True)
        for row in images.itertuples():
            with Image.open(row.local_image_path) as opened:
                image = ImageOps.exif_transpose(opened).convert('RGB')
            inputs = processor(images=image, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                output = model(**inputs)
                labels = processor.post_process_semantic_segmentation(output, target_sizes=[(image.height, image.width)])[0].cpu().numpy()
            record = {'pilot_item_id': row.pilot_item_id, 'source_year': int(row.source_year), 'image_sha256': row.image_sha256}
            for name in ['sky', 'vegetation', 'building', 'road', 'sidewalk']:
                record[name + '_share'] = float((labels == labels_by_name[name]).mean())
            np.save(folder / (row.pilot_item_id + '.npy'), labels.astype(np.uint8), allow_pickle=False)
            rows.append(record)
            image.close()
        pd.DataFrame(rows).to_csv(ROOT / 'gsv_segformer_crosscheck.csv', index=False, encoding='utf-8')
        save_json(ROOT / 'segformer_execution.json', {'model': json.loads((ROOT / 'segmentation_model.json').read_text(encoding='utf-8')), 'device': 'cuda', 'gpu': torch.cuda.get_device_name(), 'dtype': 'float32', 'images': len(rows), 'peak_torch_allocated_gib': torch.cuda.max_memory_allocated() / 1024 ** 3, 'seconds_total': time.perf_counter() - started, 'human_pixel_labels': 0, 'health_outcome_read': False, 'same_sky_class_comparable': True, 'vegetation_taxonomies_not_identical': True, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'proxy_analysis': True, 'formal': False})
        print(json.dumps({'segformer_images': len(rows), 'device': 'cuda'}), flush=True)
    finally:
        lock.unlink()
if __name__ == '__main__':
    main()
