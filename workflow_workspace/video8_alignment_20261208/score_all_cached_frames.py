"""Eight-domain visual appraisal from the complete fixed cached video bank.
No new media retrieval, no model fitting, no change to experiment admission.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import os, time, json, hashlib, importlib.util
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np, pandas as pd, torch
R = Path(__file__).resolve().parent
G = R.parent
Q = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model'))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.05)
    spec = importlib.util.spec_from_file_location('fixed', Q / 'engineering_v210/build_unified_text_semantic_scores_v1.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    dims = ['D1', 'D2', 'D3', 'D4', 'D6', 'D7', 'D8', 'D10']
    names = ['natural_space', 'urban_form', 'walkability', 'safety', 'vitality', 'heat', 'air_quality', 'traffic']
    prompts = np.load(Q / 'tmp/v210_unified_text_semantic_proxy_r1/prompt_embeddings.npy', allow_pickle=False)
    slots = [list(m.PROMPTS).index(d) for d in dims]
    pairs = torch.tensor(np.stack([prompts[2 * j] - prompts[2 * j + 1] for j in slots]), device='cuda')
    manifest = json.loads((G / 'focused_experiments_20261122/frame_inputs/strict282/MANIFEST.json').read_bytes())
    files = manifest['source_files']
    assert len(files) == 27 and all((r['model_provenance']['revision'] == m.MODEL_REVISION for r in files if r['model_provenance']))
    start = time.perf_counter()
    seen = {}
    output = []
    buffer = []
    proof = []
    dupes = 0
    peak = 0
    duplicate_cosine_min = 1.0
    duplicate_score_error_max = 0.0

    def flush():
        nonlocal peak
        if not buffer:
            return
        matrix = np.asarray([r[1] for r in buffer], dtype=np.float32)
        norm = np.linalg.norm(matrix, axis=1)
        assert np.isfinite(matrix).all() and (norm > 0).all()
        with torch.inference_mode():
            scores = (torch.tensor(matrix / norm[:, None], device='cuda') @ pairs.T).cpu().numpy()
        for ((meta, _), score) in zip(buffer, scores):
            output.append(dict(meta, **dict(zip(names, map(float, score)))))
        peak = max(peak, torch.cuda.max_memory_allocated())
        buffer.clear()
    for file in files:
        p = Path(file['path'])
        assert sha(p) == file['sha256']
        count = 0
        for line in p.open(encoding='utf8'):
            r = json.loads(line)
            v = np.asarray(r['vector'], dtype=np.float32)
            assert v.shape == (768,)
            if not file['model_provenance']:
                assert r['revision'] == m.MODEL_REVISION and r['checkpoint_sha256'] == '612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b'
            key = (r['source_sha256'], r['video_stream'], r['decoded_pts'], r['time_base'])
            image = r['reference_JPEG_SHA256']
            if key in seen:
                (old_image, old_v) = seen[key]
                assert old_image == image
                vn = v / np.linalg.norm(v)
                oldn = old_v / np.linalg.norm(old_v)
                cos = float(vn @ oldn)
                error = float(np.abs((vn - oldn) @ pairs.cpu().numpy().T).max())
                assert cos >= 0.999 and error <= 0.002, (cos, error)
                duplicate_cosine_min = min(duplicate_cosine_min, cos)
                duplicate_score_error_max = max(duplicate_score_error_max, error)
                dupes += 1
                continue
            seen[key] = (image, v)
            buffer.append((dict(video_id=r['video_id'], source_sha256=key[0], video_stream=key[1], decoded_pts=key[2], time_base=key[3], reference_JPEG_SHA256=image, source_qa=bool(r.get('qa', False))), v))
            count += 1
            if len(buffer) >= 2048:
                flush()
        flush()
        proof.append(dict(path=str(p), sha256=file['sha256'], new_keys=count))
        print(json.dumps(dict(files=len(proof), frames=len(output))), flush=True)
    dest = R / 'all_cached_frames'
    dest.mkdir(exist_ok=True)
    df = pd.DataFrame(output)
    assert len(df) == 92850
    df.to_parquet(dest / 'Eight_Domain_Video_Frame_Appraisals.parquet', index=False)
    report = dict(status='COMPLETE_CUDA_eight_domain_projection', feature_keys=len(df), unique_JPEGs=int(df.reference_JPEG_SHA256.nunique()), videos=int(df.video_id.nunique()), duplicates=dupes, duplicate_policy='First archived same-model vector retained; identical JPEG required; duplicate vector cosine>=.999 and eight-score difference<=.002 checked.', duplicate_cosine_min=duplicate_cosine_min, duplicate_score_error_max=duplicate_score_error_max, dimensions=dict(zip(dims, names)), seconds=time.perf_counter() - start, peak_allocated_bytes=peak, device=torch.cuda.get_device_name(), model_revision=m.MODEL_REVISION, prompt_sha256=sha(Q / 'tmp/v210_unified_text_semantic_proxy_r1/prompt_embeddings.npy'), output_sha256=sha(dest / 'Eight_Domain_Video_Frame_Appraisals.parquet'), sources=proof, meaning='Model-inferred visual appraisal; adverse-minus-favourable cosine contrasts. Heat and air quality are visual comfort/cue appraisals, not measured temperature or pollutant exposure.', experimental_admission_changed=False, health_Y_read=False, new_media_encoding=False, new_training=False)
    (dest / 'COMPLETE.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({k: v for (k, v) in report.items() if k not in ['sources']}), flush=True)
if __name__ == '__main__':
    main()
