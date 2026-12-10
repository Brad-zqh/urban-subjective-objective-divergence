"""Outcome-blind eight-domain video re-expression using cached same-model vectors."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
from datetime import datetime, timezone
import os, json, hashlib, importlib.util, time
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8')
import numpy as np
import torch
R = Path(__file__).resolve().parent
G = R.parent
BASE = G / 'environment8_recovered_20261126'
FRAME = G / 'focused_experiments_20261122/frame_inputs/strict282'
RQ2 = Path(_release_path('PROJECT_ROOT', 'workstreams/RQ2_model'))
RUN = RQ2 / 'runs/video8_alignment_20261208'
DIMS = ['D1', 'D2', 'D3', 'D4', 'D6', 'D7', 'D8', 'D10']
NAMES = ['Natural space', 'Urban form', 'Walkability', 'Safety', 'Vitality', 'Heat', 'Air quality', 'Traffic']

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p, x):
    p.parent.mkdir(exist_ok=True, parents=True)
    q = p.with_suffix('.pending')
    q.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    q.replace(p)

def main():
    assert torch.cuda.is_available(), 'CUDA is required; no CPU fallback'
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.25)
    spec = importlib.util.spec_from_file_location('fixed_semantic_measurement', RQ2 / 'engineering_v210/build_unified_text_semantic_scores_v1.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    textfile = RQ2 / 'tmp/v210_unified_text_semantic_proxy_r1/prompt_embeddings.npy'
    prompts = np.load(textfile, allow_pickle=False)
    slots = [list(m.PROMPTS).index(d) for d in DIMS]
    pairs = np.stack([prompts[2 * j] - prompts[2 * j + 1] for j in slots])
    assert pairs.shape == (8, 768)
    manifest = json.loads((FRAME / 'MANIFEST.json').read_bytes())
    pins = [s['model_provenance'] for s in manifest['source_files'] if s['model_provenance']]
    assert pins and all((p['revision'] == m.MODEL_REVISION for p in pins))
    protocol = dict(version='video8_alignment_20261208_r1', registered_UTC=datetime.now(timezone.utc).isoformat(), scientific_question='Does a video representation aligned to the same eight environmental dimensions improve mental-distress prediction and local association analysis relative to generic audiovisual inputs?', domains=DIMS, domain_names=NAMES, video_measurement='Cosine contrast of cached SigLIP2 image vectors with the exact adverse-minus-favourable prompt pairs used by the eight-domain text measurement; model-inferred visual appraisal, separately identified from spoken human evaluation.', heat_air_scope='Visual cues to perceived thermal comfort and air quality; not temperature,concentration or verified personal experience.', source_embeddings_revision=m.MODEL_REVISION, source_prompt_sha256=sha(textfile), source_frame_manifest_sha256=sha(FRAME / 'MANIFEST.json'), source_protocol_sha256=sha(BASE / 'FROZEN_MATCHED_SERIES.json'), arms=['MM_AV51', 'MM_VIDEO8', 'MM_VIDEO8_COVERAGE', 'MM_NO_VIDEO'], primary_contrast='MM_VIDEO8 versus matched MM_VIDEO8_COVERAGE; generic AV51 and no-video are additional comparisons.', samples='All existing8440 native tract-years;same64spatial directions and first inner split; no complete-case deletion.', video_exclusions='Exact original strict282 source/year/location eligibility, parent and inner whole-source-component exclusions retained. No dates copied or coverage filled.', fit_scaling='Centre each video domain on available fitting rows; missing centred values=0, explicit per-domain availability plus frame quality and coverage; inactive fitting columns disabled.', budget=dict(recipes=3, maximum_epochs=384, minimum_epochs=64, patience=64, every_epochs=8, seeds=[20261121, 20261122, 20261123], neural_fit_calls=64 * 4 * 6), selection='Inner RMSE only; outer outcomes sealed until all256arm-direction predictions and768cold checkpoint replays complete.', metrics=['RMSE_pp', 'MAE_pp', 'R2', 'bias_pp', 'paired_direction_differences', 'source_support_stratified_results'], uncertainty='All overlapping directions and all seeds retained; empirical distributions,IQRs and variation; no invented independent-fold CI.', runtime='Prefer formal A800; metadata connection not qualified on this attempt, use previously authorized local RTX5070Ti fallback with25%device-memory budget; CUDA forward/backward and checkpoint replay required.', run_directory=str(RUN), frozen_inputs_and_checkpoints_changed=False, proxy_analysis=True, formal=False, new_results_automatically_adopted=False)
    assert not (R / 'FROZEN_VIDEO8_PROTOCOL.json').exists(), 'Preparation already registered; use existing files.'
    save(R / 'FROZEN_VIDEO8_PROTOCOL.json', protocol)
    RUN.mkdir(parents=True, exist_ok=True)
    (R / 'inputs').mkdir(exist_ok=True)
    pt = torch.as_tensor(pairs, device='cuda')
    start = time.perf_counter()
    rows = []
    for f in sorted(FRAME.glob('C*.npz')):
        with np.load(f, allow_pickle=False) as a:
            emb = a['frame_embedding']
            available = a['frame_available']
            enabled = bool(a['frame_fit_enabled'])
            n = int(a['n'])
            ids = a['ids']
            quality = a['frame_quality']
        with torch.inference_mode():
            raw = (torch.as_tensor(emb, device='cuda') @ pt.T).cpu().numpy()
        assert np.isfinite(raw).all()
        raw[~available] = np.nan
        valid = np.isfinite(raw)
        count = valid[:n].sum(0)
        mu = np.divide(np.nansum(raw[:n], axis=0), count, out=np.zeros(8), where=count > 0)
        centred = np.where(valid, raw - mu, 0)
        sd = centred[:n].std(0)
        active = (count >= 2) & (sd > 1e-08) & enabled
        z = centred / np.where(sd > 1e-08, sd, 1)
        z[:, ~active] = 0
        flags = valid & active[None, :]
        video = np.c_[z, flags.astype(float), quality, available.astype(float)].astype('float32')
        assert video.shape == (len(ids), 18) and np.isfinite(video).all()
        with np.load(BASE / 'inputs' / f.stem / 'MEASUREMENT_SOURCE.npz', allow_pickle=False) as b:
            assert np.array_equal(ids, b['ids']) and n == int(b['n'])
        out = R / 'inputs' / f.name
        np.savez_compressed(out, ids=ids, n=n, video8=video, raw_video8=raw, active=active, mean=mu, scale=sd, available=available, enabled=enabled)
        rows.append(dict(case=f.stem, path=str(out), sha256=sha(out), n=n, rows=len(ids), fit_available=int(available[:n].sum()), held_available=int(available[n:].sum()), active_dimensions=int(active.sum()), enabled=enabled))
    with np.load(FRAME / 'FRAME_EMBEDDINGS.npz', allow_pickle=False) as a:
        em = a['frame_embedding']
        em = em / np.linalg.norm(em, axis=1, keepdims=True)
        with torch.inference_mode():
            frame_scores = (torch.as_tensor(em, device='cuda') @ pt.T).cpu().numpy()
        np.savez_compressed(R / 'VIDEO8_FRAME_SCORES.npz', frame_key_sha256=a['frame_key_sha256'], numeric_row=a['numeric_row'], domain=np.array(DIMS), scores=frame_scores)
    torch.cuda.synchronize()
    report = dict(status='PREPARED_all128_designs_on_CUDA', designs=len(rows), domains=8, frames=282, native_tract_years=33, known_direct_effective_held_tract_years=1, records=rows, seconds=time.perf_counter() - start, device=torch.cuda.get_device_name(), GPU_array_projection=True, prompt_and_frame_model_revision_match=True, prompt_provenance=str(RQ2 / 'engineering_v210/build_unified_text_semantic_scores_v1.py'), health_outcomes_read=False, training_started=False)
    assert len(rows) == 128
    save(R / 'INPUTS_COMPLETE.json', report)
    print(json.dumps({k: v for (k, v) in report.items() if k not in ['records', 'prompt_provenance']}))
if __name__ == '__main__':
    main()
