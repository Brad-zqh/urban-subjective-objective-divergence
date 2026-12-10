"""Bounded CUDA VAD -> pinned Whisper transcription; no automatic subjective score.

No training split: frozen external inference, no tuning, no local accuracy claim.
"""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import os
os.environ.update(TEMP=_release_path('RUNTIME_ROOT', '.'), TMP=_release_path('RUNTIME_ROOT', '.'), PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', HF_HOME=_release_path('EXTERNAL_ASSET_ROOT', 'hf'), CUBLAS_WORKSPACE_CONFIG=':4096:8')
from pathlib import Path
from datetime import datetime
import gc
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import wave
import zlib
import numpy as np
import pandas as pd
import psutil
ROOT = Path(__file__).resolve().parent
INDEX = Path(_release_path('EXTERNAL_ASSET_ROOT', 'Chicago_citywalk_quality_index_20261015.csv'))
FFMPEG = Path(_release_path('EXTERNAL_ASSET_ROOT', 'ffmpeg.exe'))
CACHE = Path(_release_path('EXTERNAL_ASSET_ROOT', 'citywalk-speech'))
MODEL = CACHE / 'whisper-large-v3-turbo'
VAD = CACHE / 'silero-vad'
POLICY = ROOT.parent / 'reproducibility_20261020_r1'
sys.path.insert(0, str(POLICY))
from deterministic_inference import configure_local_inference, greedy_generation_config

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda : f.read(4 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()

def save(name: str, value: dict) -> None:
    target = ROOT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(8):
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * 2 ** min(attempt, 4))

def progress(stage: str, **kwargs) -> None:
    data = dict(stage=stage, pid=os.getpid(), create_time=psutil.Process().create_time(), updated=datetime.now().astimezone().isoformat(), proxy_analysis=True, formal=False, **kwargs)
    save('progress.json', data)
    print(json.dumps(data, ensure_ascii=False), flush=True)

def select(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Use actual published_at_utc, not the partially populated year shortcut."""
    f = frame.copy()
    dates = pd.to_datetime(f.published_at_utc, errors='coerce', utc=True, format='mixed')
    f['sample_publication_year'] = dates.dt.year
    duration = pd.to_numeric(f.duration_seconds, errors='coerce')
    f = f[f.media_status.eq('complete') & duration.ge(cfg['clip_start_s'] + cfg['clip_duration_s']) & f.sample_publication_year.isin(cfg['publication_years'])]
    chosen = []
    for (_, group) in f.groupby('sample_publication_year', sort=True):
        for row in group.sort_values('video_id').itertuples(index=False):
            if Path(row.media_path).is_file():
                chosen.append(row._asdict())
                break
    if not chosen:
        raise RuntimeError('No qualifying source videos')
    return pd.DataFrame(chosen).reset_index(drop=True)

def read_pcm(path: Path, sr: int) -> np.ndarray:
    with wave.open(str(path), 'rb') as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, sr)
        x = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError('Empty/nonfinite audio')
    return x

def guard(cuda_gib: float=2.0) -> None:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no neural CPU fallback')
    if torch.cuda.mem_get_info()[0] < cuda_gib * 1024 ** 3 or psutil.virtual_memory().available < 2 * 1024 ** 3:
        raise MemoryError('CUDA/RAM reserve; do not terminate another project')

def prepare(cfg: dict) -> pd.DataFrame:
    frame = pd.read_csv(INDEX, dtype=str, keep_default_na=False)
    chosen = select(frame, cfg)
    output = ROOT / 'restricted/PILOT_SELECTION.parquet'
    if output.exists():
        assert pd.read_parquet(output).video_id.tolist() == chosen.video_id.tolist()
    else:
        chosen.to_parquet(output, index=False)
    contract = dict(code_sha256=digest(Path(__file__)), config_sha256=digest(ROOT / 'config.json'), index_sha256=digest(INDEX), selection_sha256=digest(output), ffmpeg_sha256=digest(FFMPEG), policy_sha256=digest(POLICY / 'deterministic_inference.py'), vad_model_sha256=digest(VAD / 'silero_vad.jit'), vad_utility_sha256=digest(VAD / 'utils_vad.py'), selection_count=len(chosen), selection_years=chosen.sample_publication_year.astype(int).tolist(), missing_publication_cohorts=sorted(set(cfg['publication_years']) - set(chosen.sample_publication_year)), publication_is_not_capture_year=True, metadata_api_points_used=False, author_speech_verified=False, health_outcomes_read=False, proxy_analysis=True, formal=False)
    path = ROOT / 'RUN_CONTRACT.json'
    if path.exists():
        assert json.loads(path.read_text('utf-8')) == contract
    else:
        save('RUN_CONTRACT.json', contract)
    for (i, row) in chosen.iterrows():
        out = ROOT / 'audio' / str(row.video_id + '.wav')
        info = Path(row.media_path).stat()
        if not out.exists():
            command = [str(FFMPEG), '-nostdin', '-hide_banner', '-n', '-threads', '2', '-ss', str(cfg['clip_start_s']), '-i', row.media_path, '-t', str(cfg['clip_duration_s']), '-vn', '-ac', '1', '-ar', str(cfg['sample_rate']), '-c:a', 'pcm_s16le', str(out)]
            result = subprocess.run(command, capture_output=True, timeout=180)
            (ROOT / 'audio' / str(row.video_id + '.ffmpeg.log')).write_bytes(result.stderr)
            if result.returncode:
                raise RuntimeError('Audio extraction failed ' + row.video_id)
        x = read_pcm(out, cfg['sample_rate'])
        assert abs(len(x) / cfg['sample_rate'] - cfg['clip_duration_s']) < 0.1
        assert (Path(row.media_path).stat().st_size, Path(row.media_path).stat().st_mtime_ns) == (info.st_size, info.st_mtime_ns)
        receipt = dict(video_id=row.video_id, audio_sha256=digest(out), source_size=info.st_size, source_mtime_ns=info.st_mtime_ns, audio_samples=len(x), clip_start_s=cfg['clip_start_s'])
        path = ROOT / 'audio' / str(row.video_id + '.json')
        if path.exists():
            assert json.loads(path.read_text('utf-8')) == receipt
        else:
            save(str(path.relative_to(ROOT)), receipt)
        progress('audio_extraction', clips_completed=i + 1, clips_total=len(chosen))
    return chosen

def vad_stage(chosen: pd.DataFrame, cfg: dict) -> None:
    import torch
    spec = importlib.util.spec_from_file_location('pinned_silero_utilities', VAD / 'utils_vad.py')
    utility = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utility)
    model = torch.jit.load(str(VAD / 'silero_vad.jit'), map_location='cuda').eval()
    assert {p.device.type for p in model.parameters()} == {'cuda'}

    class Recorder:

        def reset_states(self):
            self.probs = []
            model.reset_states()

        def __call__(self, x, sr):
            value = model(x, sr)
            assert value.device.type == 'cuda'
            self.probs.append(float(value.item()))
            return value
    wrapper = Recorder()
    segments = []
    summaries = []
    for (n, row) in chosen.iterrows():
        guard()
        out = ROOT / 'vad' / str(row.video_id + '.json')
        if out.exists():
            data = json.loads(out.read_text('utf-8'))
            assert data['audio_sha256'] == digest(ROOT / 'audio' / str(row.video_id + '.wav'))
            assert digest(ROOT / 'vad' / str(row.video_id + '.npz')) == data['probabilities_sha256']
        else:
            x = read_pcm(ROOT / 'audio' / str(row.video_id + '.wav'), cfg['sample_rate'])
            progress('cuda_voice_activity_detection', clips_completed=n, clips_total=len(chosen), video_id=row.video_id)
            times = utility.get_speech_timestamps(torch.from_numpy(x).to('cuda'), wrapper, sampling_rate=cfg['sample_rate'], threshold=cfg['vad_threshold'], min_speech_duration_ms=cfg['vad_min_speech_ms'], min_silence_duration_ms=cfg['vad_min_silence_ms'], max_speech_duration_s=cfg['vad_max_speech_s'], speech_pad_ms=cfg['vad_pad_ms'])
            values = np.array(wrapper.probs, dtype=np.float32)
            assert np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
            np.savez_compressed(ROOT / 'vad' / str(row.video_id + '.npz'), speech_probability=values)
            data = dict(video_id=row.video_id, audio_sha256=digest(ROOT / 'audio' / str(row.video_id + '.wav')), segments=times, probabilities_sha256=digest(ROOT / 'vad' / str(row.video_id + '.npz')), neural_device='cuda', cpu_offload=False, author_speech_verified=False)
            save(str(out.relative_to(ROOT)), data)
        for (i, s) in enumerate(data['segments']):
            assert 0 <= s['start'] < s['end'] <= cfg['clip_duration_s'] * cfg['sample_rate']
            seconds = (s['end'] - s['start']) / cfg['sample_rate']
            segments.append(dict(segment_id=row.video_id + '_' + str(i), video_id=row.video_id, start_sample=s['start'], end_sample=s['end'], duration_s=seconds, video_start_s=cfg['clip_start_s'] + s['start'] / cfg['sample_rate'], video_end_s=cfg['clip_start_s'] + s['end'] / cfg['sample_rate'], publication_year=int(row.sample_publication_year), recording_date_metadata=row.recording_date_utc, asr_eligible=seconds >= cfg['asr_min_segment_s'], author_role='unknown_speaker', measurement_tract=None, route_verified=False, valid_subjective_valence=False))
        summaries.append(dict(video_id=row.video_id, vad_segments=len(data['segments']), speech_candidate_seconds=sum(((s['end'] - s['start']) / cfg['sample_rate'] for s in data['segments']))))
        progress('vad_clip_committed', clips_completed=n + 1, clips_total=len(chosen), segments=len(segments))
    fields = ['segment_id', 'video_id', 'start_sample', 'end_sample', 'duration_s', 'video_start_s', 'video_end_s', 'publication_year', 'recording_date_metadata', 'asr_eligible', 'author_role', 'measurement_tract', 'route_verified', 'valid_subjective_valence']
    table = pd.DataFrame(segments, columns=fields)
    table.to_parquet(ROOT / 'restricted/SPEECH_CANDIDATE_SEGMENTS.parquet', index=False)
    save('VAD_COMPLETE.json', dict(clips=len(chosen), audio_seconds=len(chosen) * cfg['clip_duration_s'], candidate_segments=len(table), asr_eligible_segments=int(table.asr_eligible.sum()), by_video=summaries, device='cuda', author_speech_verified=False, route_verified=False, valid_subjective_valence=False))
    del model, wrapper
    gc.collect()
    torch.cuda.empty_cache()

def wait_for_models(cfg: dict) -> None:
    """Wait for the already-running downloader, then revalidate updated fetch script."""
    tic = time.monotonic()
    attempted = False
    while not (ROOT / 'MODEL_RECEIPTS.json').exists():
        processes = []
        for proc in psutil.process_iter(['pid', 'cmdline']):
            try:
                command = ' '.join(proc.info['cmdline'] or [])
                if 'citywalk_speech_20261020_r1/prepare_models.py' in command and proc.pid != os.getpid():
                    processes.append(proc.pid)
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                continue
        partial = MODEL / 'model.safetensors.part'
        finished = MODEL / 'model.safetensors'
        downloaded = partial.stat().st_size if partial.exists() else finished.stat().st_size if finished.exists() else 0
        progress('waiting_for_whisper_download', downloaded_bytes=downloaded, total_model_bytes=1617824864, downloader_pids=processes, vad_complete=True)
        if not processes:
            if attempted:
                raise RuntimeError('Model preparation failed; inspect model_prepare.log')
            attempted = True
            with (ROOT / 'model_prepare.log').open('wb') as log:
                env = dict(os.environ)
                env.pop('HF_HUB_OFFLINE', None)
                result = subprocess.run([sys.executable, '-B', str(ROOT / 'prepare_models.py')], env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError('Model preparation failed; inspect model_prepare.log')
        if time.monotonic() - tic > cfg['model_wait_timeout_s']:
            raise TimeoutError('Whisper model wait expired')
        time.sleep(15)

def asr_stage(cfg: dict) -> None:
    import torch
    import transformers
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
    receipts = json.loads((ROOT / 'MODEL_RECEIPTS.json').read_text('utf-8'))
    for entry in receipts['files']:
        assert digest(Path(entry['path'])) == entry['sha256']
    guard(4.0)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float16, attn_implementation='eager').eval().to('cuda')
    assert {p.device.type for p in model.parameters()} == {'cuda'}
    config = greedy_generation_config(model.generation_config, cfg['asr_max_new_tokens'])
    table = pd.read_parquet(ROOT / 'restricted/SPEECH_CANDIDATE_SEGMENTS.parquet')
    eligible = table[table.asr_eligible].reset_index(drop=True)
    save('ASR_CONTRACT.json', dict(run_contract_sha256=digest(ROOT / 'RUN_CONTRACT.json'), model_receipts_sha256=digest(ROOT / 'MODEL_RECEIPTS.json'), segments_sha256=digest(ROOT / 'restricted/SPEECH_CANDIDATE_SEGMENTS.parquet'), torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda, generation_config=config.to_dict(), temperature=0.0, temperature_fallback=False, do_sample=False, condition_on_prev_tokens=False, language='automatic detection; no forced English/translation', device='cuda', dtype='float16', attn_implementation='eager', batch_size=1, config=cfg))
    records = []
    repeat_count = 0
    for (i, row) in eligible.iterrows():
        path = ROOT / 'asr' / str(row.segment_id + '.json')
        if path.exists():
            records.append(json.loads(path.read_text('utf-8')))
            continue
        guard()
        x = read_pcm(ROOT / 'audio' / str(row.video_id + '.wav'), cfg['sample_rate'])[int(row.start_sample):int(row.end_sample)]
        assert len(x) <= cfg['sample_rate'] * 30
        inputs = processor(x, sampling_rate=cfg['sample_rate'], return_tensors='pt', return_attention_mask=True)
        inputs = {k: v.to('cuda', dtype=torch.float16) if k == 'input_features' else v.to('cuda') for (k, v) in inputs.items()}

        def infer():
            with torch.inference_mode():
                return model.generate(**inputs, generation_config=config, temperature=0.0, task='transcribe', condition_on_prev_tokens=False, return_timestamps=False, return_dict_in_generate=True, output_scores=True)
        output = infer()
        ids = output.sequences[0].cpu().tolist()
        repeated = None
        if i < 3:
            check = infer()
            repeated = check.sequences[0].cpu().tolist() == ids
            if not repeated:
                raise RuntimeError('Fixed input ASR token replay differed')
            repeat_count += 1
            del check
        text = processor.tokenizer.decode(ids, skip_special_tokens=True)
        transition = model.compute_transition_scores(output.sequences, output.scores, normalize_logits=True)[0].float().cpu().numpy()
        valid = transition[np.isfinite(transition)]
        mean = float(valid.mean()) if len(valid) else None
        compressed = len(zlib.compress(text.encode('utf-8')))
        ratio = len(text.encode('utf-8')) / compressed if compressed else 0
        record = dict(segment_id=row.segment_id, video_id=row.video_id, video_start_s=float(row.video_start_s), video_end_s=float(row.video_end_s), text=text, token_ids=ids, mean_generated_token_log_probability=mean, low_logprob_diagnostic=mean is None or mean < -1, compression_ratio_diagnostic=ratio, repetitive_diagnostic=ratio > 2.4, token_limit_reached=len(output.scores) >= cfg['asr_max_new_tokens'], deterministic_replay_equal=repeated, author_role='unknown_speaker', author_speech_verified=False, measurement_tract=None, environment_evaluation_verified=False, valid_subjective_valence=False, asr_contract_sha256=digest(ROOT / 'ASR_CONTRACT.json'))
        save(str(path.relative_to(ROOT)), record)
        records.append(record)
        progress('cuda_speech_transcription', segments_completed=i + 1, segments_total=len(eligible), video_id=row.video_id, author_speech_verified=False)
        del output
    pd.DataFrame(records).to_parquet(ROOT / 'restricted/TRANSCRIPT_CANDIDATES.parquet', index=False)
    save('RESULTS.json', dict(asr_segments=len(records), nonempty_transcripts=sum((bool(x['text'].strip()) for x in records)), repeated_segments=repeat_count, author_speech_verified=False, route_verified=False, valid_subjective_valence=False, neural_device='cuda', cpu_offload=False, proxy_analysis=True, formal=False))
    progress('complete', asr_segments=len(records))

def main() -> None:
    for name in ['audio', 'vad', 'asr', 'restricted']:
        (ROOT / name).mkdir(exist_ok=True)
    lock = ROOT / 'run.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, json.dumps(dict(pid=os.getpid(), create_time=psutil.Process().create_time(), command=psutil.Process().cmdline())).encode())
    try:
        cfg = json.loads((ROOT / 'config.json').read_text('utf-8'))
        profile = configure_local_inference(cfg['seed'])
        import torch
        torch.set_num_threads(2)
        guard()
        save('DETERMINISTIC_PROFILE.json', profile)
        chosen = prepare(cfg)
        vad_stage(chosen, cfg)
        wait_for_models(cfg)
        asr_stage(cfg)
    except Exception as error:
        save('failure.json', dict(error=repr(error), updated=datetime.now().astimezone().isoformat(), pid=os.getpid()))
        raise
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
