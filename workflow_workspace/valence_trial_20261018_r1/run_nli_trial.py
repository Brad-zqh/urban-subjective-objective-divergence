"""Independent GPU NLI evidence gates, without human-accuracy claims."""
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
from run_trial_models import ROOT, PRIOR, guard, save_json
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def main() -> None:
    """Measure topic and positive/negative entailment on unique real texts."""
    lock = ROOT / 'inference.lock.json'
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'stage': 'nli'}, stream)
    started = time.perf_counter()
    try:
        guard(1.8)
        torch.set_num_threads(2)
        torch.manual_seed(20261018)
        torch.cuda.reset_peak_memory_stats()
        model_path = ROOT / 'models/nli'
        model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True, use_safetensors=True, trust_remote_code=False, dtype=torch.float32).eval().to('cuda')
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=False)
        labels = {int(k): v.lower() for (k, v) in model.config.id2label.items()}
        assert set(labels.values()) == {'contradiction', 'entailment', 'neutral'}
        topics = json.loads((PRIOR / 'topic_ontology.json').read_text(encoding='utf-8'))
        cases = [json.loads(line) for line in (ROOT / 'restricted/vlm_inputs.jsonl').read_text(encoding='utf-8').splitlines()]
        context_path = ROOT / 'restricted/context_inputs.jsonl'
        if context_path.exists():
            cases += [json.loads(line) for line in context_path.read_text(encoding='utf-8').splitlines()]
        unique = {case['text_sha256']: case for case in cases}
        target = ROOT / 'restricted/nli_trial.jsonl'
        if target.exists():
            raise FileExistsError('NLI output exists; do not overwrite')
        count = 0
        with target.open('w', encoding='utf-8') as stream:
            for (key, case) in unique.items():
                for topic in topics:
                    hypotheses = {'relevance': f"The author describes or evaluates {topic['aspect']} in a public outdoor setting.", 'positive': f"The author expresses a favorable view of {topic['aspect']} of this public outdoor environment.", 'negative': f"The author expresses an unfavorable view of {topic['aspect']} of this public outdoor environment."}
                    inputs = tokenizer([case['text']] * 3, list(hypotheses.values()), padding=True, truncation='only_first', max_length=256, return_tensors='pt').to('cuda')
                    with torch.inference_mode():
                        probabilities = model(**inputs).logits.float().softmax(-1).cpu().tolist()
                    scores = {kind: {labels[i]: p for (i, p) in enumerate(vector)} for (kind, vector) in zip(hypotheses, probabilities)}
                    entailment = {kind: values['entailment'] for (kind, values) in scores.items()}
                    related = entailment['relevance'] >= 0.7
                    polarity_supported = max(entailment['positive'], entailment['negative']) >= 0.7
                    separated = abs(entailment['positive'] - entailment['negative']) >= 0.2
                    label = ('positive' if entailment['positive'] > entailment['negative'] else 'negative') if related and polarity_supported and separated else 'abstain'
                    stream.write(json.dumps({'text_sha256': key, 'aspect': topic['key'], 'scores': scores, 'entailment': entailment, 'gate_label': label, 'related': related, 'calibrated': False}) + '\n')
                    count += 3
                stream.flush()
        save_json(ROOT / 'nli_execution.json', {'stage': 'nli', 'device': 'cuda', 'gpu': torch.cuda.get_device_name(), 'model': json.loads((ROOT / 'nli_model.json').read_text(encoding='utf-8')), 'unique_texts': len(unique), 'classified_pairs': count, 'labels': labels, 'thresholds_prespecified': {'entailment': 0.7, 'polarity_margin': 0.2}, 'peak_torch_allocated_gib': torch.cuda.max_memory_allocated() / 1024 ** 3, 'seconds_total': time.perf_counter() - started, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'human_labels': 0, 'health_outcome_read': False, 'proxy_analysis': True, 'formal': False})
        print(json.dumps({'nli_pairs': count, 'unique_texts': len(unique), 'device': 'cuda'}), flush=True)
    finally:
        lock.unlink()
if __name__ == '__main__':
    main()
