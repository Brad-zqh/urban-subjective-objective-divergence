"""Reproducibility defaults for NEW local inference runs, not historical rewrites."""
from __future__ import annotations
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import copy
import os
import random
SEED = 20261019

def configure_local_inference(seed=SEED):
    """Call once in a fresh process BEFORE creating any CUDA model/tensor.

    Launch Python with PYTHONHASHSEED fixed too; changing it here is too late.
    Unsupported deterministic operations raise instead of silently falling back.
    """
    import torch
    import numpy as np
    if torch.cuda.is_initialized():
        raise RuntimeError('Apply deterministic profile before CUDA initialization')
    if os.environ.get('PYTHONHASHSEED') != str(seed):
        raise RuntimeError('Launch process with PYTHONHASHSEED=' + str(seed))
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return dict(seed=seed, deterministic_algorithms=True, cublas_workspace_config=':4096:8', cudnn_benchmark=False, cudnn_deterministic=True, allow_tf32=False, guarantee_scope='Requires fixed environment, inputs, model, preprocessing and batch schedule; verify actual repeat outputs')

def greedy_generation_config(original_config, max_new_tokens):
    """HF greedy decoding: temperature is inapplicable, not stochastic zero-temp sampling.

    API-backed generators that support temperature must instead receive 0.
    Do not pass temperature=0 with do_sample=True.
    """
    if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError('Positive integer max_new_tokens required')
    config = copy.deepcopy(original_config)
    config.do_sample = False
    config.num_beams = 1
    config.num_beam_groups = 1
    config.temperature = None
    config.top_p = 1.0
    config.top_k = 50
    config.min_p = None
    config.typical_p = 1.0
    config.epsilon_cutoff = 0.0
    config.eta_cutoff = 0.0
    config.diversity_penalty = 0.0
    config.penalty_alpha = None
    config.max_new_tokens = max_new_tokens
    config.validate()
    return config
