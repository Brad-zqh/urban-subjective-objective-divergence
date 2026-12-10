"""Generate an equation-faithful Feng simulation and audit supplied notebook.

CPU data preparation only. No empirical health records, no neural fitting.
The equivalent axis indexing is explicit; the supplied notebook reuses its
flattened u array for both coordinate axes, which is valid for this square grid.
Targets and truth are stored apart
from observable covariates to prevent coefficient-truth leakage in training.
"""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import hashlib, json
import numpy as np, pandas as pd
R = Path(__file__).resolve().parent
SOURCE = Path(_release_path('EXTERNAL_ASSET_ROOT', 'code and data'))
OUT = R / 'known_truth'
OUT.mkdir(exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    notebook = SOURCE / 'simul_data_generator.ipynb'
    doc = json.loads(notebook.read_bytes())
    code = ''.join(doc['cells'][1]['source'])
    assert 'u_patch = u[i * patch_size:(i + 1) * patch_size]' in code
    assert 'v_patch = u[j * patch_size:(j + 1) * patch_size]' in code
    (flat_u, flat_v) = np.meshgrid(np.arange(64), np.arange(64))
    flat_u = flat_u.ravel()
    flat_v = flat_v.ravel()
    literal = []
    corrected = []
    rng = np.random.RandomState(20)
    times = rng.randint(1, 257, 256)
    for i in range(16):
        for j in range(16):
            (u, v) = np.meshgrid(flat_u[i * 4:(i + 1) * 4], flat_u[j * 4:(j + 1) * 4])
            literal.extend(zip(u.ravel().tolist(), v.ravel().tolist()))
            (u, v) = np.meshgrid(np.arange(i * 4, (i + 1) * 4), np.arange(j * 4, (j + 1) * 4))
            corrected.extend(zip(u.ravel().tolist(), v.ravel().tolist(), np.repeat(times[i * 16 + j], 16).tolist()))
    literal = np.array(literal)
    xyz = np.asarray(corrected, float)
    assert len(set(map(tuple, xyz[:, :2]))) == 4096
    assert np.array_equal(literal, xyz[:, :2])
    (u, v, t) = xyz.T
    smooth = np.c_[2 + np.cos(np.pi * (32 - u) * (32 - v) * (512 - t) / (16 * 16 * 256)), 1 + abs(np.cos(np.pi * v * t / (32 * 256))) + np.sin(np.pi * u * t / (32 * 256)), 1 + (32 ** 2 - (32 - u) ** 2) * (32 ** 2 - (32 - v) ** 2) * (256 - t / 2) / (512 ** 2 * 256)]
    noise = np.random.RandomState(20261121).normal(size=(4096, 3)) / np.array([6, 5, 4])
    truth = smooth + noise
    truth_path = OUT / 'SCORING_ONLY_TRUTH.npz'
    if not truth_path.exists():
        np.savez_compressed(truth_path, xyz=xyz, true_coefficients=truth, smooth_coefficients=smooth)
    seeds = list(range(1, 101))
    splits = []
    for seed in seeds:
        rg = np.random.RandomState(seed)
        x = np.c_[np.ones(4096), rg.uniform(0, 1, (4096, 2))]
        y = (x * truth).sum(1)
        weights = 1 / np.maximum(np.hypot(u, v), 1)
        weights /= weights.sum()
        fit = np.sort(rg.choice(4096, int(0.3 * 4096), replace=False, p=weights))
        held = np.setdiff1d(np.arange(4096), fit)
        patch = v.astype(int) // 4 * 16 + u.astype(int) // 4
        validation_patches = np.arange(256)[np.arange(256) % 5 == 0]
        valid = fit[np.isin(patch[fit], validation_patches)]
        train = np.setdiff1d(fit, valid)
        assert not set(patch[train]) & set(patch[valid])
        folder = OUT / f'R{seed:03d}'
        folder.mkdir(exist_ok=True)
        path = folder / 'OBSERVABLES.npz'
        if not path.exists():
            np.savez_compressed(path, x=x.astype('float32'), xyz=xyz.astype('float32'), outer_fit=fit, outer_held=held, inner_fit=train, inner_valid=valid)
        train_y = folder / 'FIT_TARGETS.npz'
        if not train_y.exists():
            np.savez_compressed(train_y, outer_y=y[fit], inner_y=y[train], inner_valid_y=y[valid])
        score_y = folder / 'SCORING_ONLY_TARGETS.npz'
        if not score_y.exists():
            np.savez_compressed(score_y, y=y)
        splits.append(dict(repetition=seed, observables_sha256=sha(path), fit_targets_sha256=sha(train_y), scoring_targets_sha256=sha(score_y), outer_fit=len(fit), outer_held=len(held), inner_fit=len(train), inner_valid=len(valid)))
    audit = dict(notebook=str(notebook), notebook_sha256=sha(notebook), literal_rows=len(literal), literal_unique_space_points=len(set(map(tuple, literal))), literal_u_unique=int(len(np.unique(literal[:, 0]))), literal_v_unique=int(len(np.unique(literal[:, 1]))), corrected_unique_space_points=4096, indexing_difference='No coordinate change. Explicit independent axes are elementwise identical to the author notebook, which intentionally uses flattened u for both patch axes on this square grid.', coefficient_noise_difference='Paper says fixed coefficient fields across realizations; supplied notebook redraws coefficient noise per predictor seed. This controlled simulation fixes one declared coefficient-noise field and exports smooth truth separately.', density_label_difference='Feng Eq(10) defines sparse <=Q30 and dense >=Q70; Table 5 header reverses these labels. Evaluation will follow Eq(10) and save numeric thresholds.', target_table_difference='Feng Table 9 GTCNNWR testing row duplicates training values, whereas page 24 text reports testing R2=.752 and RMSE=.399. Neither is imported as our result.', replicate_type='Equation-faithful controlled adaptation, not exact published-number reproduction', source_pages=[12, 13], source_equations=[13, 14, 15, 16], seeds=seeds, truth_sha256=sha(truth_path), records=splits, health_target_opened=False, neural_training_steps=0, all_outputs_on_E=True)
    (OUT / 'SOURCE_AND_DATA_AUDIT.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k: v for (k, v) in audit.items() if k != 'records'}, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
