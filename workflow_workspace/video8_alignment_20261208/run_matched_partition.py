"""Partition-only backend for the unchanged frozen15-model experiment."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
import sys, json, hashlib
R = Path(__file__).resolve().parent
rank = int(sys.argv[1])
assert rank in range(4)
source = R / 'run_matched_video8.py'
text = source.read_text(encoding='utf8')
changes = {"c=config();v.save(OUT/'FROZEN_MATCHED_VIDEO8_15.json',c)": "c=json.loads((OUT/'FROZEN_MATCHED_VIDEO8_15.json').read_bytes());assert c==config()", 'torch.cuda.set_per_process_memory_fraction(.25)': 'torch.cuda.set_per_process_memory_fraction(.08)', 'actual_allocator_fraction=.25': 'actual_allocator_fraction=.08', "OUT/'CUDA_RUNTIME.json'": f"OUT/'WORKER_{rank}_CUDA_RUNTIME.json'", "OUT/'CUDA_ADMISSION.json'": f"OUT/'WORKER_{rank}_CUDA_ADMISSION.json'", "lock=OUT/'RUN.lock'": f"lock=OUT/'WORKER_{rank}.lock'", "for spec in c['case_specs']:": f"for spec in [s for i,s in enumerate(c['case_specs'])if i%4=={rank}]:", "v.save(OUT/'TRAINING_COMPLETE.json'": f"v.save(OUT/'WORKER_{rank}_COMPLETE.json'", "v.save(OUT/'FAILED.json'": f"v.save(OUT/'WORKER_{rank}_FAILED.json'"}
for (old, new) in changes.items():
    assert old in text, old
    text = text.replace(old, new)
ns = {'__file__': str(source), '__name__': 'frozen_matched_partition'}
exec(compile(text, str(source), 'exec'), ns)
original_write = ns['w'].write

def partition_write(path, data):
    path = Path(path)
    if path == ns['OUT'] / 'RUN_STATE.json':
        path = ns['OUT'] / f'WORKER_{rank}_RUN_STATE.json'
    return original_write(path, data)
ns['w'].write = partition_write
ns['main']()
