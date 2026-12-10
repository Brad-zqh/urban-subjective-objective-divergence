"""Resume planning in a fresh CUDA process after completed explanation replay."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[1]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
import inspect, textwrap, json
from pathlib import Path
import replay_global_derived as host
lines = inspect.getsource(host.main).splitlines(keepends=True)
start = next((i for (i, line) in enumerate(lines) if line.strip().startswith('# Reuse all21 physical target vectors')))
tail = textwrap.dedent(''.join(lines[start:]))
assert tail.count("context['main']()") == 1
root = Path(__file__).resolve().parent
(root / 'GLOBAL_PLANNING_RECOVERY.json').write_text(json.dumps(dict(reason='Fresh process avoids a second torch interop-thread initialization; explanation replay already complete. Original planning operator and protocol unchanged.', original_entry=str(Path(host.__file__)), original_entry_sha256=host.v.sha(host.__file__), new_runner_sha256=host.v.sha(__file__), existing_completed_planning_cases=0), indent=2) + '\n', encoding='utf8')
exec(compile(tail, host.__file__, 'exec'), vars(host))
