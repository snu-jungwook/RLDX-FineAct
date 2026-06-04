# GR1 Tabletop eval — fixes applied (2026-05-10)

Two unrelated bugs blocked `eval_gr1_sbatch.sh` against the public
`RLWRLD/RLDX-1-FT-GR1` checkpoint. Both fixed; this note records what
was changed and why so the same pattern can be repeated for other
benchmarks.

## Bug 1 — vocab_size mismatch on inference load

**Symptom (server side, run_rldx_server.py):**
```
RuntimeError: Error(s) in loading state_dict for Embedding:
  size mismatch for weight: copying a param with shape torch.Size([153720, 4096])
  from checkpoint, the shape in current model is torch.Size([151936, 4096]).
```

**Root cause.** `RLDX-1-FT-GR1/config.json` references
`model_name="RLWRLD/RLDX-1-VLM"`, a non-public RLWRLD repo. Even an
authenticated HF account cannot fetch its config. The natural workaround
of pointing `model_name` at the public base `Qwen/Qwen3-VL-8B-Instruct`
yields a backbone config with `text_config.vocab_size=151936`, but
RLWRLD added 1784 special tokens in RLDX-1-VLM so every released
RLDX-1 ckpt (PT, FT-*, MT-*) ships embed_tokens / lm_head at vocab=153720.
Strict HF loader rejects the shape gap.

The training path tolerates the same mismatch because
`rldx/model/core/setup.py::_load_state_dict_with_shape_filter` silently
drops shape-mismatched keys — i.e. training runs that "worked" with
`Qwen/Qwen3-VL-8B-Instruct` actually discarded the pretrained
embed_tokens/lm_head weights without warning. Inference uses HF's
strict loader and surfaces the mismatch.

**Fix.** Hardcode the patched vocab in the architecture-only branch of
`VTCQwen3VLBackbone`:

```diff
# rldx/model/modules/backbone/adapter.py  (around line 76)
 backbone_config = AutoConfig.from_pretrained(model_name, **transformers_loading_kwargs)
+backbone_config.text_config.vocab_size = 153720
 if motion_config is not None:
     ...
```

This only runs when `skip_pretrained_weights=True` (set by
`RLDX.from_pretrained`), so the fresh-train code path that loads
upstream Qwen3-VL weights is unaffected. Token IDs are not patched —
RLWRLD kept the original 151643..151668 vision/text token IDs (RLDX
itself hardcodes `img_pattern=[151652]` in the same file, which would
break otherwise).

`config.json`'s `model_name` should stay at `Qwen/Qwen3-VL-8B-Instruct`
(or any other Qwen3-VL config repo); only `vocab_size` is patched at
load time.

## Bug 2 — `ModuleNotFoundError` on the rollout side

**Symptom (rollout_policy.py):**
```
File "rldx/__init__.py", line 66, in <module>
  from rldx.model.core import processing_rldx, rldx
...
ModuleNotFoundError: No module named 'tyro'
```

**Root cause.** `setup_RoboCasaGR1TabletopTasks.sh` intentionally installs
the project with `uv pip install --editable "$PROJECT_REPO" --no-deps`
because the rollout venv is meant to be a thin gym/mujoco client and the
model server is hosted in the main `.venv`. But `rldx/__init__.py:66`
eagerly imports the model+config stack to register `AutoConfig` /
`AutoModel` / `AutoProcessor`, which pulls the entire heavy dep tree
(`tyro`, `albumentations`, `diffusers`, `accelerate`, ...) even when the
caller only wants `EmbodimentTag`.

**Fix (chosen approach: align rollout venv to main venv versions).**
Install the minimum set of heavy deps + upgrade `transformers` to match
`pyproject.toml` (4.57.0 — same as main venv). The full sequence:

```bash
VENV=/sjw_alinlab1/home/jungwook/RLDX-1/rldx/eval/sim/robocasa-gr1-tabletop-tasks/robocasa_uv/.venv

# 1. Install rldx eager-import deps (cascade-discovered)
VIRTUAL_ENV=$VENV uv pip install \
    tyro==0.9.17 \
    albumentations \
    diffusers \
    accelerate==1.13.0

# 2. Upgrade transformers to project pin (4.51.3 → 4.57.0).
#    Required because rldx code uses transformers.masking_utils
#    (added in 4.55+).
VIRTUAL_ENV=$VENV uv pip install transformers==4.57.0

# 3. PyPI 'tree' (a different unrelated lib) gets picked up by the
#    naive cascade — replace with dm-tree, which is what 'import tree'
#    actually means in rldx.
VIRTUAL_ENV=$VENV uv pip uninstall tree
VIRTUAL_ENV=$VENV uv pip install dm-tree==0.1.8
```

**Verification.**
```bash
$VENV/bin/python -c "
from rldx.data.embodiment_tags import EmbodimentTag
from rldx.eval.sim.env_utils import get_embodiment_tag_from_env_name
from rldx.eval.sim.wrapper.multistep_wrapper import MultiStepWrapper
from rldx.policy import BasePolicy
print('ok')
"
# Expect: 'ok' (one harmless NVML warning from torch.cuda when no GPU is visible)
```

## Why we did NOT take the alternative paths

- *Modify rldx/__init__.py to wrap the eager import in try/except* —
  cleaner architecturally and matches the rollout's intended `--no-deps`
  design, but the user opted to align the rollout venv with the main
  venv instead so they share a single dep matrix.
- *Regenerate the venv with `bash setup_gr1.sh`* — would only re-create
  the same `--no-deps` state and reproduce the original error; the
  install commands above are still needed afterwards.

## What this implies for the other benchmarks

Every per-sim rollout venv (LIBERO, LIBERO-PLUS, RoboCasa, RoboCasa-365,
SIMPLER) calls the same `--no-deps` install pattern in its setup script.
Expect the identical `ModuleNotFoundError: No module named 'tyro'` on
first eval and apply the same Bug-2 fix block, swapping `$VENV` for the
appropriate `<sim>/<sim>_uv/.venv` path.

Bug 1 (vocab_size) is global — once `adapter.py:77` is patched, every
benchmark using a public RLDX-1 ckpt benefits.
