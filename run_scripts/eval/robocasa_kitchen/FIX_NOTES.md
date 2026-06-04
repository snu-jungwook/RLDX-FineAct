# RoboCasa Kitchen eval — fixes applied (2026-05-10)

Same two bugs as GR1 (see
`run_scripts/eval/gr1_tabletop/FIX_NOTES.md` for full diagnosis):

1. **vocab_size mismatch on inference load** — fixed once, globally, by
   the `adapter.py:77` patch (`backbone_config.text_config.vocab_size = 153720`).
   No additional change needed for RoboCasa.
2. **`ModuleNotFoundError: No module named 'tyro'` on the rollout side**
   — `setup_RoboCasa.sh` uses the same `--no-deps` pattern as GR1, so
   the rollout venv lacks the rldx eager-import deps.

## Commands applied to the robocasa rollout venv

```bash
VENV=/sjw_alinlab1/home/jungwook/RLDX-1/rldx/eval/sim/robocasa/robocasa_uv/.venv

# 1. Install rldx eager-import deps (tyro is the immediate trigger;
#    albumentations / diffusers / accelerate cascade behind it)
VIRTUAL_ENV=$VENV uv pip install \
    tyro==0.9.17 \
    albumentations \
    diffusers \
    accelerate==1.13.0

# 2. Upgrade transformers to project pin (4.51.3 → 4.57.0).
#    Required because rldx code uses transformers.masking_utils
#    (added in 4.55+).
VIRTUAL_ENV=$VENV uv pip install transformers==4.57.0

# 3. dm-tree provides 'import tree'. PyPI has an unrelated package
#    literally named 'tree' that a naive cascade installer will pick
#    up — install dm-tree directly to avoid that pitfall. (If the
#    wrong 'tree' was installed first, run
#    `VIRTUAL_ENV=$VENV uv pip uninstall tree` before this step.)
VIRTUAL_ENV=$VENV uv pip install dm-tree==0.1.8

# 4. NumPy/numba ABI rescue — only required for the robocasa venv.
#    Step 1's albumentations install upgrades numpy to 2.x, but the
#    robocasa setup pinned `numba==0.56.4` which was built against
#    numpy 1.x. Robosuite's `from numba import _helperlib` then dies
#    with `_ARRAY_API not found`. Pin numpy back to 1.26.4 (matches
#    main .venv and GR1 venv) and bump numba to 0.61.2 (also matches
#    GR1) which supports both numpy 1.x and the modern numba ABI.
#    GR1 sidesteps this because its setup script ships numba 0.61.2
#    out of the box.
VIRTUAL_ENV=$VENV uv pip install "numpy==1.26.4" "numba==0.61.2"
```

## Verification

```bash
$VENV/bin/python -c "
from rldx.data.embodiment_tags import EmbodimentTag
from rldx.eval.sim.env_utils import get_embodiment_tag_from_env_name
from rldx.eval.sim.wrapper.multistep_wrapper import MultiStepWrapper
from rldx.policy import BasePolicy
import robosuite, robocasa, numba, numpy
print('ok', numpy.__version__, numba.__version__)
"
# Expect: 'ok 1.26.4 0.61.2' (plus harmless NVML and robosuite-macros
# warnings).
```

## Notes for future benchmark setups

Every per-sim rollout venv produced by an `rldx/eval/sim/<sim>/setup_*.sh`
script that uses `uv pip install --editable "$PROJECT_REPO" --no-deps`
will reproduce Bug 2. Apply the same install block above with the
matching `<sim>/<sim>_uv/.venv` path.
