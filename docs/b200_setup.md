# NHNHOME B200 setup (sm_100)

This site (NHNHOME) is a B200-only deployment. The repo's two upstream
install paths (`uv` and `pixi`) both target other architectures by
default, so neither works out of the box on B200:

| Upstream path | Target arch | Why it fails on B200 |
|---|---|---|
| `uv sync` (`pyproject.toml`) | sm_80 / sm_90 | `torch 2.7.0+cu126` ships no sm_100 CUBIN → `CUDA error: no kernel image is available for execution on the device` at the first CUDA call. |
| `pixi -e rldx` (upstream) | sm_120 (RTX 5090) | flash-attn is source-built for sm_120 only; torch 2.8.0+cu128 has sm_100 prebuilt but flash-attn would not. |

The fix is to **reuse the `pixi -e rldx` environment** (CUDA 12.8 +
torch 2.8.0+cu128) and **retarget it from sm_120 to sm_100**. This is
the most stable option because:

- `torch 2.8.0+cu128` already includes sm_100 prebuilt kernels — no
  torch source build required.
- `cuda-toolkit=12.8` is the first toolkit with full sm_100 support.
- flash-attn just needs a single-arch source build (sm_100 only) — a
  few minutes, not the 4-arch default.
- The `uv` path in `pyproject.toml` is left untouched, so other sites /
  CI / CPU-only lint flows keep working.

The `pixi -e inference` env is **not** retargeted — NHNHOME only
exercises the training env.

## What was changed in the repo

1. `pixi.toml`, `[feature.rldx.tasks.install-flash-attn]`:
   `FLASH_ATTN_CUDA_ARCHS = "120"` → `"100"`.
2. `pixi.toml`, `[feature.rldx.activation]`:
   `TORCH_CUDA_ARCH_LIST = "sm_120"` → `"sm_100"`.
3. `pixi.toml` header comment block: documents the retarget.
4. `run_scripts/train/benchmarks/finetune_rldx1_gr1_FineAct_sbatch.sh`:
   `uv run torchrun ...` → `pixi run -e rldx torchrun ...` (both
   stage1 and stage2 launches).

No other files were touched. `pyproject.toml`, `uv.lock`, and the
inference env in `pixi.toml` are unchanged.

## Install

```bash
cd /NHNHOME/data/wook/RLDX-1

# One-time: pixi itself (only needed if `which pixi` is empty).
curl -fsSL https://pixi.sh/install.sh | sh
# (then re-source the shell or open a new login)

# Resolve + materialise .pixi/envs/rldx
pixi install -e rldx

# Source-build flash-attn 2.8.3 for sm_100, then editable-install rldx.
# First run is ~10 min; cached after that.
pixi run -e rldx postinstall
```

## Verify

```bash
pixi run -e rldx python -c "
import torch
print('torch:', torch.__version__)
print('cuda :', torch.version.cuda)
print('arch :', torch.cuda.get_arch_list())
print('cap  :', torch.cuda.get_device_capability())
"
```

Expected output (on B200):

```
torch: 2.8.0+cu128
cuda : 12.8
arch : [..., 'sm_90', 'sm_100', 'sm_120']
cap  : (10, 0)
```

Smoke-test flash-attn against the pixi torch:

```bash
pixi run -e rldx python -c "
import torch
from flash_attn import flash_attn_func
print('flash-attn imports OK, device cap:', torch.cuda.get_device_capability())
"
```

## Submitting a training run

The fine-tune sbatch script is already wired to use `pixi run -e rldx`:

```bash
sbatch run_scripts/train/benchmarks/finetune_rldx1_gr1_FineAct_sbatch.sh
```

If you add new sbatch scripts on this site, follow the same pattern —
`pixi run -e rldx torchrun ...` instead of `uv run torchrun ...`.

## Reverting to the upstream sm_120 target

If this checkout is ever redeployed on RTX 5090 / non-B200 Blackwell:

1. `pixi.toml`: set `FLASH_ATTN_CUDA_ARCHS = "120"` and
   `TORCH_CUDA_ARCH_LIST = "sm_120"`.
2. `pixi run -e rldx postinstall` to rebuild flash-attn for the new
   arch.
3. The sbatch script's `pixi run -e rldx torchrun` line stays the
   same — only the build target changes.
