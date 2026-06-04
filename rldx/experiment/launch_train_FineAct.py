"""Launcher for FineAct two-stage training.

Mirrors rldx/experiment/launch_train.py but:
  - parses TrainConfigFineAct (TrainConfig + FineAct CLI flags)
  - swaps the model dataclass to RLDXFineActConfig and applies FineAct overrides
  - imports rldx.model.core.setup_FineAct so the FineAct pipeline registers itself

Stage 1: --training-stage stage1 (no --qformer-ckpt-path)
Stage 2: --training-stage stage2 --qformer-ckpt-path <Stage1_ckpt>

The --base-model-path semantics are unchanged: for both stages, point it at a
PT-VLA checkpoint (e.g. RLWRLD/RLDX-1-PT). Stage 2 additionally loads the
QFormer from --qformer-ckpt-path on top of that.
"""

import logging
import os
from pathlib import Path
from typing import Optional

from huggingface_hub import snapshot_download
from termcolor import colored
import tyro

from rldx.configs.base_config import Config, get_default_config
from rldx.configs.model.rldx_FineAct import RLDXFineActConfig  # noqa: F401 (registers config)
from rldx.configs.train_config_FineAct import TrainConfigFineAct
from rldx.experiment.assembly import (
    AssemblyInputs,
    _assert_dataset_config_mutually_exclusive,
    assemble_run_config,
    build_dataset_specs,
    build_pt_dataset_specs,
)
from rldx.experiment.experiment import run
from rldx.experiment.utils import (
    build_per_embodiment_discrete_specs,
    load_modality_config,
    snapshot_model_config,
)
from rldx.model.core.processing_rldx import EMBODIMENT_TAG_TO_PROJECTOR_INDEX

# Importing this module triggers registration of:
#   - RLDXFineActConfig with HF AutoConfig/AutoModel
#   - RLDXFineActPipeline in MODEL_REGISTRY
import rldx.model.core.setup_FineAct  # noqa: F401
from rldx.utils.dist import rank_zero_print as _print


def _resolve_base_model(
    base_path_or_id: Optional[str], revision: Optional[str] = None
) -> Optional[str]:
    if not base_path_or_id:
        return None
    if "/" in base_path_or_id and not Path(base_path_or_id).exists():
        return snapshot_download(
            repo_id=base_path_or_id, repo_type="model", local_dir=None, revision=revision
        )
    return base_path_or_id


def _select_datasets_and_tag(cli_config: TrainConfigFineAct):
    _assert_dataset_config_mutually_exclusive(cli_config)
    use_pt = (cli_config.pt_dataset_root is not None) and (cli_config.pt_dataset_mix is not None)
    if use_pt:
        return build_pt_dataset_specs(cli_config), None

    if cli_config.embodiment_tag is None:
        raise ValueError(
            "--embodiment-tag is required for finetune mode "
            "(--dataset-path / --dataset-paths)."
        )
    return build_dataset_specs(cli_config, cli_config.embodiment_tag.value), cli_config.embodiment_tag.value


def _load_yaml_config(base_model_path: Optional[str]) -> Optional[Config]:
    if base_model_path is None:
        return None
    config_yaml = Path(f"{base_model_path}/experiment_cfg/config.yaml")
    if not config_yaml.exists():
        logging.warning(
            f"experiment_cfg/config.yaml not found under {base_model_path}. "
            "Falling back to CLI/default config."
        )
        return None
    run_config = get_default_config().load(config_yaml)
    _print(f"[FineAct] Loaded config from {config_yaml}")
    return run_config


def _convert_model_to_fineact(run_config: Config) -> None:
    """Replace run_config.model with an RLDXFineActConfig that carries every
    field the parent RLDXConfig has, plus FineAct-specific defaults.

    Necessary because the standard ``assemble_run_config`` returns a Config
    whose ``model`` is the base RLDXConfig (or whatever shipped in the ckpt
    YAML); the MODEL_REGISTRY routes by ``type(config.model)`` so we need
    the dataclass instance type to be RLDXFineActConfig for the FineAct
    pipeline to be picked.
    """
    src = run_config.model
    src_dict = {}
    if hasattr(src, "to_filtered_dict"):
        src_dict = src.to_filtered_dict(exclude_augment=False)
    else:
        # Last-resort: instance attribute scrape.
        src_dict = {k: v for k, v in vars(src).items() if not k.startswith("_")}

    # Drop transformers internal fields that PretrainedConfig adds and that
    # would confuse a re-instantiation.
    for k in ("_name_or_path", "transformers_version", "torch_dtype"):
        src_dict.pop(k, None)

    # model_type must reflect FineAct so HF round-trips (config.json) point
    # at RLDXFineActConfig.
    src_dict["model_type"] = "RLDX-1-FineAct"
    new_model = RLDXFineActConfig(**src_dict)
    run_config.model = new_model


def _apply_fineact_cli_overrides(cli: TrainConfigFineAct, run_config: Config) -> None:
    """Plumb FineAct-specific CLI knobs onto run_config.model (an RLDXFineActConfig)."""
    m = run_config.model

    m.training_stage = cli.training_stage
    m.qformer_ckpt_path = cli.qformer_ckpt_path

    m.num_qformer_queries = cli.num_qformer_queries
    m.qformer_num_layers = cli.qformer_num_layers
    m.qformer_num_heads = cli.qformer_num_heads
    m.qformer_dropout = cli.qformer_dropout
    m.qformer_mlp_ratio = cli.qformer_mlp_ratio
    m.qformer_align_block_idx = cli.qformer_align_block_idx
    m.qformer_loss_lambda = cli.qformer_loss_lambda
    m.qformer_exclude_cog_tokens = cli.qformer_exclude_cog_tokens

    m.stage2_train_qformer_with_ctf = cli.stage2_train_qformer_with_ctf
    m.stage2_ctf_loss_weight = cli.stage2_ctf_loss_weight

    m.ctf_num_levels = cli.ctf_num_levels
    m.ctf_num_bins = cli.ctf_num_bins
    m.ctf_action_dim = cli.ctf_action_dim
    m.ctf_head_hidden_ratio = cli.ctf_head_hidden_ratio
    m.ctf_discrete_action_indices = list(cli.ctf_discrete_action_indices or [])
    m.ctf_per_step_action_min = list(cli.ctf_per_step_action_min) if cli.ctf_per_step_action_min else None
    m.ctf_per_step_action_max = list(cli.ctf_per_step_action_max) if cli.ctf_per_step_action_max else None

    m.fineact_action_loss_weight = cli.fineact_action_loss_weight
    m.fineact_ctf_loss_weight = cli.fineact_ctf_loss_weight

    # Per-embodiment discrete head opt-in. Both flags default False so the
    # legacy single-embodiment CTF path is unaffected when they are absent.
    m.per_embodiment_discrete_specs = cli.per_embodiment_discrete_specs
    m.merge_eef_discrete_heads = cli.merge_eef_discrete_heads
    m.zero_touch_unused_discrete_heads = bool(
        getattr(cli, "zero_touch_unused_discrete_heads", False)
    )
    if cli.merge_eef_discrete_heads and not cli.per_embodiment_discrete_specs:
        raise ValueError(
            "--merge-eef-discrete-heads requires --per-embodiment-discrete-specs. "
            "EEF merging is a routing choice within the per-embodiment head set; "
            "it has no meaning when a single shared CTF head is used."
        )
    if m.zero_touch_unused_discrete_heads and not cli.per_embodiment_discrete_specs:
        raise ValueError(
            "--zero-touch-unused-discrete-heads requires "
            "--per-embodiment-discrete-specs. Zero-touching has nothing to "
            "touch when a single shared CTF head is used."
        )
    if cli.per_embodiment_discrete_specs:
        spec_dict = build_per_embodiment_discrete_specs(
            datasets=run_config.data.datasets,
            modality_configs=run_config.data.modality_configs,
            embodiment_id_mapping=EMBODIMENT_TAG_TO_PROJECTOR_INDEX,
            force_all_continuous=bool(getattr(cli, "ctf_force_all_continuous", False)),
        )
        m.per_embodiment_discrete_specs_dict = spec_dict
    else:
        m.per_embodiment_discrete_specs_dict = None

    if cli.training_stage == "stage2" and not cli.qformer_ckpt_path:
        _print(
            colored(
                "[FineAct] WARNING: training_stage=stage2 but --qformer-ckpt-path not provided. "
                "QFormer will be randomly initialized; only safe for ablation.",
                "yellow",
            )
        )


if __name__ == "__main__":
    if "LOG_LEVEL" not in os.environ:
        os.environ["LOG_LEVEL"] = "INFO"
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(level=getattr(logging, level))

    cli_config = tyro.cli(TrainConfigFineAct, description=__doc__)
    datasets, _ = _select_datasets_and_tag(cli_config)

    if cli_config.modality_config_path is not None:
        load_modality_config(cli_config.modality_config_path)

    base_model_path = _resolve_base_model(
        cli_config.base_model_path, revision=cli_config.model_revision
    )
    loaded_yaml_config = _load_yaml_config(base_model_path)
    loaded_ckpt_model_snapshot = (
        snapshot_model_config(loaded_yaml_config.model) if loaded_yaml_config is not None else None
    )

    # Standard assembly first (sets up datasets, base model fields, training overrides).
    run_config = assemble_run_config(
        AssemblyInputs(
            cli=cli_config,
            datasets=datasets,
            base_model_path=base_model_path,
            loaded_yaml_config=loaded_yaml_config,
            loaded_ckpt_model_snapshot=loaded_ckpt_model_snapshot,
        )
    )

    # Convert run_config.model to RLDXFineActConfig so MODEL_REGISTRY routes
    # to RLDXFineActPipeline.
    _convert_model_to_fineact(run_config)
    _apply_fineact_cli_overrides(cli_config, run_config)

    _print(colored(f"[FineAct] cli_config={cli_config!r}", "yellow"))
    run(run_config)
