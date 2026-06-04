# SPDX-License-Identifier: Apache-2.0
"""FineAct-aware launcher for the RLDX-1 inference server.

The standard ``rldx/eval/run_rldx_server.py`` only triggers registration of the
base ``RLDX-1`` model type with HuggingFace's ``AutoConfig`` / ``AutoModel``
registries (via ``rldx/__init__.py`` which imports ``rldx.model.core.rldx``).

Checkpoints saved by ``rldx/experiment/launch_train_FineAct.py`` (e.g. from
``run_scripts/train/benchmarks/finetune_rldx1_robocasa300_FineAct.sh``) carry::

    config.json: { "model_type": "RLDX-1-FineAct", "architectures": ["RLDXFineAct"] }

so loading them through the base launcher fails with::

    ValueError: The checkpoint you are trying to load has model type
    `RLDX-1-FineAct` but Transformers does not recognize this architecture.

This launcher imports ``rldx.model.core.rldx_FineAct`` BEFORE the server touches
``AutoConfig.from_pretrained``. That module's tail runs::

    AutoConfig.register("RLDX-1-FineAct", RLDXFineActConfig)
    AutoModel.register(RLDXFineActConfig, RLDXFineAct)

after which the existing server entry point ``run_rldx_server.main`` works
unchanged. All CLI flags from the base launcher are forwarded as-is.

────────────────────────────────────────────────────────────────────────────
Inference contract (Stage 2): the trained model is wrapped by
``RLDXFineActActionModel`` (see ``rldx/model/core/rldx_FineAct.py``).
At inference, ``RLDXFineAct.get_action`` (stage2 branch, line 736-744) calls
the action model with the standard cog-only backbone features, and the action
model's overridden ``get_action_with_features`` dispatches to
``_get_action_stage2`` which inserts the ``num_qformer_queries`` learnable
reasoning tokens between state and action on the SA stream::

    sa = torch.cat((state_features, reasoning_tokens, action_features), dim=1)

This layout is **identical** to the Stage-2 training forward
(``_forward_stage2``, line 198-201): ``[state | reasoning | action]``.
The frozen Stage-1 QFormer is NOT invoked at inference — it only served as
the alignment target during Stage-2 training.
────────────────────────────────────────────────────────────────────────────
"""

# ── 1) Trigger base RLDX-1 registration ─────────────────────────────────────
# ``import rldx`` runs ``rldx/__init__.py`` which in turn imports
# ``rldx.model.core.rldx`` and ``rldx.model.core.processing_rldx``, registering
# "RLDX-1" with AutoConfig/AutoModel and the RLDX processor with AutoProcessor.
import rldx  # noqa: F401

# ── 2) Trigger RLDX-1-FineAct registration ──────────────────────────────────
# This module's tail calls AutoConfig.register("RLDX-1-FineAct", ...) and
# AutoModel.register(RLDXFineActConfig, RLDXFineAct). Importing it for its
# side-effect makes FineAct checkpoints loadable via from_pretrained.
import rldx.model.core.rldx_FineAct  # noqa: F401

# ── 3) Delegate to the standard server entry point ──────────────────────────
from rldx.eval.run_rldx_server import ServerConfig, main
import tyro


if __name__ == "__main__":
    config = tyro.cli(ServerConfig)
    main(config)
