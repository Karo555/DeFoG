"""The thesis project's conditioning interface, adapted to DeFoG (#103).

`src/condition.py` beside this file is a **byte-identical copy** of
`src/thesis/generate/condition.py` in the thesis repository, which is
where it is developed and tested (`tests/test_condition.py`,
`tests/test_defog_integration.py`). It is copied rather than imported
because the two sides cannot share an interpreter: this fork runs
Python 3.9 with torch 2.4, the thesis repo runs 3.14 with torch 2.15
(`docs/defog_environment.md`). `tests/test_fork_condition.py` over
there asserts the two files are equal byte for byte, so the copy cannot
drift unnoticed.

Source commit of the copy: recorded in the thesis repo's submodule
pointer, which names this fork's commit, and in the run's experiment
config. Do not edit `src/condition.py` here -- edit it there and copy.

This file is the part that may differ between the two: the glue that
knows about DeFoG's `cfg`, its `dataset_infos` and its `y` slot.

## What the model is expected to call

- `from_infos(dataset_infos, cfg)` once, in `__init__`, to build the
  `TargetCondition`. Returns `None` for an unconditional run.
- `training_condition(module, y, generator=None)` in `training_step`,
  in place of DeFoG's sentinel.
- `module.unconditional(batch_size)` for the guidance pass.
- `guided_rate_matrix(...)` for the interpolation, which fixes the
  released no-op.

## Why the statistics come from `dataset_infos`

The standardiser is fitted on **training-fold targets only** and has to
travel with the checkpoint, so it cannot be refitted at sampling time
from whatever table is on disk. The dataset that supplies the
conditioning vectors is therefore also what supplies their statistics;
the thesis-side dataset builder puts them there. `from_infos` refuses a
conditional run whose infos carry no statistics rather than inventing
them, because a condition standardised against the wrong fold is a
silent leak of val and test scale.
"""

import numpy as np
import torch

from condition import ConditionError, TargetCondition


# What `dataset_infos` must carry for a conditional run. The dataset
# builder on the thesis side writes these; see issue #102.
REQUIRED_INFOS = ("condition_mean", "condition_std", "condition_embedding_dim")


def from_infos(dataset_infos, cfg):
    """Build the `TargetCondition` for this run, or `None` if unconditional.

    Reads `cfg.general.conditional`, `cfg.general.condition_dim` and
    `cfg.general.condition_dropout`, and the standardiser from
    `dataset_infos`.
    """
    if not cfg.general.conditional:
        return None

    missing = [name for name in REQUIRED_INFOS if getattr(dataset_infos, name, None) is None]
    if missing:
        raise ConditionError(
            "this is a conditional run but dataset_infos carries no %s. The "
            "standardiser is fitted on training-fold targets by the dataset "
            "builder and travels with the checkpoint; refitting it here "
            "would put val and test scale into the model. Build the dataset "
            "with the conditioning table." % ", ".join(missing)
        )

    mean = np.asarray(dataset_infos.condition_mean, dtype=np.float32)
    std = np.asarray(dataset_infos.condition_std, dtype=np.float32)
    return TargetCondition(
        embedding_dim=int(dataset_infos.condition_embedding_dim),
        condition_dim=int(cfg.general.condition_dim),
        mean=mean,
        std=std,
        dropout=float(cfg.general.condition_dropout),
    )


def training_condition(module, y, generator=None):
    """The projected condition for a training batch, with dropout.

    Replaces DeFoG's `data.y = torch.ones_like(data.y) * -1`, which sets
    the sentinel the released code uses to mean "unconditional". For a
    standardised embedding -1 is an ordinary value, so that sentinel is
    indistinguishable from a real target and the model cannot learn a
    clean unconditional mode. Here the dropped rows get the module's
    learned null instead.

    **Per row, not per batch.** DeFoG drops the condition for the whole
    batch with probability 0.1 (`torch.rand(1) < 0.1`). With a batch of
    graphs that each have their own target, that wastes the signal: one
    draw decides 256 graphs, so the effective number of dropout samples
    is the number of steps rather than the number of graphs. The rate is
    the same; what changes is that it is drawn per graph.

    `generator` is accepted so a run can make the draw reproducible.
    """
    if module is None:
        raise ConditionError(
            "training_condition was called with no TargetCondition, so this "
            "run is unconditional and nothing should be setting a condition."
        )
    if y.dim() != 2:
        raise ConditionError(
            "y must be (batch, embedding_dim), got %s" % (tuple(y.shape),)
        )
    drop = None
    if module.training and module.dropout > 0.0:
        draw = torch.rand(y.size(0), device=y.device, generator=generator)
        drop = draw < module.dropout
    return module(y.float(), drop=drop)


def guided_rate_matrix(conditional, unconditional, weight, max_amplification=1e3):
    """Classifier-free guidance on a rate matrix.

    Thin pass-through to `condition.guidance`, kept here so the model
    file has one import. The released interpolation in
    `graph_discrete_flow_model.py` is a no-op because both rate matrices
    are computed from the *conditional* prediction; see
    `docs/defog_conditioning.md`. Fixing the call site is what makes
    this function do anything -- it cannot detect the defect itself,
    because the two calls return separately sampled tensors.
    """
    from condition import guidance

    return guidance(
        conditional,
        unconditional,
        weight,
        max_amplification=max_amplification,
    )
