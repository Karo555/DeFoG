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

# The guidance cap, named once (#139). It bounds how far guidance may
# push a transition above its conditional rate, and it is load-bearing
# exactly where guidance is being swept: where the unconditional rate is
# positive but very small the ratio is genuinely enormous, and with no
# clamp it decides the sample. The thesis path reads it from
# `general.guidance_max_amplification` so a run records it; this stays
# the default for an upstream conditional dataset, whose config has no
# such key.
DEFAULT_MAX_AMPLIFICATION = 1e3


def from_infos(dataset_infos, cfg):
    """The `TargetCondition` for this run, or `None` for every other kind.

    Reads `cfg.general.conditional`, `cfg.general.target_conditioning`,
    `cfg.general.condition_dim` and `cfg.general.condition_dropout`, and
    the standardiser from `dataset_infos`.

    **`None` is not only the unconditional case.** DeFoG's own
    conditional datasets -- QM9 on `mu`/`homo`, TLS on its class label
    -- put a handful of scalars in `y` and use the sentinel null, and
    they must go on working: #24's smoke test is a QM9 run. So the
    target-conditioning path is selected by `target_conditioning`,
    which only the thesis dataset's experiment sets, and everything
    else takes the upstream path unchanged.

    An earlier version keyed on `conditional` alone and raised for
    QM9 and TLS, which stopped them constructing at all.
    """
    if not cfg.general.conditional:
        return None
    if not getattr(cfg.general, "target_conditioning", False):
        # An upstream conditional run: `y` is whatever its dataset puts
        # there and the sentinel is its null. Nothing here applies.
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

    embedding_dim = int(dataset_infos.condition_embedding_dim)
    condition_dim = int(cfg.general.condition_dim)

    # **The `y` slot is sized for the projection, not for the raw
    # embedding.** `input_dims["y"]` decides `mlp_in_y`'s width
    # (`transformer_model.py:281-282`), and what reaches it is
    # `TargetCondition`'s output: condition_dim columns, then the
    # structural extras, then the timestep. A dataset that declared the
    # slot as embedding_dim + extras would build a layer wide enough to
    # accept the batch and read the condition in the wrong columns, and
    # the run would train.
    slot = int(dataset_infos.input_dims["y"])
    if slot < condition_dim:
        raise ConditionError(
            "dataset_infos.input_dims['y'] is %d, narrower than "
            "condition_dim=%d. The slot has to hold the projected "
            "condition and the structural extras." % (slot, condition_dim)
        )
    # **Only when the projection is narrower than the embedding.** With
    # `condition_dim >= embedding_dim` a correctly sized slot is already
    # at least `embedding_dim` wide, so the old `embedding_dim !=
    # condition_dim` form rejected it -- a false positive that grows as
    # condition_dim approaches the embedding's width. The mis-sizing
    # this catches can only look like this when the slot is meant to be
    # the narrower of the two.
    if condition_dim < embedding_dim and slot >= embedding_dim:
        raise ConditionError(
            "dataset_infos.input_dims['y'] is %d, which is at least the raw "
            "embedding width (%d) while condition_dim is %d. The dataset "
            "sized the y slot for the embedding rather than for the "
            "projection. It must be condition_dim plus the structural extra "
            "features." % (slot, embedding_dim, condition_dim)
        )

    mean = np.asarray(dataset_infos.condition_mean, dtype=np.float32)
    std = np.asarray(dataset_infos.condition_std, dtype=np.float32)
    return TargetCondition(
        embedding_dim=embedding_dim,
        condition_dim=condition_dim,
        mean=mean,
        std=std,
        dropout=float(cfg.general.condition_dropout),
    )


# The one parameter whose shape changes when a condition is added, and
# the layer the condition enters through.
Y_INPUT_WEIGHT = "model.mlp_in_y.0.weight"
Y_INPUT_BIAS = "model.mlp_in_y.0.bias"

# Parameters that a pretrained unconditional checkpoint cannot have.
NEW_PREFIX = "target_condition."

#: Buffers that describe the *dataset*, not the model, and must never be
#: taken from someone else's checkpoint.
#:
#: `molecular_metrics.py` registers four: `n_target_dist` (the node-count
#: histogram), `valency_target_dist`, `node_target_dist` (atom-type
#: distribution) and `edge_target_dist` (bond-type distribution). They
#: are the references the sampling metrics score generated molecules
#: against, so CLAUDE.md's rule that novelty is measured against the
#: generator's own fine-tuning set applies to all of them.
#:
#: **Two of the four would load silently, and matching the vocabulary is
#: what makes that possible.** Against DeFoG's ZINC checkpoint (job
#: 27495335):
#:
#:     n_target_dist        ZINC  39  ours  101   shapes differ -> raised
#:     valency_target_dist  ZINC 112  ours  298   shapes differ -> raised
#:     node_target_dist     ZINC   9  ours    9   same -> silent
#:     edge_target_dist     ZINC   4  ours    4   same -> silent
#:
#: The first two are `max_n_nodes + 1` and `3 * max_n_nodes - 2`
#: (`abstract_dataset.valency_count`), so they are derivable rather than
#: merely observed -- and ZINC's 112 pins its own maximum at 38 heavy
#: atoms, independently of its config. The job above read 466 and 1393,
#: measured when this dataset still reached 465 atoms; `MAX_ATOMS` caps
#: it at 100 now, so they are 101 and 298, and still differ from ZINC's,
#: which is what keeps them loud. The last two have identical shapes
#: precisely
#: because `ATOM_TYPES` was fixed to ZINC's nine and both datasets
#: kekulise to four edge classes -- so the better the vocabulary match,
#: the quieter the corruption. Every metric afterwards would compare our
#: generated molecules against ZINC's distributions.
#:
#: Dropped wholesale rather than per-name: anything under this prefix is
#: a metric's view of its training data, and a future buffer added there
#: should be excluded by default rather than discovered by a shape clash.
DATASET_STATISTIC_PREFIX = "sampling_metrics."


def load_pretrained_weights(model, path, condition_dim, map_location="cpu"):
    """Start a conditional fine-tune from an unconditional checkpoint.

    DeFoG's `general.resume` goes to `trainer.fit(ckpt_path=...)`, which
    restores the optimiser and the epoch counter as well: that is
    resuming an interrupted run of the *same* model, which is what the
    chained job needs. It is not fine-tuning. This is the other path --
    weights only, fresh optimiser, epoch 0 -- and DeFoG documents
    neither it nor the shape problem below.

    **`mlp_in_y` is wider here than in the checkpoint.** The condition
    occupies the leading columns of the `y` slot
    (`transformer_model.py:336-339`: the slot, then the timestep
    embedding), so an unconditional checkpoint's first `y` layer is
    missing exactly `condition_dim` input columns. The pretrained
    columns are copied into the trailing block and the condition's
    columns keep the fresh initialisation.

    **The condition's columns are not zeroed, deliberately.**
    `TargetCondition`'s projection already starts at zero, which makes
    the fine-tune begin as an exact copy of the pretrained model.
    Zeroing these columns as well is a dead fixed point: the projection's
    gradient is zero because the columns are zero, and the columns'
    gradient is zero because the condition is zero, so neither ever
    moves and the run reports ordinary losses while learning nothing.
    An early draft of `docs/defog_conditioning.md` prescribed exactly
    that.

    Everything else must match. A missing key that is not the new
    module, or any unexpected key, means the checkpoint is a different
    architecture and the load is refused rather than completed in part.
    """
    blob = torch.load(path, map_location=map_location)
    state = blob.get("state_dict", blob)
    if not isinstance(state, dict) or not state:
        raise ConditionError(
            "%s holds no state_dict, so it is not a checkpoint this can "
            "start from." % (path,)
        )

    target = model.state_dict()
    state = dict(state)

    # The dataset's own statistics stay this dataset's. See
    # DATASET_STATISTIC_PREFIX: two of the four would otherwise load
    # without a murmur.
    statistics = sorted(
        name for name in state if name.startswith(DATASET_STATISTIC_PREFIX)
    )
    for name in statistics:
        del state[name]

    if Y_INPUT_WEIGHT in state and Y_INPUT_WEIGHT in target:
        state[Y_INPUT_WEIGHT] = _widen_y_input(
            state[Y_INPUT_WEIGHT], target[Y_INPUT_WEIGHT], condition_dim
        )

    missing, unexpected = model.load_state_dict(state, strict=False)

    unexpected = list(unexpected)
    if unexpected:
        raise ConditionError(
            "the checkpoint carries %d parameter(s) this model does not "
            "have, so it is a different architecture: %s"
            % (len(unexpected), sorted(unexpected)[:6])
        )
    stray = [
        name for name in missing
        if not name.startswith(NEW_PREFIX)
        and not name.startswith(DATASET_STATISTIC_PREFIX)
    ]
    if stray:
        raise ConditionError(
            "%d parameter(s) of this model are absent from the checkpoint "
            "and are not the conditioning module, so they would train from "
            "scratch beside pretrained weights: %s"
            % (len(stray), sorted(stray)[:6])
        )
    if len(missing) == len(target):
        raise ConditionError(
            "no parameter of this model was found in %s; nothing was "
            "loaded." % (path,)
        )
    return sorted(missing)


def _widen_y_input(pretrained, current, condition_dim):
    """The checkpoint's `mlp_in_y` weight, widened by `condition_dim`.

    Returns `pretrained` unchanged when the widths already agree, which
    is the case when resuming a conditional run rather than starting
    one.
    """
    if pretrained.shape == current.shape:
        return pretrained
    if pretrained.dim() != 2 or current.dim() != 2:
        raise ConditionError(
            "%s is not a matrix in one of the two models: %s against %s"
            % (Y_INPUT_WEIGHT, tuple(pretrained.shape), tuple(current.shape))
        )
    if pretrained.shape[0] != current.shape[0]:
        raise ConditionError(
            "%s has %d output(s) in the checkpoint and %d here, so the "
            "hidden width differs and this is not the same model."
            % (Y_INPUT_WEIGHT, pretrained.shape[0], current.shape[0])
        )
    expected = pretrained.shape[1] + condition_dim
    if current.shape[1] != expected:
        raise ConditionError(
            "%s has %d input columns in the checkpoint and %d here; adding a "
            "condition of %d should give %d. The y slot does not differ by "
            "the condition alone, so which columns are the pretrained ones "
            "cannot be established."
            % (
                Y_INPUT_WEIGHT,
                pretrained.shape[1],
                current.shape[1],
                condition_dim,
                expected,
            )
        )
    widened = current.detach().clone()
    widened[:, condition_dim:] = pretrained
    return widened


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


def guided_rate_matrix(
    conditional, unconditional, weight,
    max_amplification=DEFAULT_MAX_AMPLIFICATION,
):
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
