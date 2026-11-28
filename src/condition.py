"""The conditioning interface: a target embedding into DeFoG's `y` slot (#23).

`docs/defog_conditioning.md` records what the slot is. In short: `y` is
one flat vector per graph, its width is inferred from `data.y.size(1)`,
it enters at `mlp_in_y` and then modulates every node and edge in every
transformer layer through FiLM-style scale and shift. So a 256-d target
embedding fits structurally, and what remains is to decide what goes in.

Three things this module does, each because the upstream version does
something that will not survive our input.

**It standardises, with statistics from training-split targets only.**
The exported vectors carry a shared component worth half their length
(|mean| 10.68 against mean norm 20.02, measured 18 Nov 2026), and `y`
enters through a linear map -- so an uncentred condition spends most of
its dynamic range on a constant every target shares. Fitting the
statistics on the training fold is the same rule the activity oracle
follows: fitting them on everything leaks the held-out targets' scale
into the model that is supposed to generalise to them.

**It projects.** The slot normally holds a handful of structural
features plus the timestep, so 256 raw dimensions would dominate it and
there would be no knob between "the condition is 11% of the input" and
"the condition is almost all of it". `condition_dim` is that knob.

**It replaces the sentinel null with a learned vector.** DeFoG drops the
condition by setting every entry to -1 (`graph_discrete_flow_model.py`
:123-125, probability hard-coded at 0.1). For a standardised embedding
-1 is an ordinary value, so "all entries -1" is not distinguishable from
a real target and the model cannot learn a clean unconditional mode.
Here the null is an `nn.Parameter` the model learns, which is what
classifier-free guidance assumes.

**The projection starts at zero, and that is load-bearing.** With the
weight and bias both zero the condition is the zero vector for every
target at initialisation, so a fine-tune begins as an exact copy of the
pretrained unconditional model and has to learn to use the condition.
Gradients still reach the projection -- dL/dW is grad_out x input and
does not depend on W -- so this is a warm start rather than a dead unit.

**Do not also zero `mlp_in_y`'s condition columns.** The two together
are a dead fixed point and the run reports normal losses while learning
nothing: zeroed columns make the projection's gradient zero, and a zero
condition makes the columns' gradient zero, so neither ever moves.
Measured against the real `GraphTransformer` (verified in
`tests/test_defog_integration.py`), with both zeroed every relevant
gradient is exactly 0. The zero projection alone already gives the
exact-copy property, because zero times anything is zero -- so the
columns must keep their ordinary initialisation. An earlier draft of
`docs/defog_conditioning.md` prescribed zeroing them, which is the
mistake this paragraph exists to stop.

**Settings are constructor arguments, not a config file here.** The
training run is configured by DeFoG's own Hydra tree in the fork, and a
second config file in this repo that nothing in this repo reads would be
a record of nothing. The values belong in the fork's experiment config,
beside `n_epochs` and the model dims.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

# The dropped-condition rate. DeFoG hard-codes 0.1 and so does every
# classifier-free-guidance paper this follows; it is an argument here so
# a run can record it rather than inherit it invisibly.
DROPOUT = 0.1

# Dimensions whose training-fold standard deviation is below this are
# treated as constant and not scaled. At 1e-6 on standardised float32
# input this only catches genuinely dead dimensions.
STD_FLOOR = 1e-6


class ConditionError(RuntimeError):
    """The conditioning interface cannot be built or used as asked."""


def fit_standardiser(
    vectors: np.ndarray,
    folds: np.ndarray,
    *,
    fold: str = "train",
) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension mean and standard deviation over one fold's rows.

    `folds` is the `fold` column of `embeddings.parquet`, as strings,
    with an empty string or "none" for the genes the split never
    considered. Only rows equal to `fold` are used.

    **Not over every row.** Most of the 61,306 exported genes are not
    eligible targets, so statistics over all of them describe the
    feature-sparse tail rather than the targets being conditioned on --
    and including val and test rows would leak their scale into a model
    whose whole claim is zero-shot transfer.
    """
    if vectors.ndim != 2:
        raise ConditionError(
            f"vectors must be (n, dim), got {vectors.shape}"
        )
    if folds.shape[0] != vectors.shape[0]:
        raise ConditionError(
            f"{folds.shape[0]} fold labels for {vectors.shape[0]} vectors"
        )
    mask = np.asarray([str(f) == fold for f in folds], dtype=bool)
    chosen = int(mask.sum())
    if chosen < 2:
        raise ConditionError(
            f"only {chosen} row(s) are in fold {fold!r}, so a standard "
            "deviation over them is not a statistic. Check that the fold "
            "column holds the split's labels."
        )
    block = np.asarray(vectors[mask], dtype=np.float64)
    # **Checked explicitly, because NaN passes every comparison.**
    # `nan < STD_FLOOR` and `nan <= 0` are both False, so a single bad
    # dimension would survive the floor and the positivity check below
    # -- and `nn.Linear` sums across inputs, so one NaN dimension makes
    # the whole condition NaN for every target. `thesis.models.export`
    # refuses to write one and `frozen.check_table` to read one; this is
    # for arrays that reached here some other way.
    if not np.isfinite(block).all():
        bad = int((~np.isfinite(block)).any(axis=0).sum())
        raise ConditionError(
            f"{bad} of {block.shape[1]} dimension(s) have a non-finite value "
            f"in the {fold!r} fold. One such dimension makes every target's "
            "condition NaN, because the projection sums across inputs. Fix "
            "the export rather than masking it here."
        )
    mean = block.mean(axis=0)
    std = block.std(axis=0, ddof=1)
    dead = int((std < STD_FLOOR).sum())
    if dead == std.size:
        raise ConditionError(
            "every dimension is constant across the training fold, so the "
            "embeddings carry no per-target signal at all. That is a broken "
            "export, not a hard conditioning problem."
        )
    # Left at 1 rather than floored to STD_FLOOR: dividing a constant
    # dimension by 1e-6 turns rounding noise into a feature of scale 1e6.
    std = np.where(std < STD_FLOOR, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


class TargetCondition(nn.Module):
    """Standardise, project, and drop to a learned null.

    Output is `(batch, condition_dim)`, ready to be the leading columns
    of DeFoG's `data.y`. The module holds the standardiser as persistent
    buffers so the statistics travel with the checkpoint -- a sampling
    run that re-fitted them from whatever table was on disk would
    condition on a different scale than training did, and nothing
    downstream would say so.
    """

    def __init__(
        self,
        embedding_dim: int,
        condition_dim: int,
        *,
        mean: np.ndarray,
        std: np.ndarray,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        if embedding_dim < 1 or condition_dim < 1:
            raise ConditionError(
                f"dimensions must be positive, got embedding_dim="
                f"{embedding_dim}, condition_dim={condition_dim}"
            )
        if not 0.0 <= dropout < 1.0:
            raise ConditionError(
                f"dropout must be in [0, 1), got {dropout}. At 1.0 the "
                "condition is never seen and the run is unconditional "
                "while claiming otherwise."
            )
        # **Copied, not viewed.** `np.asarray` returns the same object for
        # float32 input, so the buffers would alias the caller's arrays:
        # two modules built from one `fit_standardiser` call shared
        # storage, and `load_state_dict` on either rewrote the other's
        # statistics and the caller's numpy array with it.
        mean = np.array(mean, dtype=np.float32, copy=True)
        std = np.array(std, dtype=np.float32, copy=True)
        for name, array in (("mean", mean), ("std", std)):
            if array.shape != (embedding_dim,):
                raise ConditionError(
                    f"{name} is {array.shape}, expected ({embedding_dim},). "
                    "The standardiser and the embeddings are from different "
                    "exports."
                )
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ConditionError(
                "mean or std has a non-finite entry, which makes every "
                "target's condition NaN. fit_standardiser refuses a "
                "non-finite export; this did not come from it."
            )
        if bool((std <= 0).any()):
            raise ConditionError(
                "std has a non-positive entry, which would divide by zero "
                "or flip a dimension's sign. fit_standardiser replaces dead "
                "dimensions with 1.0; this did not come from it."
            )

        self.embedding_dim = embedding_dim
        self.condition_dim = condition_dim
        self.dropout = float(dropout)

        self.register_buffer("mean", torch.from_numpy(mean), persistent=True)
        self.register_buffer("std", torch.from_numpy(std), persistent=True)

        self.project = nn.Linear(embedding_dim, condition_dim)
        self.null = nn.Parameter(torch.zeros(condition_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Zero, so a fine-tune starts as the unconditional model.

        See the module docstring: with the weight and bias at zero the
        condition is zero for every target, the pretrained generator is
        reproduced exactly, and `mlp_in_y`'s new columns need no
        surgery.
        """
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)
        nn.init.zeros_(self.null)

    def standardise(self, vectors: torch.Tensor) -> torch.Tensor:
        if vectors.dim() != 2 or vectors.size(1) != self.embedding_dim:
            raise ConditionError(
                f"vectors must be (batch, {self.embedding_dim}), got "
                f"{tuple(vectors.shape)}"
            )
        return (vectors - self.mean) / self.std

    def forward(
        self,
        vectors: torch.Tensor,
        *,
        drop: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The condition for each row, with dropped rows set to the null.

        `drop` is a bool mask of rows to replace with the learned null.
        Passing it explicitly is what makes sampling reproducible: left
        to `None` the module draws its own mask in training mode and
        drops nothing in eval mode, which is the behaviour training
        wants and the behaviour a sampler must not get by accident.
        """
        out = self.project(self.standardise(vectors))
        mask = self._mask(vectors, drop)
        if mask is None:
            return out
        if mask.shape != (vectors.size(0),):
            raise ConditionError(
                f"drop must be ({vectors.size(0)},), got {tuple(mask.shape)}"
            )
        return torch.where(mask.unsqueeze(1), self.null.expand_as(out), out)

    def _mask(
        self, vectors: torch.Tensor, drop: torch.Tensor | None
    ) -> torch.Tensor | None:
        if drop is not None:
            return drop.to(dtype=torch.bool, device=vectors.device)
        if not self.training or self.dropout == 0.0:
            # **Eval drops nothing.** Silently dropping 10% of a sampling
            # batch would make a conditional run quietly 10%
            # unconditional and the samples would still look fine.
            return None
        return (
            torch.rand(vectors.size(0), device=vectors.device) < self.dropout
        )

    def unconditional(self, batch_size: int) -> torch.Tensor:
        """The learned null for a whole batch, for the guidance pass.

        Materialised with `repeat` rather than returned as an `expand`
        view. A view of a `(condition_dim,)` parameter has every row
        sharing storage, so a caller writing into it in place -- which
        `torch.no_grad()` permits -- gets an overlapping-memory error
        part way through sampling, or silently changes every other row.
        `forward` has no such problem: `torch.where` already copies.
        """
        if batch_size < 1:
            raise ConditionError(f"batch_size must be positive, got {batch_size}")
        return self.null.unsqueeze(0).repeat(batch_size, 1)


def guidance(
    conditional: torch.Tensor,
    unconditional: torch.Tensor,
    weight: float,
    *,
    max_amplification: float = 1e3,
) -> torch.Tensor:
    """Classifier-free guidance in log space, on a rate matrix.

    `exp((1 - w) * log(uncond) + w * log(cond))`, which is DeFoG's own
    formulation -- with three corrections, each for a way the naive form
    produces a confidently wrong sample rather than an error.

    **Zeros are structural and stay zero.** DeFoG's
    `stabilize_rate_matrix` zeroes forbidden transitions on purpose, and
    `compute_step_probs` applies no clamp after guidance. Adding an
    epsilon inside the logs turns that zero into a divisor at any
    `w > 1`: with `eps = 1e-6` and `w = 2`, an entry that is 0
    unconditionally and 0.5 conditionally comes out at 250,001 -- a
    forbidden transition becoming the near-certain sample, at the
    `guidance_weight: 2.0` DeFoG ships. So the formula is applied only
    where both inputs are positive and everything else is zero, with no
    epsilon anywhere.

    **Negative inputs raise.** `log` of a negative is NaN, which
    propagates silently through the exponential and the sampler.

    **The amplification is bounded.** Where the unconditional rate is
    positive but very small the ratio is genuinely enormous, which is a
    property of the model rather than an artefact -- but with no
    downstream clamp it still decides the sample. The result is capped
    at `max_amplification` times the conditional rate, so guidance can
    sharpen a transition by three orders of magnitude and no more. Pass
    `max_amplification=float("inf")` for the unbounded form.

    **What this cannot check.** The guards below catch a caller passing
    the same tensor twice, which is not the upstream bug:
    `compute_graph_rate_matrix` samples through `multinomial`, so
    DeFoG's two calls on the same `G_1_pred`
    (graph_discrete_flow_model.py:699 against :716) return *different*
    tensors and neither `is` nor `torch.equal` would fire. That defect
    has to be fixed at its call site -- recompute the rate matrix from
    the unconditional prediction -- and no check inside this function
    can substitute for doing so.
    """
    if conditional.shape != unconditional.shape:
        raise ConditionError(
            f"shapes differ: {tuple(conditional.shape)} against "
            f"{tuple(unconditional.shape)}"
        )
    if weight < 0.0:
        raise ConditionError(
            f"guidance weight must be non-negative, got {weight}. A negative "
            "weight points away from the condition."
        )
    if max_amplification <= 0.0:
        raise ConditionError(
            f"max_amplification must be positive, got {max_amplification}"
        )
    for name, tensor in (
        ("conditional", conditional), ("unconditional", unconditional)
    ):
        if not bool(torch.isfinite(tensor).all()):
            raise ConditionError(
                f"{name} has a non-finite entry. Guidance on NaN or inf "
                "returns NaN and the sampler draws from it without "
                "complaining."
            )
        if bool((tensor < 0).any()):
            raise ConditionError(
                f"{name} has a negative entry ({float(tensor.min())}). These "
                "are rates or probabilities; log of a negative is NaN and it "
                "propagates silently through the sampler."
            )
    if conditional is unconditional:
        raise ConditionError(
            "conditional and unconditional are the same tensor, so this "
            "interpolation would return its input and the guidance weight "
            "would do nothing. Note this check cannot catch the upstream "
            "bug, which passes two separately sampled tensors -- see this "
            "function's docstring."
        )

    # Only where both are positive. Off that support the transition is
    # forbidden by one of the two models and guidance must not revive it.
    support = (conditional > 0) & (unconditional > 0)
    out = torch.zeros_like(conditional)
    if not bool(support.any()):
        return out

    log_c = torch.log(conditional[support])
    log_u = torch.log(unconditional[support])
    guided = torch.exp(log_u * (1.0 - weight) + log_c * weight)

    if max_amplification != float("inf"):
        guided = torch.minimum(
            guided, conditional[support] * max_amplification
        )
    out[support] = guided
    return out
