"""Does the denoiser use its condition at all? (thesis #189, P0.1)

Phase 2 reports a conditioning null (#27) and a fine-tune that did not
learn (#25), and neither is interpretable, because nothing has ever
measured whether the trained model's *output distribution* depends on
`y`. Every conditioning diagnostic the fine-tune could have logged was a
sentinel: `y_CE` is -1.000 throughout and `cond_mae` / `cond_val` are
-1.0 in every validation file, and `lambda_train: [5, 0]` weights the y
loss at zero -- correctly, since the condition is an input rather than a
prediction target, but it means no number in 29 h of GH200 touched it.

This is the phase-2 analogue of the shuffled-graph control (#67) that
makes the phase-1 null defensible: a permutation that destroys the
signal while holding everything else fixed.

## What it measures

For each validation batch, one noise draw and three forward passes:

    cond        the real condition for each graph's own target
    permuted    the conditions of the batch, deranged across targets
    null        the learned unconditional vector

and the training loss of each, reported as X_CE, E_CE and their weighted
sum. `delta = permuted - cond` is the quantity: it is the loss a model
pays for being told about the wrong target. A model that ignores `y`
pays nothing.

**The noise is drawn once and shared.** `apply_noise` samples `t` and
the corrupted graph independently of `y`, so the three passes differ in
the condition alone -- without this they would differ in the draw as
well, and at this dataset's variance that swamps the effect. This is the
same reason `sample_p_zs_given_zt` substitutes `y_t` in place rather
than re-noising for its unconditional pass.

**The permutation is over targets, not rows.** A batch holds several
pairs of one target (a molecule active against several targets is
several pairs), so permuting rows can hand a graph its own condition
back. The derangement is built over the distinct conditions present and
then mapped back to rows, so no row keeps its own.

**`extra_data` is recomputed per pass.** For a molecular dataset the
extra features are functions of `X_t`, `E_t` and `t` rather than of
`y_t`, so recomputing is nearly free insurance against that ceasing to
be true.

## What it cannot say

A zero delta says the model's prediction does not depend on its
condition. It does not say why -- an uninformative condition and a
model that ignores an informative one give the same zero. #177 and
#179 bound that from the other side: the condition reached the denoiser
with its width intact (participation ratio 8.7 of 32), so a zero here
cannot be blamed on the projection.

A non-zero delta is not a guarantee of useful conditioning either. It
establishes that `y` reaches the output distribution, which is the
precondition #27's null is currently missing.

## No gradients, no optimiser, no checkpoint written

It is an evaluation: `torch.no_grad()`, `model.eval()`, and nothing in
this file selects a hyperparameter, a checkpoint or an arm.
"""

from __future__ import annotations

import json
import os

import torch

# `utils` is DeFoG's and is imported inside `run`, not here, so this
# module stays importable from the thesis repository's own interpreter.
# That is what makes the permutation below testable:
# `tests/test_condition_ablation.py` exercises `_permute_rows` on real
# tensors, and a top-level DeFoG import would reduce the test to reading
# the file. Same reasoning as `conditioning.py`'s, recorded in
# `tests/test_fork_condition.py`.


#: Seeded apart from the run's own seed so that re-running the ablation
#: cannot change a training result by consuming draws from the same
#: stream, and so that two ablations of two checkpoints see the same
#: noise.
NOISE_SEED = 20261224


def _derange(values, generator):
    """A permutation of `range(len(values))` with no fixed point.

    `values` are the keys the permutation must move -- distinct target
    conditions here. Raises when a derangement cannot exist, which is
    the one-target batch: with a single condition present there is
    nothing to permute it with, and silently returning the identity
    would report a zero delta that means "not measured".
    """
    n = len(values)
    if n < 2:
        raise ValueError(
            "a batch carrying %d distinct condition(s) cannot be deranged; "
            "the delta would be identically zero for the wrong reason." % n
        )
    while True:
        order = torch.randperm(n, generator=generator).tolist()
        if all(index != position for position, index in enumerate(order)):
            return order


def _permute_rows(y, generator):
    """`y` with every row carrying another target's condition.

    Rows sharing a condition move together, so a graph cannot be handed
    its own target back through a duplicate row.
    """
    keys = [tuple(round(float(value), 6) for value in row) for row in y]
    distinct = []
    index_of = {}
    for key in keys:
        if key not in index_of:
            index_of[key] = len(distinct)
            distinct.append(key)
    order = _derange(distinct, generator)
    source = torch.empty(y.size(0), dtype=torch.long)
    first_row = {}
    for position, key in enumerate(keys):
        first_row.setdefault(key, position)
    for position, key in enumerate(keys):
        source[position] = first_row[distinct[order[index_of[key]]]]
    return y[source.to(y.device)]


def _losses(model, noisy_data, node_mask, X, E, y_t):
    """X_CE, E_CE and the weighted sum for one condition."""
    noisy = dict(noisy_data)
    noisy["y_t"] = y_t
    extra_data = model.compute_extra_data(noisy)
    pred = model.forward(noisy, extra_data, node_mask)

    true_X = X.reshape(-1, X.size(-1))
    true_E = E.reshape(-1, E.size(-1))
    pred_X = pred.X.reshape(-1, pred.X.size(-1))
    pred_E = pred.E.reshape(-1, pred.E.size(-1))

    # The masked rows, exactly as `TrainLossDiscrete` selects them: a
    # padded node and a padded pair carry an all-zero target.
    keep_X = (true_X != 0.0).any(dim=-1)
    keep_E = (true_E != 0.0).any(dim=-1)

    loss_X = torch.nn.functional.cross_entropy(
        pred_X[keep_X], torch.argmax(true_X[keep_X], dim=-1), reduction="mean"
    )
    loss_E = torch.nn.functional.cross_entropy(
        pred_E[keep_E], torch.argmax(true_E[keep_E], dim=-1), reduction="mean"
    )
    lambda_E = float(model.cfg.model.lambda_train[0])
    return (
        float(loss_X.item()),
        float(loss_E.item()),
        float(loss_X.item() + lambda_E * loss_E.item()),
        int(keep_X.sum().item()),
        int(keep_E.sum().item()),
    )


def _condition_spread(model, y_cond, y_permuted):
    """How far apart the three conditions actually are at the input.

    **Without this a zero delta has two readings and the record cannot
    tell them apart.** `TargetCondition.reset_parameters` starts
    `project.weight`, `project.bias` and `null` at exactly zero, which
    is what gives the fine-tune its exact-copy warm start -- so a
    projection that barely trained maps every target to nearly the same
    vector, and `y_cond`, `y_permuted` and `y_null` are then all but
    identical. The denoiser would pay nothing for the permutation while
    using its condition perfectly well, because there was no
    permutation to speak of. Given #25 -- `E_CE` 0.170 -> 0.169 over 35
    epochs -- that is not a remote possibility.

    #179 measured the projection's weight norm for both checkpoints
    (1.258 at epoch 4, 2.103 at epoch 34) and found the condition
    reached the denoiser with its width intact. This is the same
    quantity, recorded beside the delta it qualifies rather than in
    another run's record.
    """
    return {
        "cond_vs_permuted": float(
            (y_cond - y_permuted).norm(dim=1).mean().item()
        ),
        "cond_vs_null": float(
            (y_cond - model.target_condition.null.unsqueeze(0))
            .norm(dim=1)
            .mean()
            .item()
        ),
        "cond_norm": float(y_cond.norm(dim=1).mean().item()),
        "projection_weight_norm": float(
            model.target_condition.project.weight.norm().item()
        ),
        "null_norm": float(model.target_condition.null.norm().item()),
    }


def run(model, datamodule, cfg, fold="val", max_batches=None, write_every=25):
    """Measure the loss under the real, permuted and null condition.

    Writes `condition_ablation.json` in the Hydra run directory and
    returns the same dictionary.

    **The record is written as it goes, not once at the end.** A job
    killed on the wall after measuring three hundred batches would
    otherwise leave nothing, and the launcher would report that the
    measurement did not complete -- which is the lesson
    `defog_sample.sbatch` records about writing `samples.csv` once at
    the end of a sampling pass. `write_every` counts batches; the final
    write happens regardless, so the file always ends complete and
    `complete: true` says which it is.
    """
    if not getattr(cfg.general, "target_conditioning", False):
        raise ValueError(
            "condition_ablation is only defined on the target-conditioned "
            "path: there is no projected condition to permute otherwise."
        )
    if model.target_condition is None:
        raise ValueError(
            "the model has no TargetCondition module, so the checkpoint is "
            "not a conditioned one and nothing can be ablated."
        )

    import utils  # DeFoG's; see the note at the top of this file.

    loader = {
        "val": datamodule.val_dataloader,
        "test": datamodule.test_dataloader,
        "train": datamodule.train_dataloader,
    }[fold]()

    device = next(model.parameters()).device
    model.eval()

    generator = torch.Generator().manual_seed(NOISE_SEED)
    torch.manual_seed(NOISE_SEED)

    arms = ("cond", "permuted", "null")
    per_batch = []
    batches = 0
    # `no_edges` is dropped entirely, as `training_step` drops it;
    # `one_target_null_only` is measured, on its null arm alone.
    skipped = {"no_edges": 0, "one_target_null_only": 0}

    # Filled from the first batch that has a permutation to measure; the
    # closure below reads it at call time, so a write before that point
    # records `null` for it rather than a stale value.
    spread = None

    def write(complete):
        return _write(
            cfg, fold, per_batch, skipped, spread, complete=complete
        )

    with torch.no_grad():
        for index, data in enumerate(loader):
            if max_batches is not None and batches >= max_batches:
                break
            if data.edge_index.numel() == 0:
                skipped["no_edges"] += 1
                continue
            data = data.to(device)

            # **The permutation is applied to the raw embeddings, before
            # the projection.** Projecting first would work -- it is a
            # per-row affine map -- but the derangement's keys are then
            # 32-d images of the condition rather than the condition
            # itself, and two targets whose images happen to collide
            # would be treated as one. The raw vectors come straight
            # from the frozen table and are distinct by construction.
            #
            # **A batch with one distinct target keeps its null arm.**
            # The permutation is undefined there, but `null - cond`
            # needs no permutation, and dropping the batch whole is not
            # neutral: the pairs table is sorted by `node_id` and PyG's
            # loader does not shuffle val or test, so rows are
            # target-contiguous and the batches that hold one target are
            # exactly those of the *highest* pair-count targets -- the
            # ones the generator saw most of. Those are the last rows
            # that should leave the sample. `permuted` is omitted from
            # such a row rather than set to the conditional value, so
            # the paired statistics below count what was measured.
            try:
                y_raw_permuted = _permute_rows(data.y, generator)
            except ValueError:
                y_raw_permuted = None
                skipped["one_target_null_only"] += 1

            # `model.target_condition(...)` rather than `.project(...)`:
            # the module standardises before projecting, and `project`
            # alone would feed it unstandardised vectors -- the same
            # mistake in the other direction from #103's dtype defect.
            # Called in eval mode, so the 10% dropout drops nothing;
            # a random tenth of rows replaced by the null would mix the
            # arms being compared.
            y_cond = model.target_condition(data.y.float())
            y_permuted = (
                None
                if y_raw_permuted is None
                else model.target_condition(y_raw_permuted.float())
            )
            y_null = model.target_condition.unconditional(y_cond.size(0))
            y_null = y_null.to(device)

            # Recorded from the first batch that has a permutation to
            # measure, so a zero delta can be read against how far apart
            # the conditions were in the first place.
            if spread is None and y_permuted is not None:
                spread = _condition_spread(model, y_cond, y_permuted)

            dense_data, node_mask = utils.to_dense(
                data.x, data.edge_index, data.edge_attr, data.batch
            )
            dense_data = dense_data.mask(node_mask)
            X, E = dense_data.X, dense_data.E

            # **One draw for the three passes.** `y` is passed only so
            # the PlaceHolder has the right batch shape; `y_t` is
            # replaced per arm below.
            noisy_data = model.apply_noise(X, E, y_cond, node_mask)

            row = {"batch": index, "graphs": int(X.size(0))}
            for arm, y_t in zip(arms, (y_cond, y_permuted, y_null)):
                if y_t is None:
                    continue
                x_ce, e_ce, total, n_x, n_e = _losses(
                    model, noisy_data, node_mask, X, E, y_t
                )
                row[arm] = {"X_CE": x_ce, "E_CE": e_ce, "total": total}
                row["nodes"], row["pairs"] = n_x, n_e
            per_batch.append(row)
            batches += 1

            if write_every and batches % write_every == 0:
                write(complete=False)

    if batches == 0:
        raise RuntimeError(
            "no batch was measurable: %s. Nothing is reported rather than "
            "a mean over zero batches." % skipped
        )

    record = write(complete=True)

    print("=== condition ablation (#189 P0.1), %s fold, %d batches" % (fold, batches))
    for arm in arms:
        values = record["mean"].get(arm)
        if values is None:
            continue
        print(
            "    %-9s X_CE %.4f  E_CE %.4f  total %.4f  (%d batches)"
            % (
                arm,
                values["X_CE"],
                values["E_CE"],
                values["total"],
                values["batches"],
            )
        )
    for name, stat in record["paired_delta"].items():
        if not name.endswith("/total"):
            continue
        print(
            "    delta %-18s %+.5f +/- %.5f (sem) over %d batches, %d positive"
            % (name, stat["mean"], stat["sem"], stat["batches"], stat["won"])
        )
    print("    condition spread:", record["condition_spread"])
    print("    written to", record["path"])
    return record


def _write(cfg, fold, per_batch, skipped, spread, *, complete):
    """The record as it stands, written to the Hydra run directory.

    Called during the loop as well as at the end, so a wall kill leaves
    the batches already measured. `complete` says which it is.
    """
    arms = ("cond", "permuted", "null")
    means = {}
    for arm in arms:
        rows = [row[arm] for row in per_batch if arm in row]
        if not rows:
            continue
        means[arm] = {
            key: sum(row[key] for row in rows) / len(rows)
            for key in ("X_CE", "E_CE", "total")
        }
        # **The denominator is this arm's own batch count.** `permuted`
        # is absent from a one-target batch, so dividing all three by
        # the same count would scale that arm down and manufacture a
        # delta out of the bookkeeping.
        means[arm]["batches"] = len(rows)

    # Paired over batches, which is what the shared noise draw buys: the
    # spread of the difference is far below the spread of either arm.
    # Only batches where both arms were measured enter a pair.
    paired = {}
    for comparison in ("permuted", "null"):
        for key in ("X_CE", "E_CE", "total"):
            diffs = [
                row[comparison][key] - row["cond"][key]
                for row in per_batch
                if comparison in row and "cond" in row
            ]
            if not diffs:
                continue
            count = len(diffs)
            mean = sum(diffs) / count
            if count > 1:
                variance = sum((value - mean) ** 2 for value in diffs) / (count - 1)
                std = variance ** 0.5
            else:
                std = 0.0
            paired["%s/%s" % (comparison, key)] = {
                "mean": mean,
                # **Both, because the two answer different questions and
                # the launcher prints one of them.** `std` is the spread
                # of the per-batch differences; `sem` is the uncertainty
                # on their mean, which is what decides whether a delta
                # is distinguishable from zero. Reporting `std` as
                # though it were `sem` overstates the uncertainty by
                # sqrt(n) -- at 400 batches, a factor of 20 -- which
                # would read a real effect as the null this measurement
                # exists to avoid declaring falsely.
                "std": std,
                "sem": std / (count ** 0.5) if count > 1 else 0.0,
                "won": sum(1 for value in diffs if value > 0),
                "batches": count,
            }

    record = {
        "issue": 189,
        "what": "loss under the real, permuted and null condition, on one "
                "shared noise draw per batch",
        "complete": bool(complete),
        "run": str(cfg.general.name),
        "checkpoint": str(cfg.general.test_only),
        "fold": fold,
        "noise_seed": NOISE_SEED,
        "condition_dim": int(cfg.general.condition_dim),
        "lambda_E": float(cfg.model.lambda_train[0]),
        "batches": len(per_batch),
        "skipped": skipped,
        "condition_spread": spread,
        "mean": means,
        "paired_delta": paired,
        "per_batch": per_batch,
    }

    path = os.path.join(os.getcwd(), "condition_ablation.json")
    # Written beside and moved into place: a wall kill during the write
    # itself would otherwise leave a truncated JSON file, which is worse
    # than a stale complete one because nothing downstream can parse it.
    temporary = path + ".partial"
    with open(temporary, "w") as handle:
        json.dump(record, handle, indent=2)
    os.replace(temporary, path)
    record["path"] = path
    return record
