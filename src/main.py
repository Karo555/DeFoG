import os
import pathlib
import warnings

# `import graph_tool` was here, before `import torch`, because graph-tool
# has to be imported first or its Boost symbols clash with torch's.
#
# It is removed because graph-tool is conda-only with no PyPI wheel, and
# nothing on the molecular path uses it: it is reached only through
# `src/analysis/spectre_utils.py`, which `main()` imports inside the
# branch for the sbm / comm20 / planar / tree datasets below. The
# molecular branch does not.
#
# **Consequence: the synthetic-graph datasets no longer run here.** If
# they are ever wanted, restore this line and install graph-tool,
# pyemd and PyGSP -- which means conda. See
# docs/defog_environment.md in the thesis repo.
import torch

torch.cuda.empty_cache()
import hydra
from omegaconf import DictConfig
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.utilities.warnings import PossibleUserWarning

from src import utils
from metrics.abstract_metrics import TrainAbstractMetricsDiscrete
from graph_discrete_flow_model import GraphDiscreteFlowModel
from models.extra_features import DummyExtraFeatures, ExtraFeatures
import conditioning
import condition_ablation


warnings.filterwarnings("ignore", category=PossibleUserWarning)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    pl.seed_everything(cfg.train.seed)
    dataset_config = cfg["dataset"]

    if dataset_config["name"] in [
        "sbm",
        "comm20",
        "planar",
        "tree",
    ]:
        from analysis.visualization import NonMolecularVisualization
        from datasets.spectre_dataset import (
            SpectreGraphDataModule,
            SpectreDatasetInfos,
        )
        from analysis.spectre_utils import (
            PlanarSamplingMetrics,
            SBMSamplingMetrics,
            Comm20SamplingMetrics,
            TreeSamplingMetrics,
        )

        datamodule = SpectreGraphDataModule(cfg)
        if dataset_config["name"] == "sbm":
            sampling_metrics = SBMSamplingMetrics(datamodule)
        elif dataset_config["name"] == "comm20":
            sampling_metrics = Comm20SamplingMetrics(datamodule)
        elif dataset_config["name"] == "planar":
            sampling_metrics = PlanarSamplingMetrics(datamodule)
        elif dataset_config["name"] == "tree":
            sampling_metrics = TreeSamplingMetrics(datamodule)
        else:
            raise NotImplementedError(
                f"Dataset {dataset_config['name']} not implemented"
            )

        dataset_infos = SpectreDatasetInfos(datamodule, dataset_config)

        train_metrics = TrainAbstractMetricsDiscrete()
        visualization_tools = NonMolecularVisualization(dataset_name=cfg.dataset.name)

        extra_features = ExtraFeatures(
            cfg.model.extra_features,
            cfg.model.rrwp_steps,
            dataset_info=dataset_infos,
        )
        domain_features = DummyExtraFeatures()

        dataset_infos.compute_input_output_dims(
            datamodule=datamodule,
            extra_features=extra_features,
            domain_features=domain_features,
        )


    elif dataset_config["name"] in [
        "qm9", "guacamol", "moses", "zinc", "thesis_targets"
    ]:
        from metrics.molecular_metrics import (
            TrainMolecularMetrics,
            SamplingMolecularMetrics,
        )
        from metrics.molecular_metrics_discrete import TrainMolecularMetricsDiscrete
        from models.extra_features_molecular import ExtraMolecularFeatures
        from analysis.visualization import MolecularVisualization

        if "qm9" in dataset_config["name"]:
            from datasets import qm9_dataset

            datamodule = qm9_dataset.QM9DataModule(cfg)
            dataset_infos = qm9_dataset.QM9infos(datamodule=datamodule, cfg=cfg)
            dataset_smiles = qm9_dataset.get_smiles(
                cfg=cfg,
                datamodule=datamodule,
                dataset_infos=dataset_infos,
                evaluate_datasets=False,
            )
        elif dataset_config["name"] == "guacamol":
            from datasets import guacamol_dataset

            datamodule = guacamol_dataset.GuacamolDataModule(cfg)
            dataset_infos = guacamol_dataset.Guacamolinfos(datamodule, cfg)
            dataset_smiles = guacamol_dataset.get_smiles(
                raw_dir=datamodule.train_dataset.raw_dir,
                filter_dataset=cfg.dataset.filter,
            )

        elif dataset_config.name == "moses":
            from datasets import moses_dataset

            datamodule = moses_dataset.MosesDataModule(cfg)
            dataset_infos = moses_dataset.MOSESinfos(datamodule, cfg)
            dataset_smiles = moses_dataset.get_smiles(
                raw_dir=datamodule.train_dataset.raw_dir,
                filter_dataset=cfg.dataset.filter,
            )
        elif "zinc" in dataset_config["name"]:
            from datasets import zinc_dataset

            datamodule = zinc_dataset.ZINCDataModule(cfg)
            dataset_infos = zinc_dataset.ZINCinfos(datamodule=datamodule, cfg=cfg)
            dataset_smiles = zinc_dataset.get_smiles(
                cfg=cfg,
                datamodule=datamodule,
                dataset_infos=dataset_infos,
                evaluate_datasets=False,
            )
        elif dataset_config["name"] == "thesis_targets":
            from datasets import thesis_targets_dataset

            datamodule = thesis_targets_dataset.ThesisTargetsDataModule(cfg)
            dataset_infos = thesis_targets_dataset.ThesisTargetsInfos(
                datamodule=datamodule, cfg=cfg
            )
            # Before compute_input_output_dims below, which uses it to
            # size the y slot for the projection rather than for the raw
            # embedding. Passing it here rather than reading cfg inside
            # the infos keeps one place that decides the width.
            dataset_infos.set_condition_dim(cfg.general.condition_dim)
            # The fine-tuning set's own molecules: novelty is measured
            # against them, not against the whole of ChEMBL.
            dataset_smiles = thesis_targets_dataset.get_smiles(datamodule)
        else:
            raise ValueError("Dataset not implemented")

        extra_features = ExtraFeatures(
            cfg.model.extra_features,
            cfg.model.rrwp_steps,
            dataset_info=dataset_infos,
        )
        domain_features = ExtraMolecularFeatures(dataset_infos=dataset_infos)

        dataset_infos.compute_input_output_dims(
            datamodule=datamodule,
            extra_features=extra_features,
            domain_features=domain_features,
        )

        train_metrics = TrainMolecularMetricsDiscrete(dataset_infos)

        # We do not evaluate novelty during training
        add_virtual_states = "absorbing" == cfg.model.transition
        sampling_metrics = SamplingMolecularMetrics(
            dataset_infos, dataset_smiles, cfg, add_virtual_states=add_virtual_states
        )
        visualization_tools = MolecularVisualization(
            cfg.dataset.remove_h, dataset_infos=dataset_infos
        )

    elif dataset_config["name"] == "tls":
        from datasets import tls_dataset
        from metrics.tls_metrics import TLSSamplingMetrics
        from analysis.visualization import NonMolecularVisualization

        datamodule = tls_dataset.TLSDataModule(cfg)
        dataset_infos = tls_dataset.TLSInfos(datamodule=datamodule)

        train_metrics = TrainAbstractMetricsDiscrete()
        extra_features = (
            ExtraFeatures(
                cfg.model.extra_features,
                cfg.model.rrwp_steps,
                dataset_info=dataset_infos,
            )
            if cfg.model.extra_features is not None
            else DummyExtraFeatures()
        )
        domain_features = DummyExtraFeatures()

        sampling_metrics = TLSSamplingMetrics(datamodule)

        visualization_tools = NonMolecularVisualization(dataset_name=cfg.dataset.name)

        dataset_infos.compute_input_output_dims(
            datamodule=datamodule,
            extra_features=extra_features,
            domain_features=domain_features,
        )

    else:
        raise NotImplementedError("Unknown dataset {}".format(cfg["dataset"]))

    dataset_infos.compute_reference_metrics(
        datamodule=datamodule,
        sampling_metrics=sampling_metrics,
    )

    model_kwargs = {
        "dataset_infos": dataset_infos,
        "train_metrics": train_metrics,
        "sampling_metrics": sampling_metrics,
        "visualization_tools": visualization_tools,
        "extra_features": extra_features,
        "domain_features": domain_features,
        "test_labels": (
            datamodule.test_labels
            if ("qm9" in cfg.dataset.name and cfg.general.conditional)
            else None
        ),
    }

    utils.create_folders(cfg)
    # **The pin, asserted rather than merely recorded (#20, #101).**
    # `general.frozen_rows_sha256` names the conditioning table this run
    # is allowed to read; the dataset exposes the digest of the table it
    # actually loaded. Without this comparison the key was inert and a
    # table re-exported under the same filename would feed a run with
    # nothing to say so -- which is the failure #20 exists to prevent.
    if getattr(cfg.general, "target_conditioning", False):
        pinned = cfg.general.frozen_rows_sha256
        loaded = getattr(dataset_infos, "condition_rows_sha256", None)
        if not pinned:
            raise ValueError(
                "general.frozen_rows_sha256 is unset. A target-conditioned "
                "run pins the conditioning table it reads."
            )
        if loaded is None:
            raise ValueError(
                "the dataset does not report condition_rows_sha256, so the "
                "table it loaded cannot be checked against the pin."
            )
        if str(pinned) != str(loaded):
            raise ValueError(
                "general.frozen_rows_sha256 is %s but the dataset loaded a "
                "table whose rows_sha256 is %s. Every target would be "
                "conditioned on a vector from another export."
                % (pinned, loaded)
            )

    model = GraphDiscreteFlowModel(cfg=cfg, **model_kwargs)

    # Fine-tune from a pretrained checkpoint (#103). Distinct from
    # `general.resume`, which goes to `trainer.fit(ckpt_path=...)` and
    # restores the optimiser and the epoch counter too -- that is
    # resuming this run after the wall, not starting from another model.
    # Both at once is refused: it would load weights and then have them
    # overwritten by the resume, silently.
    if cfg.general.fine_tune_from:
        if cfg.general.resume:
            raise ValueError(
                "general.fine_tune_from and general.resume are both set. "
                "The resume would overwrite the fine-tuned weights with the "
                "checkpoint's own. Pass fine_tune_from for the first job of "
                "a chain and resume for the rest."
            )
        fresh = conditioning.load_pretrained_weights(
            model,
            hydra.utils.to_absolute_path(cfg.general.fine_tune_from),
            condition_dim=int(cfg.general.condition_dim),
        )
        print(
            f"[fine-tune] loaded {cfg.general.fine_tune_from}; "
            f"{len(fresh)} parameter(s) start fresh: {fresh}"
        )

    callbacks = []
    if cfg.train.save_model:
        checkpoint_callback = ModelCheckpoint(
            dirpath=f"checkpoints/{cfg.general.name}",
            filename="{epoch}",
            save_top_k=-1,
            every_n_epochs=cfg.general.sample_every_val
            * cfg.general.check_val_every_n_epochs,
            # **`last.ckpt`, rewritten every epoch.** Without it a job
            # killed on the wall in the fourth epoch of a five-epoch
            # window writes nothing, and the chained successor finds an
            # empty directory and refuses -- correctly, but the work is
            # gone. The periodic checkpoints stay as they were; this is
            # the floor under them (#25).
            #
            # **`save_on_train_epoch_end=True` is what makes it one.**
            # Lightning's `_should_save_on_train_epoch_end()` returns
            # False whenever `check_val_every_n_epoch != 1`, so with the
            # cadence this experiment uses both saves would run from
            # `on_validation_end` -- the same five-epoch boundary the
            # periodic checkpoint already writes on, and `save_last`
            # would buy exactly nothing.
            save_last=True,
            save_on_train_epoch_end=True,
        )
        callbacks.append(checkpoint_callback)

    # **Early stopping, off unless a run asks for it.** The signal is
    # sampled validity, which is the only live scalar at validation time
    # -- `cond_mae` and `fcd` are sentinels until #27 wires the scorer --
    # and it is measured on a few hundred samples, so it is noisy. That
    # makes it a poor convergence criterion and a good failure detector:
    # a fine-tune whose validity does not improve across several
    # validations is broken, and the point of this is to stop an 81-hour
    # run that is already dead rather than to shave epochs off a healthy
    # one. `save_top_k=-1` keeps every checkpoint, so *selection* stays
    # post hoc either way.
    patience = getattr(cfg.general, "early_stopping_patience", None)
    if patience and cfg.general.sample_every_val != 1:
        # **Refused rather than silently halved.** EarlyStopping is
        # evaluated at every `on_validation_end`, while the metric it
        # monitors is only produced on a sampling validation, and
        # `trainer.callback_metrics` is not cleared between epochs. So
        # with `sample_every_val > 1` the non-sampling validations
        # re-score a stale value as a non-improvement, and a patience
        # of six becomes three real measurements -- a stop that looks
        # configured and is not.
        raise ValueError(
            "general.early_stopping_patience needs sample_every_val == 1, "
            f"and it is {cfg.general.sample_every_val}: the monitored metric "
            "is only produced on a sampling validation, so the patience "
            "would count stale repeats as non-improvements. Set one or the "
            "other."
        )
    if patience:
        callbacks.append(
            EarlyStopping(
                monitor="val/validity",
                mode="max",
                patience=int(patience),
                min_delta=float(
                    getattr(cfg.general, "early_stopping_min_delta", 0.0) or 0.0
                ),
                check_finite=True,
                verbose=True,
            )
        )

    if cfg.train.ema_decay > 0:
        ema_callback = utils.EMA(decay=cfg.train.ema_decay)
        callbacks.append(ema_callback)

    name = cfg.general.name
    if name == "debug":
        print("[WARNING]: Run is called 'debug' -- it will run with fast_dev_run. ")

    use_gpu = cfg.general.gpus > 0 and torch.cuda.is_available()
    trainer = Trainer(
        gradient_clip_val=cfg.train.clip_grad,
        strategy="ddp_find_unused_parameters_true",  # Needed to load old checkpoints
        accelerator="gpu" if use_gpu else "cpu",
        devices=cfg.general.gpus if use_gpu else 1,
        max_epochs=cfg.train.n_epochs,
        check_val_every_n_epoch=cfg.general.check_val_every_n_epochs,
        fast_dev_run=name == "debug",
        enable_progress_bar=False,
        callbacks=callbacks,
        log_every_n_steps=50 if name != "debug" else 1,
        logger=[],
    )

    # **The condition ablation, before any sampling (thesis #189, P0.1).**
    # It is an evaluation of the trained weights, not a sampling run, and
    # it must not pay for one: `trainer.test` would sample
    # `final_model_samples_to_generate` molecules first. Placed here it
    # reuses the whole bootstrap above -- the dataset, the architecture
    # from the checkpoint's own config, and the `frozen_rows_sha256` pin
    # -- and then exits.
    if getattr(cfg.general, "condition_ablation", False):
        if not cfg.general.test_only:
            raise ValueError(
                "condition_ablation needs general.test_only: it measures a "
                "trained checkpoint, and the weights built above are the "
                "fresh ones."
            )
        blob = torch.load(
            hydra.utils.to_absolute_path(cfg.general.test_only),
            map_location="cpu",
        )
        model.load_state_dict(blob["state_dict"])

        # **The model has to be moved here, because nothing else will.**
        # `trainer.fit` and `trainer.test` are the only things that put a
        # LightningModule on the accelerator, and this branch returns
        # before both: `GraphDiscreteFlowModel` is constructed on CPU and
        # there is no `.to()` anywhere above. Left as it was, the
        # ablation ran three forward passes a batch on CPU while the
        # allocated GH200 sat idle -- and the job's one-hour wall is set
        # on the premise that it does not, with ~27 minutes of that hour
        # already spent on the bootstrap this branch sits below (#175).
        if torch.cuda.is_available() and int(cfg.general.gpus) > 0:
            model = model.cuda()
        print("[ablation] model on", next(model.parameters()).device)
        condition_ablation.run(
            model,
            datamodule,
            cfg,
            fold=str(cfg.general.sample_fold),
            max_batches=cfg.general.condition_ablation_batches,
        )
        return

    if not cfg.general.test_only and cfg.general.generated_path is None:
        trainer.fit(model, datamodule=datamodule, ckpt_path=cfg.general.resume)
    else:
        # Start by evaluating test_only_path
        trainer.test(model, datamodule=datamodule, ckpt_path=cfg.general.test_only)
        if cfg.general.evaluate_all_checkpoints:
            directory = pathlib.Path(cfg.general.test_only).parents[0]
            print("Directory:", directory)
            files_list = os.listdir(directory)
            for file in files_list:
                if ".ckpt" in file:
                    ckpt_path = os.path.join(directory, file)
                    if ckpt_path == cfg.general.test_only:
                        continue
                    print("Loading checkpoint", ckpt_path)
                    trainer.test(model, datamodule=datamodule, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
