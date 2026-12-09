"""Target-conditioned ChEMBL actives (thesis issue #102).

Reads the two files `thesis.generate.dataset` writes:

    defog_pairs.csv       node_id, chembl_id, smiles, monitor_fold
    defog_condition.npz   node_id, fold, embedding

**CSV and npz rather than parquet**, because this environment has
neither pyarrow nor fastparquet and adding one means a pin whose
aarch64/cp39 wheel has to be verified first. The thesis side keeps
parquet as canonical and writes these two from the same frames, with
their digests in `defog_dataset_manifest.json`.

**Nothing is decided here.** Which molecules, which targets, what is
dropped and why, and the atom vocabulary are all settled on the thesis
side and recorded in that manifest. This module turns the result into
`torch_geometric` graphs and nothing else -- a filter added here would
be a change to the experiment that no manifest records.

## The two splits, which are not the same thing

`monitor_fold` in the pair file is the generator's own train/val/test,
a split **within** the thesis's training-fold targets, for watching a
loss curve and for DeFoG's sampling metrics during training. Every pair
in all three belongs to a target the thesis calls `train`.

`fold` in the condition file is the thesis's target split. The
condition table carries val and test targets so that sampling can
condition on held-out ones, which is the experiment. No molecule of
theirs is in the pair file.

So a validation number produced during training says nothing about
unseen targets. Do not report one as if it did.

## The y slot

`Data.y` carries the **raw** frozen embedding. The projection to
`condition_dim` happens in the model, in `TargetCondition`, so that
training and sampling share one standardiser and it travels in the
checkpoint. That has a consequence for `input_dims`: DeFoG derives
`input_dims["y"]` from the width of `y` in a batch
(`abstract_dataset.py:131-136`), which would size `mlp_in_y` for the
embedding rather than for the projection, and the model would then read
the condition in the wrong columns while training normally.
`ThesisTargetsInfos.compute_input_output_dims` corrects it, and
`conditioning.from_infos` refuses a run where it was not corrected.
"""

import hashlib
import json
import os
import os.path as osp
import pathlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.rdchem import BondType as BT
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm

from datasets.abstract_dataset import AbstractDatasetInfos, MolecularDataModule

import condition as C


PAIRS_FILE = "defog_pairs.csv"
CONDITION_FILE = "defog_condition.npz"
MANIFEST_FILE = "defog_dataset_manifest.json"

# The bond types the thesis side screens for, in the order it records.
BONDS = {BT.SINGLE: 0, BT.DOUBLE: 1, BT.TRIPLE: 2}

# The fold whose statistics the standardiser is fitted on. Fitting on
# everything would put the held-out targets' scale into a model whose
# claim is zero-shot transfer.
STANDARDISER_FOLD = "train"


class ThesisTargetsDataset(InMemoryDataset):
    """One graph per (target, active molecule) pair."""

    def __init__(self, split, root, transform=None, pre_transform=None,
                 pre_filter=None):
        self.split = split
        if split not in ("train", "val", "test"):
            raise ValueError(f"unknown split {split!r}")
        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        # The manifest too: the run's pin is checked against it, so a
        # raw dir staged without it has to fail here rather than three
        # steps later.
        return [PAIRS_FILE, CONDITION_FILE, MANIFEST_FILE]

    @property
    def processed_file_names(self):
        return [f"{self.split}.pt"]

    def download(self):
        raise RuntimeError(
            f"{self.raw_dir} must hold {PAIRS_FILE} and {CONDITION_FILE}, "
            "which are built on the thesis side:\n"
            "  uv run python -m thesis.generate.dataset <run-id>\n"
            "They are not downloadable: they depend on the split, on the "
            "frozen conditioning table and on ChEMBL."
        )

    def process(self):
        RDLogger.DisableLog("rdApp.*")
        pairs = pd.read_csv(osp.join(self.raw_dir, PAIRS_FILE))
        blob = np.load(osp.join(self.raw_dir, CONDITION_FILE), allow_pickle=False)

        vectors = {
            int(node_id): row
            for node_id, row in zip(blob["node_id"], blob["embedding"])
        }
        # The manifest is one of `raw_file_names`, so it is present by
        # construction. Passed in because *this* is the call that bakes
        # the one-hot columns into the cached .pt: a vocabulary that
        # disagreed with the manifest would survive every later run.
        with open(osp.join(self.raw_dir, MANIFEST_FILE)) as handle:
            manifest = json.load(handle)
        atom_decoder = sorted_atom_types(pairs, manifest)
        types = {symbol: index for index, symbol in enumerate(atom_decoder)}

        rows = pairs[pairs["monitor_fold"] == self.split]
        print(f"Processing {self.split}: {len(rows)} pairs")

        data_list = []
        for index, row in enumerate(tqdm(rows.itertuples(), total=len(rows))):
            mol = Chem.MolFromSmiles(row.smiles, sanitize=False)
            mol = Chem.RemoveHs(mol)
            Chem.Kekulize(mol, clearAromaticFlags=True)

            n = mol.GetNumAtoms()
            type_idx = [types[atom.GetSymbol()] for atom in mol.GetAtoms()]

            src, dst, edge_type = [], [], []
            for bond in mol.GetBonds():
                start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                src += [start, end]
                dst += [end, start]
                edge_type += 2 * [BONDS[bond.GetBondType()] + 1]

            edge_index = torch.tensor([src, dst], dtype=torch.long)
            edge_type = torch.tensor(edge_type, dtype=torch.long)
            edge_attr = F.one_hot(edge_type, num_classes=len(BONDS) + 1).to(torch.float)

            perm = (edge_index[0] * n + edge_index[1]).argsort()
            edge_index = edge_index[:, perm]
            edge_attr = edge_attr[perm]

            x = F.one_hot(torch.tensor(type_idx), num_classes=len(types)).float()

            # The **raw** embedding; the model projects it. One row, so
            # `y` is per graph, which is what the slot takes.
            y = torch.tensor(vectors[int(row.node_id)], dtype=torch.float).unsqueeze(0)

            data_list.append(
                Data(
                    x=x,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=y,
                    idx=index,
                    node_id=int(row.node_id),
                )
            )

        torch.save(self.collate(data_list), self.processed_paths[0])


#: The atom vocabulary, fixed to `zinc_dataset.atom_decoder` and in its
#: order. Decided 4 Dec 2026, corrected to ZINC on 5 Dec; mirrored by
#: `thesis.generate.dataset.ATOM_TYPES`, which screens anything else
#: out and records this list in the manifest.
#:
#: **ZINC, not GuacaMol, and the bonds are why.** This dataset kekulises
#: with `clearAromaticFlags=True`, so it has three bond types and four
#: edge classes counting "none". GuacaMol and MOSES keep `BT.AROMATIC`
#: and have five, so their checkpoints cannot load into a 4-wide E path
#: whatever their atom sets look like. `zinc_dataset` kekulises the same
#: way and is the only released molecular checkpoint with four.
#:
#: **The order is the contract.** A one-hot column is an index into this
#: list and the checkpoint's columns are indices into ZINC's. The same
#: nine symbols in a different order load without any error and train
#: every element as a different one -- no symptom but bad samples.
ATOM_TYPES = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]


def sorted_atom_types(pairs, manifest=None):
    """The atom vocabulary: `ATOM_TYPES`, checked against the data.

    Not derived from the molecules any more -- see `ATOM_TYPES` for why
    the order cannot be a function of this table. What the molecules are
    still good for is catching a raw set that does not belong to this
    vocabulary, which is the case `thesis.generate.dataset` screens and
    this asserts rather than assumes.

    `manifest`, when given, is the thesis side's record. The two lists
    are written in two repositories and a drift between them would make
    the manifest a wrong description of the model's inputs, so they are
    compared rather than trusted.
    """
    seen = set()
    for smiles in pairs["smiles"].unique():
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        mol = Chem.RemoveHs(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        seen.update(atom.GetSymbol() for atom in mol.GetAtoms())

    unlisted = sorted(seen - set(ATOM_TYPES))
    if unlisted:
        raise ValueError(
            "the raw pairs carry %s, which has no one-hot column: this "
            "vocabulary is ZINC's nine, %s. Rebuild the raw set with "
            "a thesis.generate.dataset that screens them (ATOM_TYPES, "
            "decided 4 Dec 2026 and corrected to ZINC's on 5 Dec)."
            % (unlisted, ATOM_TYPES)
        )

    if manifest is not None:
        recorded = (manifest.get("vocabulary") or {}).get("atom_decoder")
        if recorded is not None and list(recorded) != ATOM_TYPES:
            raise ValueError(
                "the manifest records atom_decoder %s but this file holds "
                "%s. The one-hot columns and their recorded description "
                "disagree, so one of the two repositories is stale."
                % (list(recorded), ATOM_TYPES)
            )
    return list(ATOM_TYPES)


class ThesisTargetsDataModule(MolecularDataModule):
    def __init__(self, cfg):
        self.datadir = cfg.dataset.datadir
        self.remove_h = True
        base_path = pathlib.Path(os.path.realpath(__file__)).parents[2]
        root_path = os.path.join(base_path, self.datadir)
        datasets = {
            split: ThesisTargetsDataset(split=split, root=root_path)
            for split in ("train", "val", "test")
        }
        self.condition = np.load(
            osp.join(root_path, "raw", CONDITION_FILE), allow_pickle=False
        )
        print(
            "Pairs: train %d, val %d, test %d"
            % tuple(len(datasets[s]) for s in ("train", "val", "test"))
        )
        super().__init__(cfg, datasets)


class ThesisTargetsInfos(AbstractDatasetInfos):
    def __init__(self, datamodule, cfg, recompute_statistics=False):
        self.name = "thesis_targets"
        self.remove_h = True
        self.need_to_strip = False
        self.compute_fcd = False

        # **`train_dataset`, not `datasets["train"]`.** The datasets dict
        # is a local in `ThesisTargetsDataModule.__init__` and is handed
        # to `AbstractDataModule`, whose parent `LightningDataset` keeps
        # the three as `train_dataset` / `val_dataset` / `test_dataset`.
        # There is no `datasets` attribute to read. This file had it
        # wrong in all three places from #102 until the first run that
        # actually constructed the infos (job 27441163), because nothing
        # before that had executed this line -- the dataset was built
        # and staged, 593,060 train graphs and all, and then this
        # raised.
        raw = datamodule.train_dataset.raw_dir
        pairs = pd.read_csv(osp.join(raw, PAIRS_FILE))
        with open(osp.join(raw, MANIFEST_FILE)) as handle:
            vocab_manifest = json.load(handle)
        self.atom_decoder = sorted_atom_types(pairs, vocab_manifest)
        self.atom_encoder = {s: i for i, s in enumerate(self.atom_decoder)}
        self.num_atom_types = len(self.atom_decoder)

        table = Chem.GetPeriodicTable()
        self.valencies = [
            table.GetDefaultValence(symbol) for symbol in self.atom_decoder
        ]
        self.atom_weights = {
            index: table.GetAtomicWeight(symbol)
            for index, symbol in enumerate(self.atom_decoder)
        }

        # **Computed, never hard-coded.** ZINC's infos carry literal
        # tensors for these because its dataset is fixed; ours changes
        # with the ChEMBL filters, the split and the screening, so a
        # literal would describe a different dataset with no error.
        self.n_nodes = datamodule.node_counts()
        self.node_types = datamodule.node_types()
        self.edge_types = datamodule.edge_counts()
        # **`zinc=True` because this dataset has four edge classes.**
        # `valency_count`'s multiplier is `[0, 1, 2, 3, 1.5]` -- no bond,
        # single, double, triple, aromatic -- and the flag swaps it for
        # `[0, 1, 2, 3]`. We kekulise, so there is no aromatic class and
        # the five-wide multiplier raises on a 4-wide `edges_total`
        # (job 27441837). The flag is named for ZINC because ZINC is the
        # other kekulised dataset here; it means "four edge classes",
        # which is also why ZINC's is the checkpoint this fine-tunes
        # from. See `ATOM_TYPES`.
        self.valency_distribution = datamodule.valency_count(
            len(self.n_nodes) - 1, zinc=True
        )
        self.max_weight = 1000

        self.complete_infos(n_nodes=self.n_nodes, node_types=self.node_types)

        # The conditioning side, read by `conditioning.from_infos`.
        blob = datamodule.condition
        folds = np.asarray(blob["fold"], dtype=str)
        vectors = np.asarray(blob["embedding"], dtype=np.float32)
        mean, std = C.fit_standardiser(vectors, folds, fold=STANDARDISER_FOLD)
        self.condition_mean = mean
        self.condition_std = std
        self.condition_embedding_dim = int(vectors.shape[1])
        self.condition_node_ids = np.asarray(blob["node_id"])
        self.condition_vectors = vectors
        self.condition_folds = folds

        # The pin `main.py` asserts against `general.frozen_rows_sha256`
        # (#20, #101). Read from the manifest the thesis side wrote
        # beside the table, so it describes the bytes actually loaded
        # rather than being copied into the run config by hand.
        raw_dir = datamodule.train_dataset.raw_dir
        manifest_path = osp.join(raw_dir, MANIFEST_FILE)
        if not osp.exists(manifest_path):
            raise FileNotFoundError(
                "%s is missing, so the conditioning table cannot be "
                "identified and the run's pin cannot be checked. It is "
                "written beside the other two by "
                "`python -m thesis.generate.dataset <run-id>`." % manifest_path
            )
        with open(manifest_path) as handle:
            manifest = json.load(handle)
        self.condition_rows_sha256 = manifest["condition"]["rows_sha256"]

        # **The pin names the export; this checks the file.** The npz
        # holds a filtered, re-sorted subset of the export's rows, so
        # the export's `rows_sha256` can never be a digest of it --
        # which left the file actually trained from with no identity at
        # all. The thesis side records a sha256 of the bytes it wrote
        # (`np.savez` is deterministic), and this is where it is
        # compared, because a conditioning table swapped underneath a
        # run is the failure #20 exists to prevent and it would
        # otherwise be invisible.
        expected = (manifest.get("fork_files") or {}).get(CONDITION_FILE)
        if not expected:
            raise ValueError(
                "%s records no digest for %s, so the conditioning file "
                "cannot be verified. Rebuild it with "
                "`python -m thesis.generate.dataset <run-id>`."
                % (MANIFEST_FILE, CONDITION_FILE)
            )
        digest = hashlib.sha256()
        with open(osp.join(raw_dir, CONDITION_FILE), "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(
                "%s hashes to %s but %s records %s. The conditioning table "
                "is not the one this dataset was built from: every target "
                "would be conditioned on another export's vectors."
                % (CONDITION_FILE, actual, MANIFEST_FILE, expected)
            )

    def compute_input_output_dims(self, datamodule, extra_features, domain_features):
        """DeFoG's widths, with the `y` slot sized for the projection.

        The base class takes `input_dims["y"]` from the width of `y` in
        a batch, and our `y` is the raw embedding. Left alone,
        `mlp_in_y` would be built for 256 columns where the model
        supplies `condition_dim`, and the condition would be read in
        the wrong columns -- while the run trained and the loss fell.
        """
        super().compute_input_output_dims(datamodule, extra_features, domain_features)
        embedding_dim = self.condition_embedding_dim
        if self.input_dims["y"] < embedding_dim:
            raise ValueError(
                "input_dims['y'] is %d but the embedding is %d wide; the "
                "batch does not carry the raw condition."
                % (self.input_dims["y"], embedding_dim)
            )
        self.input_dims["y"] -= embedding_dim
        self.input_dims["y"] += int(self.condition_dim)

    def set_condition_dim(self, condition_dim):
        """Told by `main.py` before the widths are computed."""
        self.condition_dim = int(condition_dim)

    def embeddings_for(self, node_ids):
        """Raw vectors for a list of targets, for sampling (#26)."""
        index = {int(n): i for i, n in enumerate(self.condition_node_ids)}
        missing = [int(n) for n in node_ids if int(n) not in index]
        if missing:
            raise KeyError(
                "no conditioning vector for target(s) %s" % missing[:5]
            )
        rows = [index[int(n)] for n in node_ids]
        return torch.from_numpy(self.condition_vectors[rows])

    def targets_in_fold(self, fold):
        """The thesis split's targets, for conditioning a sampling run."""
        return self.condition_node_ids[self.condition_folds == fold]


def get_smiles(datamodule):
    """The molecules of each monitoring fold, as SMILES.

    DeFoG's sampling metrics measure novelty and uniqueness against
    these. The training fold's list is therefore the definition of "the
    fine-tuning set" that #28 uses, and it is read from the same file
    the graphs were built from so the two cannot disagree.

    **Distinct molecules, not pairs.** A molecule active against three
    targets is three training graphs and one structure; counting it
    three times would make a generator that reproduces it look three
    times less novel than it is.
    """
    raw_dir = datamodule.train_dataset.raw_dir
    pairs = pd.read_csv(osp.join(raw_dir, PAIRS_FILE))
    return {
        split: sorted(set(pairs[pairs["monitor_fold"] == split]["smiles"]))
        for split in ("train", "val", "test")
    }
