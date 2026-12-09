"""Structure-and-condition ridge teacher with molecule-grouped internal evaluation."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import GroupKFold

COLUMNS = ("canonical_smiles", "PE/EA", "V/ul", "Density g/ml",
           "Volume of loading solvent/ul", "loading solvent")
ALPHA = 1.0
_FINGERPRINTS = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=128)


@lru_cache(maxsize=8192)
def _molecular_features(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid canonical molecule")
    fingerprint = _FINGERPRINTS.GetFingerprintAsNumPy(molecule).astype(float)
    fingerprint /= max(np.linalg.norm(fingerprint), 1.0)
    properties = np.array([
        Descriptors.MolWt(molecule) / 250,
        Crippen.MolLogP(molecule) / 4,
        Descriptors.TPSA(molecule) / 85,
        Lipinski.NumHDonors(molecule) / 4,
        Lipinski.NumHAcceptors(molecule) / 8,
        Lipinski.NumRotatableBonds(molecule) / 10,
    ])
    return np.concatenate((fingerprint, properties))


def design_matrix(frame):
    """Use only named public features and prespecified row transformations."""
    x = frame.loc[:, COLUMNS]
    molecules = np.stack([_molecular_features(s) for s in x.canonical_smiles])
    pe_ea = x["PE/EA"].str.split("/", expand=True).astype(float).to_numpy()
    ea = pe_ea[:, 1] / pe_ea.sum(axis=1)
    mass = x["V/ul"].to_numpy(dtype=float) * x["Density g/ml"].to_numpy(dtype=float)
    volume = x["Volume of loading solvent/ul"].to_numpy(dtype=float)
    solvent = x["loading solvent"].to_numpy()
    if not set(solvent).issubset({"DCM", "PE", "EA"}):
        raise ValueError("Unknown loading-solvent category")
    conditions = np.column_stack((
        ea, ea**2, np.log1p(mass / 100), np.log1p(volume / 400),
        solvent == "PE", solvent == "EA",
    ))
    design = np.column_stack((np.ones(len(x)), molecules, conditions, molecules * ea[:, None]))
    if not np.isfinite(design).all():
        raise ValueError("Nonfinite public feature matrix")
    return design


def ridge_factor(x):
    precision = x.T @ x
    diagonal = np.diag_indices_from(precision)
    precision[diagonal[0][1:], diagonal[1][1:]] += ALPHA
    return cho_factor(precision, lower=True)


def ridge_coefficients(x, truth, factor=None):
    return cho_solve(ridge_factor(x) if factor is None else factor, x.T @ truth)


def molecule_folds(frame, seed):
    groups = frame.canonical_smiles.to_numpy()
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=int(seed))
    return list(splitter.split(np.zeros(len(frame)), groups=groups))


def fit_teacher(fit_frame, truth, target_frame, seed):
    """Fit two physical-unit means and return group-held-out diagnostics on current L."""
    x, target = design_matrix(fit_frame), design_matrix(target_frame)
    y = np.asarray(truth, dtype=float)
    if y.shape != (len(x), 2) or not np.isfinite(y).all():
        raise ValueError("Teacher needs two finite endpoints per current-L row")
    oof = np.empty_like(y)
    folds = []
    molecules = fit_frame.canonical_smiles.to_numpy()
    for train, held in molecule_folds(fit_frame, seed):
        if set(molecules[train]) & set(molecules[held]):
            raise ValueError("Grouped fold leaked a molecule")
        oof[held] = x[held] @ ridge_coefficients(x[train], y[train])
        folds.append({"train_rows": len(train), "held_rows": len(held),
                      "held_molecules": len(set(molecules[held]))})
    residual = y - oof
    scales = y.std(axis=0)
    if np.any(scales <= 0):
        raise ValueError("Degenerate target scale")
    audit = {
        "rows": len(x), "features": x.shape[1], "alpha": ALPHA, "folds": folds,
        "oof_rmse_ml_by_endpoint": np.sqrt(np.mean(residual**2, axis=0)).tolist(),
        "oof_nrmse_current_l_sd": float(np.sqrt(np.mean((residual / scales)**2))),
        "test_or_development_labels_read": 0,
    }
    return target @ ridge_coefficients(x, y), audit
