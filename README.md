# TRPM4BinderPred

TRPM4BinderPred is an ExtraTrees-based machine-learning model for prioritizing candidate TRPM4-binding 12-mer peptides from sequence information. The project combines next-generation phage display (NGPD)-derived peptide labels, interpretable sequence-derived features, and an ensemble classifier for rapid in silico screening.

## Background

Transient receptor potential cation channel subfamily M member 4 (TRPM4) is involved in pathological NMDAR/TRPM4 signaling associated with neuronal excitotoxicity and degeneration. Short TRPM4-binding peptides may help disrupt harmful protein-protein interactions while preserving physiological NMDAR function.

This repository contains the training code, benchmark datasets, and final trained ExtraTrees model used for TRPM4-binding peptide prediction. The manuscript file used to prepare this description is intentionally not included in the repository.

## Repository Contents

| Path | Description |
| --- | --- |
| `ET_train.py` | Training, evaluation, feature extraction, model saving, and prediction utilities. |
| `train_mddata.xlsx` | Training dataset with peptide `sequence` and binary `label` columns. |
| `test_mddata.xlsx` | Independent test dataset with peptide `sequence` and binary `label` columns. |
| `results_extratrees_final/extratrees_final_model.pkl` | Final saved model package containing the ExtraTrees classifier, scaler, feature columns, decision threshold, and evaluation metrics. |
| `requirements.txt` | Minimal Python dependencies. |

## Dataset

The benchmark dataset contains 318 unique 12-mer peptide sequences:

| Split | Positive | Negative | Total |
| --- | ---: | ---: | ---: |
| Training | 127 | 127 | 254 |
| Independent test | 32 | 32 | 64 |

Labels are encoded as:

- `1`: putative TRPM4-binding peptide
- `0`: high-confidence negative peptide

Putative binders were identified from NGPD enrichment using a normalized third-round frequency ratio threshold of `>= 5e-5`. Negative samples were selected from low-frequency background peptides and filtered to reduce similarity to positive peptides.

## Feature Encoding

Each 12-mer peptide is converted into 344 sequence-derived features, including:

- Amino acid composition
- Physicochemical descriptors such as hydrophobicity, charge, and residue size
- Position-specific one-hot residue encoding
- N-terminal and C-terminal composition
- Charge imbalance and net charge
- Sequence diversity and Shannon entropy
- Selected dipeptide frequencies
- Hydrophobic moment

## Model

The final predictor uses `sklearn.ensemble.ExtraTreesClassifier` with:

- `n_estimators=800`
- `max_features="log2"`
- `random_state=42`
- `n_jobs=-1`

Model selection uses 5-fold stratified internal cross-validation on the training set. The operating threshold is selected from out-of-fold predictions by maximizing MCC, then accuracy and F1 score.

## Current Saved Model Performance

The included saved model package reports the following performance:

| Evaluation | Threshold | ACC | SN | SP | Precision | F1 | MCC | AUROC | AUPRC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Out-of-fold CV | 0.534 | 0.8071 | 0.7402 | 0.8740 | 0.8545 | 0.7932 | 0.6198 | 0.8762 | 0.8769 |
| Independent test | 0.534 | 0.8125 | 0.7500 | 0.8750 | 0.8571 | 0.8000 | 0.6299 | 0.8149 | 0.8505 |

Independent test confusion matrix:

| | Predicted negative | Predicted positive |
| --- | ---: | ---: |
| Actual negative | 28 | 4 |
| Actual positive | 8 | 24 |

## Installation

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

Run from the repository root:

```bash
python ET_train.py
```

This reads `train_mddata.xlsx` and `test_mddata.xlsx`, performs feature extraction and evaluation, and writes outputs to `results_extratrees_final/`.

Generated outputs include:

- `extratrees_final_model.pkl`
- `extratrees_test_predictions.xlsx`
- `extratrees_oof_predictions.xlsx`
- `extratrees_feature_importance.csv`
- `threshold_selection_from_oof.csv`
- `training_summary_report.xlsx`
- `internal_cv_fold_report.csv`

Only the final model file is tracked by default; generated reports are ignored unless explicitly added.

## Predict New Peptides

Use the `predict` function in `ET_train.py`:

```python
from ET_train import predict

probs, preds = predict(["PPRRKSIRRRIS", "LNNSPARRIITS"])

for sequence, probability, label in zip(["PPRRKSIRRRIS", "LNNSPARRIITS"], probs, preds):
    print(sequence, probability, label)
```

Input peptides must be 12 amino acids long and contain only standard amino acid letters:

```text
ACDEFGHIKLMNPQRSTVWY
```

The returned probability is the predicted probability of TRPM4-binding activity. The binary label is assigned using the saved threshold.

## Notes

- The model is intended for candidate prioritization before experimental validation.
- Performance depends on the NGPD-derived benchmark labels and the selected negative sampling strategy.
- The manuscript file referenced during repository preparation is not part of this repository.
