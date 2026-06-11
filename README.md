# Credit Card Fraud Detection Using Machine Learning

This project compares machine learning approaches for detecting fraudulent credit card transactions. The original work is included as notebooks, reports, proposal documents, and presentation material. A reusable Python training script has also been added so the models can be run from the command line with a consistent evaluation workflow.

## Project Overview

Credit card fraud detection is a binary classification problem where the positive class, fraudulent transactions, is rare. Because of that imbalance, model quality should be judged with precision, recall, F1 score, ROC AUC, average precision, and the confusion matrix rather than accuracy alone.

The project explores these algorithms:

- Logistic Regression
- Decision Tree
- K-Nearest Neighbors
- Support Vector Machine

## Repository Structure

```text
Code/                 Jupyter notebooks for each model
Model/                Model documentation
Presentation/         Final presentation deck
Project Proposal/     Proposal documents
Report/               Final report and related material
src/                  Reusable Python training and evaluation code
requirements.txt      Python dependencies
```

## Dataset

The notebooks and script expect the common `creditcard.csv` dataset with these columns:

- `Time`
- `V1` through `V28`
- `Amount`
- `Class`, where `0` means legitimate and `1` means fraudulent

The dataset is not committed to this repository because it is large and should be downloaded separately. Place `creditcard.csv` in the project root, or pass its path with `--data`.

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Run The Reproducible Training Script

Run the default Logistic Regression and Decision Tree models:

```bash
python src/credit_card_fraud_detection.py --data creditcard.csv
```

Run all available models:

```bash
python src/credit_card_fraud_detection.py --data creditcard.csv --models all
```

For quicker experiments on a smaller stratified sample:

```bash
python src/credit_card_fraud_detection.py --data creditcard.csv --sample-size 50000 --models all
```

Save trained models along with metrics:

```bash
python src/credit_card_fraud_detection.py --data creditcard.csv --save-models
```

By default, metrics are written to `artifacts/metrics.json`. Saved models are written to the same directory when `--save-models` is used.

## Evaluation

The script reports:

- Precision
- Recall
- F1 score
- ROC AUC
- Average precision
- Confusion matrix
- Full classification report

This gives a more useful view of fraud detection performance than accuracy, because a model can score high accuracy while still missing most fraudulent transactions.

## Notes

- Keep `creditcard.csv`, generated artifacts, and trained model binaries out of git.
- The notebooks are retained for exploratory analysis and comparison with the report.
- The command-line script is the recommended path for repeatable model training and evaluation.
