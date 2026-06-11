from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


TARGET_COLUMN = "Class"
MODEL_NAMES = ("logistic_regression", "decision_tree", "knn", "svm")
DEFAULT_MODELS = ("logistic_regression", "decision_tree")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate credit card fraud detection models."
    )
    parser.add_argument(
        "--data",
        default="creditcard.csv",
        help="Path to the creditcard.csv dataset.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        choices=(*MODEL_NAMES, "all"),
        help="Models to run. Use 'all' to run every model.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of rows reserved for testing.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional stratified sample size for faster experiments.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used for sampling, splitting, and supported models.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts",
        help="Directory where metrics and optional models are written.",
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Persist trained models as joblib files in the output directory.",
    )
    return parser.parse_args()


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Download creditcard.csv and pass it with --data."
        )

    df = pd.read_csv(data_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset must include a '{TARGET_COLUMN}' column.")

    df = df.dropna(subset=[TARGET_COLUMN])
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)

    if y.nunique() != 2:
        raise ValueError("The target column must contain exactly two classes: 0 and 1.")

    return X, y


def stratified_sample(
    X: pd.DataFrame,
    y: pd.Series,
    sample_size: int | None,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series]:
    if sample_size is None or sample_size >= len(y):
        return X, y
    if sample_size < y.nunique():
        raise ValueError("sample-size must be at least the number of target classes.")

    sampled, _ = train_test_split(
        X.assign(**{TARGET_COLUMN: y}),
        train_size=sample_size,
        stratify=y,
        random_state=random_state,
    )
    return sampled.drop(columns=[TARGET_COLUMN]), sampled[TARGET_COLUMN]


def selected_models(model_args: list[str]) -> tuple[str, ...]:
    if "all" in model_args:
        return MODEL_NAMES
    return tuple(dict.fromkeys(model_args))


def build_model(name: str, random_state: int) -> Any:
    if name == "logistic_regression":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if name == "decision_tree":
        return DecisionTreeClassifier(
            class_weight="balanced",
            criterion="entropy",
            max_depth=8,
            min_samples_leaf=5,
            random_state=random_state,
        )
    if name == "knn":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", KNeighborsClassifier(n_neighbors=5)),
            ]
        )
    if name == "svm":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        class_weight="balanced",
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported model: {name}")


def positive_class_scores(model: Any, X_test: pd.DataFrame) -> Any:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X_test)
    return None


def evaluate_model(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    scores = positive_class_scores(model, X_test)

    metrics: dict[str, Any] = {
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["legitimate", "fraud"],
            zero_division=0,
            output_dict=True,
        ),
    }

    if scores is not None:
        metrics["roc_auc"] = roc_auc_score(y_test, scores)
        metrics["average_precision"] = average_precision_score(y_test, scores)

    return metrics


def write_metrics(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    X, y = load_dataset(args.data)
    X, y = stratified_sample(X, y, args.sample_size, args.random_state)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=args.random_state,
    )

    results: dict[str, Any] = {
        "dataset": {
            "rows": int(len(y)),
            "features": int(X.shape[1]),
            "fraud_rate": float(y.mean()),
            "test_size": args.test_size,
        },
        "models": {},
    }

    for model_name in selected_models(args.models):
        model = build_model(model_name, args.random_state)
        results["models"][model_name] = evaluate_model(
            model,
            X_train,
            X_test,
            y_train,
            y_test,
        )

        if args.save_models:
            output_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, output_dir / f"{model_name}.joblib")

    write_metrics(output_dir, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
