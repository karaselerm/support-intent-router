"""Train B0/B1/M1 on fit, select on selection and freeze thresholds on policy."""

import argparse
import platform
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from threadpoolctl import threadpool_limits

from hw_3.data import (
    DEFAULT_DATA,
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT,
    MANUAL_INTENTS,
    TARGET_PRECISION,
    Sample,
    digest,
    normalize,
    read_development,
    read_labels,
    save_json,
)


def make_pipeline(family: str, c: float):
    if family == "B0":
        return DummyClassifier(strategy="most_frequent")

    word = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), max_features=30_000)
    features = word
    if family == "M1":
        word.set_params(dtype=np.float32)
        char = TfidfVectorizer(
            preprocessor=normalize,
            analyzer="char",
            ngram_range=(3, 5),
            max_features=50_000,
            dtype=np.float32,
        )
        features = FeatureUnion([("word", word), ("char", char)])
    return Pipeline(
        [
            ("features", features),
            ("classifier", LogisticRegression(C=c, solver="lbfgs", max_iter=2000)),
        ]
    )


def fit_model(family: str, c: float, rows: list[Sample], path: Path) -> dict:
    estimator = make_pipeline(family, c)
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        estimator.fit([row.text for row in rows], [row.intent for row in rows])
    elapsed = time.perf_counter() - started
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak_rss *= 1024
    iterations = int(estimator["classifier"].n_iter_[0]) if family != "B0" else None
    joblib.dump(estimator, path, compress=3)
    return {
        "fit_seconds": elapsed,
        "peak_fit_rss_bytes": peak_rss,
        "artifact_bytes": path.stat().st_size,
        "iterations": iterations,
    }


def predict(estimator, rows: list[Sample], labels: list[str]) -> np.ndarray:
    if list(estimator.classes_) != labels:
        raise ValueError("Unexpected class order in model")
    return estimator.predict_proba([row.text for row in rows])


def choose_threshold(probabilities: np.ndarray, truth: np.ndarray, labels: list[str]):
    predicted = np.argmax(probabilities, axis=1)
    scores = probabilities.max(axis=1)
    eligible = np.flatnonzero(~np.isin(np.asarray(labels)[predicted], MANUAL_INTENTS))
    if eligible.size == 0:
        return None
    order = eligible[np.argsort(-scores[eligible], kind="stable")]
    accepted = np.arange(1, len(order) + 1)
    correct = np.cumsum(predicted[order] == truth[order])
    # A threshold includes all samples with the same score.
    score_ends = np.r_[scores[order][1:] != scores[order][:-1], True]
    valid = np.flatnonzero(score_ends & (correct / accepted >= TARGET_PRECISION))
    return float(scores[order[valid[-1]]]) if valid.size else None


def label_indices(rows: list[Sample], labels: list[str]) -> np.ndarray:
    return np.searchsorted(labels, [row.intent for row in rows])


def run(data: Path, manifest: Path, output: Path) -> None:
    labels = read_labels(data)
    manifest_sha256 = digest(manifest)
    splits = read_development(data, manifest, labels)
    if digest(manifest) != manifest_sha256:
        raise ValueError("The split manifest changed while loading")
    output.mkdir(parents=True, exist_ok=True)
    frozen_path = output / "frozen.json"
    frozen_path.unlink(missing_ok=True)
    targets = label_indices(splits["selection"], labels)
    candidates = {}
    trials = [
        ("B0", "B0", 1.0),
        ("B1", "B1", 1.0),
        ("M1_C0.5", "M1", 0.5),
        ("M1_C1", "M1", 1.0),
        ("M1_C2", "M1", 2.0),
    ]

    # Each fit runs in a fresh process so its peak RSS excludes the other models.
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as executor:
        for name, family, c in trials:
            path = output / f"{name}.joblib"
            resources = executor.submit(fit_model, family, c, splits["fit"], path).result()
            estimator = joblib.load(path)
            probabilities = predict(estimator, splits["selection"], labels)
            score = float(
                f1_score(
                    targets, probabilities.argmax(axis=1), labels=np.arange(77), average="macro"
                )
            )
            candidates[name] = {
                "family": family,
                "C": c if family != "B0" else None,
                "selection_macro_f1": score,
                "sha256": digest(path),
                **resources,
            }
            print(f"{name}: selection Macro-F1 {score:.5f}", flush=True)

    best_m1 = max(
        (name for name in candidates if candidates[name]["family"] == "M1"),
        key=lambda name: (candidates[name]["selection_macro_f1"], -candidates[name]["C"]),
    )
    selected = {"B0": "B0", "B1": "B1", "M1": best_m1}
    policy = {
        "thresholds": {
            name: choose_threshold(
                predict(joblib.load(output / f"{selected[name]}.joblib"), splits["policy"], labels),
                label_indices(splits["policy"], labels),
                labels,
            )
            for name in ("B1", "M1")
        },
        "manual_intents": MANUAL_INTENTS,
        "minimum_accuracy": TARGET_PRECISION,
    }
    save_json(output / "policy.json", policy)
    save_json(
        output / "intent_to_queue.json",
        {
            label: "manual_review" if label in MANUAL_INTENTS else f"demo.{label}"
            for label in labels
        },
    )
    save_json(
        frozen_path,
        {
            "models": selected,
            "labels": labels,
            "candidates": candidates,
            "policy": policy,
            "manifest_sha256": manifest_sha256,
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
                "numeric_library_threads": 1,
            },
        },
    )
    print(f"Frozen models and thresholds in {frozen_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.data, args.manifest, args.output)


if __name__ == "__main__":
    main()
