"""Evaluate frozen models on development and the official BANKING77 holdout."""

import argparse
import csv
import json
import re
from dataclasses import replace
from math import sqrt
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, log_loss, precision_recall_fscore_support
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from hw_3.data import (
    DEFAULT_DATA,
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT,
    MANUAL_INTENTS,
    TARGET_COVERAGE,
    TARGET_PRECISION,
    digest,
    normalize,
    read_development,
    read_labels,
    read_samples,
    save_json,
)
from hw_3.train import label_indices, predict

F1_TARGETS = {"B1": 0.80, "M1": 0.85}
MIN_GAIN = 0.02
BOOTSTRAP_ROUNDS = 1000
SIMILARITY = 0.90
PAIRS = [
    ("card_arrival", "card_delivery_estimate"),
    ("top_up_failed", "top_up_reverted"),
]
RARE = ("contactless_not_working", "virtual_card_not_working")


def write_csv(path: Path, header, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def classification(output, name, labels, truth, probabilities):
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=np.arange(len(labels)), zero_division=0
    )
    matrix = confusion_matrix(truth, predicted, labels=np.arange(len(labels)))
    write_csv(
        output / f"{name}_per_class.csv",
        ["intent", "precision", "recall", "f1", "support"],
        zip(labels, precision, recall, f1, support, strict=True),
    )
    write_csv(
        output / f"{name}_confusion.csv",
        ["actual/predicted", *labels],
        ([label, *row] for label, row in zip(labels, matrix, strict=True)),
    )
    return {
        "n": int(truth.size),
        "accuracy": float(np.mean(predicted == truth)),
        "macro_f1": float(f1.mean()),
        "top3_accuracy": None
        if name.endswith("_B0")
        else float(np.mean(np.any(top3(probabilities) == truth[:, None], axis=1))),
        "confused_pairs": [
            {
                "intents": [labels[left], labels[right]],
                "support": [int(support[left]), int(support[right])],
                "errors": [int(matrix[left, right]), int(matrix[right, left])],
            }
            for left, right in ((labels.index(a), labels.index(b)) for a, b in PAIRS)
        ],
        "rare_recall": {
            name: {"n": int(support[index]), "recall": float(recall[index])}
            for index, name in enumerate(labels)
            if name in RARE
        },
    }


def top3(probabilities: np.ndarray) -> np.ndarray:
    return np.argsort(-probabilities, axis=1, kind="stable")[:, :3]


def wilson(correct: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z = 1.959963984540054
    p = correct / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - half), min(1.0, center + half)]


def routing(output, name, labels, truth, probabilities, threshold):
    predicted = probabilities.argmax(axis=1)
    score = probabilities.max(axis=1)
    critical = np.isin(labels, MANUAL_INTENTS)
    eligible = ~critical[predicted]
    correct = predicted == truth
    accepted = eligible & (score >= threshold) if threshold is not None else np.zeros_like(eligible)
    n = int(accepted.sum())
    hits = int(np.count_nonzero(accepted & correct))
    critical_errors = {}
    for intent in MANUAL_INTENTS:
        mask = truth == labels.index(intent)
        bypassed = int(np.count_nonzero(mask & accepted))
        critical_errors[intent] = {
            "n": int(mask.sum()),
            "accepted": bypassed,
            "rate": bypassed / int(mask.sum()) if mask.any() else None,
        }

    ranked = np.flatnonzero(eligible)
    ranked = ranked[np.argsort(-score[ranked], kind="stable")]
    ends = (
        np.flatnonzero(np.r_[score[ranked][1:] != score[ranked][:-1], True]) if ranked.size else []
    )
    cumulative = np.cumsum(correct[ranked])
    write_csv(
        output / f"{name}_precision_coverage.csv",
        ["threshold", "accepted", "errors", "accuracy", "coverage"],
        (
            (
                score[ranked[i]],
                i + 1,
                i + 1 - cumulative[i],
                cumulative[i] / (i + 1),
                (i + 1) / truth.size,
            )
            for i in ends
        ),
    )
    return {
        "threshold": threshold,
        "accepted": n,
        "errors": n - hits,
        "accepted_accuracy": hits / n if n else None,
        "accuracy_wilson_95": wilson(hits, n),
        "coverage": n / truth.size,
        "critical_by_true_label": critical_errors,
    }


def calibration(output, name, truth, probabilities):
    score = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == truth
    bins = np.minimum((score * 10).astype(int), 9)
    rows = []
    for i in range(10):
        mask = bins == i
        if mask.any():
            rows.append(
                (
                    i / 10,
                    (i + 1) / 10,
                    int(mask.sum()),
                    score[mask].mean(),
                    correct[mask].mean(),
                    int(np.count_nonzero(~correct[mask])),
                )
            )
    write_csv(
        output / f"{name}_calibration.csv",
        ["score_from", "score_to", "n", "mean_score", "actual_accuracy", "errors"],
        rows,
    )
    return {
        "log_loss": float(log_loss(truth, probabilities, labels=np.arange(probabilities.shape[1]))),
        "ece_10_bins": sum(n * abs(mean - actual) for _, _, n, mean, actual, _ in rows)
        / truth.size,
    }


def explain_errors(output, name, rows, estimator, labels, truth, probabilities):
    ranked = top3(probabilities)
    errors = np.flatnonzero(ranked[:, 0] != truth)
    features = estimator["features"]
    names = features.get_feature_names_out()
    matrix = features.transform([rows[i].text for i in errors]).tocsr()
    classifier = estimator["classifier"]
    word = np.ones(names.size, dtype=bool)
    if name == "M1":
        word = np.char.startswith(names.astype(str), "word__")
    records = []
    for j, i in enumerate(errors):
        wrong, actual = int(ranked[i, 0]), truth[i]
        row = matrix.getrow(j)
        difference = classifier.coef_[wrong] - classifier.coef_[actual]
        values = row.data * difference[row.indices]
        word_mask = word[row.indices]
        strongest = np.argsort(-np.abs(values), kind="stable")[:8]
        records.append(
            (
                rows[i].id,
                labels[actual],
                " | ".join(labels[index] for index in ranked[i]),
                probabilities[i, wrong],
                float(values[word_mask].sum()),
                float(values[~word_mask].sum()),
                classifier.intercept_[wrong] - classifier.intercept_[actual],
                json.dumps({names[row.indices[k]]: round(float(values[k]), 6) for k in strongest}),
            )
        )
    write_csv(
        output / f"selection_{name}_errors.csv",
        [
            "sample_id",
            "actual",
            "top3",
            "score",
            "word_delta",
            "char_delta",
            "intercept_delta",
            "largest_feature_contributions",
        ],
        records,
    )


def typo(text: str) -> str:
    matches = sorted(re.finditer(r"[a-zA-Z]{5,}", text), key=lambda m: -len(m[0]))
    for match in matches:
        i = match.start() + len(match[0]) // 2 - 1
        if text[i].casefold() != text[i + 1].casefold():
            return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    return text


def audit_holdout(development, test):
    # A separate audit vocabulary is fitted on development only.
    dev_text = [normalize(row.text) for row in development]
    test_text = [normalize(row.text) for row in test]
    dev_keys = set(dev_text)
    exact = np.array([text in dev_keys for text in test_text])
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
    dev_matrix = vectorizer.fit_transform(dev_text)
    test_matrix = vectorizer.transform(test_text)
    dev_neighbors = NearestNeighbors(metric="cosine", algorithm="brute").fit(dev_matrix)
    test_neighbors = NearestNeighbors(metric="cosine", algorithm="brute").fit(test_matrix)
    near = exact.copy()
    parents = list(range(len(test)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for i, key in enumerate(test_text):
        parents[i] = seen.setdefault(key, i)
    for start in range(0, len(test), 128):
        batch = test_matrix[start : start + 128]
        for i, matches in enumerate(
            dev_neighbors.radius_neighbors(batch, 1 - SIMILARITY, return_distance=False), start
        ):
            near[i] |= matches.size > 0
        for i, matches in enumerate(
            test_neighbors.radius_neighbors(batch, 1 - SIMILARITY, return_distance=False), start
        ):
            for j in matches[matches < i]:
                left, right = sorted((root(i), root(int(j))))
                parents[right] = left
    return exact, near, np.array([root(i) for i in range(len(test))])


def bootstrap(truth, b1, m1, groups, k):
    _, group_indices = np.unique(groups, return_inverse=True)
    group_count = int(group_indices.max()) + 1
    cells = [truth * k + predicted for predicted in (b1, m1)]
    rng = np.random.default_rng(42)
    scores = np.empty((BOOTSTRAP_ROUNDS, 3))
    for i in range(BOOTSTRAP_ROUNDS):
        sample = rng.integers(group_count, size=group_count)
        weights = np.bincount(sample, minlength=group_count)[group_indices]
        for j, encoded in enumerate(cells):
            matrix = np.bincount(encoded, weights=weights, minlength=k * k).reshape(k, k)
            denominator = matrix.sum(0) + matrix.sum(1)
            scores[i, j] = np.divide(
                2 * matrix.diagonal(), denominator, out=np.zeros(k), where=denominator > 0
            ).mean()
        scores[i, 2] = scores[i, 1] - scores[i, 0]
    return {
        "groups": group_count,
        "rounds": BOOTSTRAP_ROUNDS,
        "macro_f1_95": {
            name: np.quantile(scores[:, j], [0.025, 0.975]).tolist()
            for j, name in enumerate(("B1", "M1", "M1_minus_B1"))
        },
    }


def resource_pass(resources):
    return (
        resources["fit_seconds"] <= 1800
        and resources["peak_fit_rss_bytes"] <= 2_000_000_000
        and resources["iterations"] < 2000
    )


def policy_pass(routing_metrics):
    return (routing_metrics["accepted_accuracy"] or 0) >= TARGET_PRECISION and routing_metrics[
        "coverage"
    ] >= TARGET_COVERAGE


def run(data: Path, manifest: Path, output: Path) -> None:
    frozen = json.loads((output / "frozen.json").read_text(encoding="utf-8"))
    labels = read_labels(data)
    if labels != frozen["labels"] or digest(manifest) != frozen["manifest_sha256"]:
        raise ValueError("Label dictionary or split manifest changed after freezing")
    if tuple(frozen["policy"]["manual_intents"]) != MANUAL_INTENTS:
        raise ValueError("Manual routing rules changed after freezing")
    splits = read_development(data, manifest, labels)
    selection, policy = (splits[key] for key in ("selection", "policy"))
    diagnostics = output / "diagnostics"
    diagnostics.mkdir(exist_ok=True)
    metrics = {
        "environment": frozen["environment"],
        "candidates": frozen["candidates"],
        "best_m1": frozen["models"]["M1"],
        "selection": {},
        "policy": {},
        "typos": {},
        "test": {},
    }
    # Verify inputs and archive the development decision before reading test labels.
    for model, artifact in frozen["models"].items():
        path = output / f"{artifact}.joblib"
        if digest(path) != frozen["candidates"][artifact]["sha256"]:
            raise ValueError(f"{path} changed after freezing")
        estimator = joblib.load(path)
        truth = label_indices(selection, labels)
        baseline = predict(estimator, selection, labels)
        metrics["selection"][model] = classification(
            diagnostics, f"selection_{model}", labels, truth, baseline
        )
        if model == "B0":
            continue
        explain_errors(diagnostics, model, selection, estimator, labels, truth, baseline)
        changes = [typo(row.text) for row in selection]
        changed = np.array([row.text != new for row, new in zip(selection, changes, strict=True)])
        noisy = [
            replace(row, text=new)
            for row, new in zip(selection, changes, strict=True)
            if row.text != new
        ]
        metrics["typos"][model] = {
            "n": len(noisy),
            "clean_accuracy": float(np.mean(baseline[changed].argmax(axis=1) == truth[changed])),
            "typo_accuracy": float(
                np.mean(predict(estimator, noisy, labels).argmax(axis=1) == truth[changed])
            ),
        }
        truth, probabilities = label_indices(policy, labels), predict(estimator, policy, labels)
        threshold = frozen["policy"]["thresholds"][model]
        metrics["policy"][model] = {
            **routing(diagnostics, f"policy_{model}", labels, truth, probabilities, threshold),
            **calibration(diagnostics, f"policy_{model}", truth, probabilities),
        }

    thresholds = frozen["policy"]["thresholds"]
    selection_scores = {key: value["macro_f1"] for key, value in metrics["selection"].items()}
    development_ok = {
        model: selection_scores[model] >= F1_TARGETS[model]
        and resource_pass(frozen["candidates"][frozen["models"][model]])
        for model in thresholds
    }
    development_ok["M1"] &= selection_scores["M1"] - selection_scores["B1"] >= MIN_GAIN
    candidate = next(
        (
            model
            for model in ("M1", "B1")
            if development_ok[model] and policy_pass(metrics["policy"][model])
        ),
        None,
    )
    metrics["decision"] = {
        "development_quality_and_resources": development_ok,
        "offline_candidate_before_test": candidate,
    }
    save_json(
        output / "development.json", {key: value for key, value in metrics.items() if key != "test"}
    )

    test = read_samples(data, "test", labels)
    all_dev = [row for rows in splits.values() for row in rows]
    exact, near, groups = audit_holdout(all_dev, test)
    metrics["test_overlap"] = {"exact": int(exact.sum()), "exact_or_near": int(near.sum())}
    test_truth = label_indices(test, labels)
    probabilities = {}
    for model, artifact in frozen["models"].items():
        probabilities[model] = predict(joblib.load(output / f"{artifact}.joblib"), test, labels)
    for subset, mask in (
        ("full", np.ones(len(test), dtype=bool)),
        ("without_exact", ~exact),
        ("without_exact_or_near", ~near),
    ):
        truth = test_truth[mask]
        result = {}
        for model, scores_all in probabilities.items():
            name, scores = f"test_{subset}_{model}", scores_all[mask]
            result[model] = classification(diagnostics, name, labels, truth, scores)
            if model in thresholds:
                result[model]["routing"] = routing(
                    diagnostics, name, labels, truth, scores, thresholds[model]
                )
        result["delta_macro_f1"] = result["M1"]["macro_f1"] - result["B1"]["macro_f1"]
        result["bootstrap"] = bootstrap(
            truth,
            probabilities["B1"][mask].argmax(axis=1),
            probabilities["M1"][mask].argmax(axis=1),
            groups[mask],
            len(labels),
        )
        metrics["test"][subset] = result

    primary = metrics["test"]["without_exact"]
    metrics["decision"]["offline_gate_passed"] = bool(
        candidate
        and primary[candidate]["macro_f1"] >= F1_TARGETS[candidate]
        and (candidate != "M1" or primary["delta_macro_f1"] >= MIN_GAIN)
        and policy_pass(primary[candidate]["routing"])
    )
    save_json(output / "metrics.json", metrics)
    print(f"Evaluated frozen models. Report: {output / 'metrics.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.manifest, args.output)


if __name__ == "__main__":
    main()
