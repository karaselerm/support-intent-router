"""Fit the B1 or M1 demonstration model using the fixed HW2 development splits."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from hw_4.model import DEFAULT_ARTIFACT, MANUAL_INTENTS, MANUAL_QUEUE, normalize, save_bundle

DEFAULT_DATA = Path("data/raw/banking77/train.csv")
DEFAULT_MANIFEST = Path("hw_2/split_manifest.csv")
TRAIN_SHA256 = "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"
MIN_PRECISION = 0.95


def development_splits(data: Path, manifest: Path) -> dict[str, list[tuple[str, str]]]:
    with data.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != TRAIN_SHA256:
            raise ValueError("Use the BANKING77 train.csv revision pinned in hw_2/README.md")
    with data.open(encoding="utf-8", newline="") as stream:
        rows = [(row["text"], row["category"]) for row in csv.DictReader(stream)]
    splits = defaultdict(list)
    with manifest.open(encoding="utf-8", newline="") as stream:
        for item in csv.DictReader(stream):
            source, index = item["sample_id"].split(":")
            if source != "train" or not 1 <= int(index) <= len(rows):
                raise ValueError(f"Unknown training record in {manifest}")
            splits[item["split"]].append(rows[int(index) - 1])
    return dict(splits)


def fit_policy(pipeline, texts: tuple[str, ...], labels: tuple[str, ...]) -> dict:
    ranked = []
    for probabilities, label in zip(pipeline.predict_proba(texts), labels, strict=True):
        index = int(probabilities.argmax())
        predicted = pipeline.classes_[index]
        if predicted not in MANUAL_INTENTS:
            ranked.append((float(probabilities[index]), predicted == label))

    accepted = correct = 0
    selected = {"threshold": None, "accepted": 0, "correct": 0}
    for score, ties in groupby(sorted(ranked, reverse=True), key=lambda row: row[0]):
        for _, is_correct in ties:
            accepted += 1
            correct += int(is_correct)
        if correct / accepted >= MIN_PRECISION:
            selected = {"threshold": score, "accepted": accepted, "correct": correct}
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model", choices=["b1", "m1"], default="m1")
    parser.add_argument("--artifact", type=Path)
    args = parser.parse_args()

    if args.artifact is None:
        args.artifact = (
            DEFAULT_ARTIFACT if args.model == "m1" else DEFAULT_ARTIFACT.with_name("router.joblib")
        )
    splits = development_splits(args.data, args.manifest)
    fit_texts, fit_labels = zip(*splits["fit"], strict=True)
    policy_texts, policy_labels = zip(*splits["policy"], strict=True)
    word = TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), max_features=30_000)
    features = word
    if args.model == "m1":
        word.set_params(dtype=np.float32)
        char = TfidfVectorizer(
            preprocessor=normalize,
            analyzer="char",
            ngram_range=(3, 5),
            max_features=50_000,
            dtype=np.float32,
        )
        features = FeatureUnion([("word", word), ("char", char)])
    pipeline = make_pipeline(
        features,
        LogisticRegression(C=2 if args.model == "m1" else 1, solver="lbfgs", max_iter=2_000),
    )
    pipeline.fit(fit_texts, fit_labels)
    if len(pipeline.classes_) != 77:
        raise ValueError("Expected 77 BANKING77 topics in the fit split")
    policy = fit_policy(pipeline, policy_texts, policy_labels)
    queues = {
        str(intent): MANUAL_QUEUE if intent in MANUAL_INTENTS else f"demo.{intent}"
        for intent in pipeline.classes_
    }
    save_bundle(
        args.artifact,
        {
            "format_version": 1,
            "model": args.model,
            "pipeline": pipeline,
            "threshold": policy["threshold"],
            "queues": queues,
            "policy_version": "demo-precision-95-v1",
            "mapping_version": "demo-banking77-v1",
        },
    )
    print(json.dumps({"artifact": str(args.artifact), "policy_rows": len(policy_labels), **policy}))


if __name__ == "__main__":
    main()
