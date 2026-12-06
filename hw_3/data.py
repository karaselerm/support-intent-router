"""Load the pinned BANKING77 snapshot and the HW2 development split."""

import csv
import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/raw/banking77"
DEFAULT_MANIFEST = ROOT / "hw_2/split_manifest.csv"
DEFAULT_OUTPUT = ROOT / "artifacts/hw_3"
SOURCE_INFO = ROOT / "hw_2/summary.json"
SPLIT_SIZES = {"fit": 6000, "selection": 2003, "policy": 1996}
MANUAL_INTENTS = (
    "lost_or_stolen_card",
    "compromised_card",
    "card_payment_not_recognised",
)
TARGET_PRECISION = 0.95
TARGET_COVERAGE = 0.50


@dataclass(frozen=True)
class Sample:
    id: str
    text: str
    intent: str


def normalize(text: str) -> str:
    """Apply the same text normalization used to identify duplicates in HW2."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_path(data: Path, name: str) -> Path:
    checksums = json.loads(SOURCE_INFO.read_text(encoding="utf-8"))["source"]["sha256"]
    path = data / name
    if digest(path) != checksums[name]:
        raise ValueError(f"{path} differs from the BANKING77 snapshot pinned in HW2")
    return path


def read_labels(data: Path) -> list[str]:
    path = verified_path(data, "categories.json")
    labels = sorted(json.loads(path.read_text(encoding="utf-8")))
    if len(set(labels)) != 77:
        raise ValueError(f"Expected 77 unique intents in {path}")
    return labels


def read_samples(data: Path, split: str, labels: list[str]) -> list[Sample]:
    path = verified_path(data, f"{split}.csv")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["text", "category"]:
            raise ValueError(f"Unexpected columns in {path}")
        samples = [
            Sample(f"{split}:{number:05}", row["text"], row["category"])
            for number, row in enumerate(reader, start=1)
        ]
    expected_size = {"train": 10_003, "test": 3080}[split]
    if len(samples) != expected_size or {sample.intent for sample in samples} != set(labels):
        raise ValueError(f"Unexpected sample count or labels in {path}")
    if any(not normalize(sample.text) for sample in samples):
        raise ValueError(f"Empty sample in {path}")
    return samples


def read_development(data: Path, manifest: Path, labels: list[str]) -> dict[str, list[Sample]]:
    source = {sample.id: sample for sample in read_samples(data, "train", labels)}
    splits: dict[str, list[Sample]] = {split: [] for split in SPLIT_SIZES}
    group_splits: dict[str, str] = {}
    seen_ids, seen_keys = set(), set()
    with manifest.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["sample_id", "text_group", "split"]:
            raise ValueError(f"Unexpected columns in {manifest}")
        for row in reader:
            sample = source.get(row["sample_id"])
            split, group = row["split"], row["text_group"]
            if sample is None or group not in source or split not in splits:
                raise ValueError(f"Unknown sample, group or split in {manifest}")
            key = normalize(sample.text)
            if sample.id in seen_ids or key in seen_keys:
                raise ValueError(f"Duplicate sample in {manifest}: {sample.id}")
            if group_splits.setdefault(group, split) != split:
                raise ValueError(f"Group appears in more than one split: {group}")
            splits[split].append(sample)
            seen_ids.add(sample.id)
            seen_keys.add(key)

    if {split: len(rows) for split, rows in splits.items()} != SPLIT_SIZES:
        raise ValueError(f"Unexpected split sizes in {manifest}")
    if any({sample.intent for sample in rows} != set(labels) for rows in splits.values()):
        raise ValueError(f"Every split in {manifest} must cover all 77 intents")
    return splits


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
