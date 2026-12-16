"""Model artifact and routing for the local BANKING77 service."""

import hashlib
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from sklearn.pipeline import Pipeline

DEFAULT_ARTIFACT = Path("artifacts/hw_4/m1.joblib")
MANUAL_QUEUE = "manual_review"
MANUAL_INTENTS = {
    "lost_or_stolen_card",
    "compromised_card",
    "card_payment_not_recognised",
}


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass(frozen=True)
class Router:
    pipeline: Pipeline
    threshold: float | None
    queues: dict[str, str]
    model_version: str
    policy_version: str
    mapping_version: str

    def predict(self, text: str) -> dict:
        scores = self.pipeline.predict_proba([text])[0]
        index = int(scores.argmax())
        intent = str(self.pipeline.classes_[index])
        score = float(scores[index])
        queue = self.queues[intent]
        if self.threshold is None or score < self.threshold:
            queue = MANUAL_QUEUE
        return {
            "intent": intent,
            "score": score,
            "needs_review": queue == MANUAL_QUEUE,
            "queue_id": queue,
            "model_version": self.model_version,
            "policy_version": self.policy_version,
            "mapping_version": self.mapping_version,
        }


def load_router(path: Path) -> Router:
    # Joblib artifacts must come from the project's own training command.
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        bundle = joblib.load(stream)
    if bundle["format_version"] != 1:
        raise ValueError("Unsupported artifact format")
    queues = bundle["queues"]
    threshold = bundle["threshold"]
    pipeline = bundle["pipeline"]
    if (
        len(queues) != 77
        or set(queues) != set(pipeline.classes_)
        or any(queues.get(intent) != MANUAL_QUEUE for intent in MANUAL_INTENTS)
        or (threshold is not None and not 0 <= threshold <= 1)
    ):
        raise ValueError("Invalid routing configuration")
    router = Router(
        pipeline=pipeline,
        threshold=threshold,
        queues=queues,
        model_version=f"{bundle.get('model', 'b1')}-{digest[:12]}",
        policy_version=bundle["policy_version"],
        mapping_version=bundle["mapping_version"],
    )
    router.predict("When will my card arrive?")
    return router


def save_bundle(path: Path, bundle: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        joblib.dump(bundle, temporary_path, compress=3)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
