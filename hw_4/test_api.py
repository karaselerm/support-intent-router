"""Contract checks with the trained artifact and simulated failures."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from hw_4.api import app
from hw_4.model import MANUAL_QUEUE, Router


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = cls.enterClassContext(TestClient(app))

    def test_demo(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("text/html", page.headers["content-type"])
        self.assertIn("/predict", page.text)

    def test_prediction(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        ready = self.client.get("/ready")
        self.assertEqual(ready.status_code, 200, ready.text)
        response = self.client.post("/predict", json={"text": "When will my card arrive?"})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["intent"], "card_delivery_estimate")
        self.assertEqual(result["queue_id"], "demo.card_delivery_estimate")
        self.assertFalse(result["needs_review"])
        self.assertEqual(result["model_version"], ready.json()["model_version"])
        self.assertTrue(result["policy_version"] and result["mapping_version"])

    def test_manual_review(self):
        for text, above_threshold in [("I lost my card", True), ("?", False)]:
            with self.subTest(text=text):
                result = self.client.post("/predict", json={"text": text}).json()
                self.assertEqual(result["score"] >= app.state.router.threshold, above_threshold)
                self.assertTrue(result["needs_review"])
                self.assertEqual(result["queue_id"], MANUAL_QUEUE)

    def test_validation(self):
        self.assertEqual(self.client.post("/predict", json={"text": "a" * 2000}).status_code, 200)
        for body in [
            {},
            {"text": "  "},
            {"text": 1},
            {"text": "a" * 2001},
            {"text": "private", "extra": 1},
        ]:
            with self.subTest(keys=body.keys()):
                response = self.client.post("/predict", json=body)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["detail"]["queue_id"], MANUAL_QUEUE)
                self.assertNotIn("private", response.text)

    def test_inference_failure(self):
        with (
            patch.object(Router, "predict", side_effect=ValueError("private")),
            self.assertLogs("uvicorn.error", level="ERROR") as logs,
        ):
            response = self.client.post("/predict", json={"text": "private"})
        self.assertEqual(response.status_code, 503)
        self.assertTrue(response.json()["detail"]["needs_review"])
        self.assertNotIn("private", response.text + str(logs.output))


class StartupTest(unittest.TestCase):
    def test_missing_model(self):
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, ROUTER_ARTIFACT=str(Path(directory) / "missing.joblib")),
            self.assertLogs("uvicorn.error", level="ERROR"),
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/ready").status_code, 503)
            response = client.post("/predict", json={"text": "Hello"})
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["detail"]["queue_id"], MANUAL_QUEUE)
