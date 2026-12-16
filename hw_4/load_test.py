"""Replay BANKING77 examples over HTTP at fixed request rates."""

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from threading import Event, Thread, local

import numpy as np

from hw_4.train import DEFAULT_DATA, DEFAULT_MANIFEST, development_splits

CLIENT_TIMEOUT = 1.0
CLIENT_WORKERS = 32
CLIENT = local()


def send(host: str, port: int, payload: bytes, scheduled_at: float) -> tuple[str, float]:
    if not hasattr(CLIENT, "connection"):
        CLIENT.connection = HTTPConnection(host, port, timeout=CLIENT_TIMEOUT)
    connection = CLIENT.connection
    try:
        connection.request("POST", "/predict", payload, {"Content-Type": "application/json"})
        response = connection.getresponse()
        body = response.read()
        status = str(response.status)
        if response.status == 200:
            result = json.loads(body)
            if (
                not isinstance(result, dict)
                or not {
                    "intent",
                    "score",
                    "needs_review",
                    "queue_id",
                    "model_version",
                    "policy_version",
                    "mapping_version",
                }
                <= result.keys()
            ):
                status = "invalid_response"
    except (TimeoutError, OSError, HTTPException, ValueError):
        connection.close()
        status = "client_error"
    return status, (time.monotonic() - scheduled_at) * 1_000


def sample_memory(pid: int, stop: Event, samples: list[int]) -> None:
    while True:
        output = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=False
        ).stdout.strip()
        if output:
            samples.append(int(output))
        if stop.wait(1):
            return


def run_phase(
    host: str,
    port: int,
    pid: int | None,
    payloads: list[bytes],
    rate: int,
    seconds: int,
) -> dict:
    stop = Event()
    samples = []
    sampler = Thread(target=sample_memory, args=(pid, stop, samples)) if pid else None
    if sampler:
        sampler.start()
    try:
        with ThreadPoolExecutor(max_workers=CLIENT_WORKERS) as pool:
            start = time.monotonic()
            futures = []
            for index in range(rate * seconds):
                scheduled_at = start + index / rate
                time.sleep(max(0, scheduled_at - time.monotonic()))
                payload = payloads[index % len(payloads)]
                futures.append(pool.submit(send, host, port, payload, scheduled_at))
            results = [future.result() for future in futures]
        elapsed = max(seconds, time.monotonic() - start)
    finally:
        stop.set()
        if sampler:
            sampler.join()
    statuses = Counter(status for status, _ in results)
    successes = statuses["200"]
    latencies = [ms for status, ms in results if status == "200"]
    percentiles = (50, 95, 99)
    return {
        "target_rps": rate,
        "scheduled_seconds": seconds,
        "requests": len(results),
        "responses": dict(statuses),
        "error_pct": round(100 * (len(results) - successes) / len(results), 3),
        "successful_rps": round(successes / elapsed, 3),
        "latency_ms": {
            f"p{p}": round(float(np.percentile(latencies, p)), 3) if latencies else None
            for p in percentiles
        },
        "peak_sampled_rss_mib": round(max(samples) / 1024, 2) if samples else None,
    }


def payload(text: str) -> bytes:
    return json.dumps({"text": text}, ensure_ascii=False).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--pid", type=int, help="Uvicorn worker PID for RSS sampling with ps")
    parser.add_argument("--seconds", type=int, default=60, help="Duration of each recorded phase")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error("--seconds must be positive")

    connection = HTTPConnection(args.host, args.port, timeout=CLIENT_TIMEOUT)
    try:
        connection.request("GET", "/ready")
        response = connection.getresponse()
        if response.status != 200:
            parser.error(f"GET /ready returned {response.status}")
        model_version = json.load(response)["model_version"]
    finally:
        connection.close()

    texts = [
        text.strip() for text, _ in development_splits(DEFAULT_DATA, DEFAULT_MANIFEST)["selection"]
    ]
    random.Random(42).shuffle(texts)
    normal = [payload(text) for text in texts]
    long = [
        payload(((text + " ") * (1_999 // (len(text) + 1) + 1))[:1_999] + ".") for text in texts
    ]
    run_phase(args.host, args.port, None, normal, 20, 5)
    report = {
        "model_version": model_version,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "client_workers": CLIENT_WORKERS,
        "client_socket_timeout_seconds": CLIENT_TIMEOUT,
        "warmup": {"target_rps": 20, "seconds": 5},
        "phases": {},
    }
    for name, rate, requests in (
        ("steady", 5, normal),
        ("burst", 20, normal),
        ("long_text_burst", 20, long),
    ):
        report["phases"][name] = run_phase(
            args.host, args.port, args.pid, requests, rate, args.seconds
        )
        print(f"Finished {name}", file=sys.stderr)
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
