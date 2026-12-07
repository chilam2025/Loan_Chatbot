"""Measure decision latency (the brief's Y) against a running API.

Each run is one synthetic applicant who answers whatever question the backend
asks next, as the chatbot does, until the questionnaire is complete. Then
``POST /submit`` is timed: the interval between the applicant's final input
and the Approve/Decline response. The time to get each next question is also
recorded, because the adaptive questionnaire runs the model before every
question. With the fixed questionnaire the same loop asks all eight.

    uv run --project backend benchmark-latency --runs 100

Start the API first (see README). Results are printed and, with ``--output``,
written as JSON for the report.
"""

import argparse
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "http://127.0.0.1:8000/api/v1"
PINCODES = ["110001", "400001", "560002", "600001", "700001", "500001", "302001", "226001"]


def _call(method: str, url: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return ordered[index]


def _applicant(rng: random.Random) -> dict:
    """Answers to every question either questionnaire can ask."""

    price = rng.randrange(50_000, 300_000, 1_000)
    return {
        "age": rng.randint(18, 60),
        "pincode": rng.choice(PINCODES),
        "vehicle_type": "MC",
        "vehicle_price": price,
        "loan_amount": int(price * rng.uniform(0.5, 0.95)),
        "past_loans_active": rng.choice(["PAST_LOANS_ACTIVE", "NO_PAST_LOANS"]),
        "employment_type": rng.choice(["SAL", "SEP", "AGR", "NREGI"]),
        "net_salary": rng.randrange(10_000, 80_000, 1_000),
    }


def _summary(values: list[float]) -> dict:
    return {
        "median_ms": round(statistics.median(values), 1),
        "p95_ms": round(_percentile(values, 0.95), 1),
        "max_ms": round(max(values), 1),
    }


def run(base_url: str, runs: int, seed: int) -> dict:
    rng = random.Random(seed)
    submit_ms: list[float] = []
    step_ms: list[float] = []
    questions: list[int] = []
    outcomes = {"APPROVED": 0, "DECLINED": 0}
    adaptive = False

    for _ in range(runs):
        answers = _applicant(rng)
        application = _call(
            "POST", f"{base_url}/applications", {"locale": "en-IN", "consent_to_data_processing": True}
        )["application_id"]
        state = _call("GET", f"{base_url}/applications/{application}/next-question")
        adaptive = adaptive or bool(state.get("adaptive"))
        asked = 0
        while state.get("question"):
            question = state["question"]
            question_id = question["question_id"]
            if question_id == "vehicle":
                value = rng.choice([choice["value"] for choice in question["choices"]
                                    if choice.get("group") in (None, "MC")]
                                   or [question["choices"][0]["value"]])
            else:
                value = answers[question_id]
            started = time.perf_counter()
            state = _call(
                "PATCH",
                f"{base_url}/applications/{application}/answers",
                {"answers": [{"question_id": question_id, "value": value}]},
            )
            step_ms.append((time.perf_counter() - started) * 1000)
            asked += 1
        questions.append(asked)

        started = time.perf_counter()
        decision = _call("POST", f"{base_url}/applications/{application}/submit")
        submit_ms.append((time.perf_counter() - started) * 1000)
        outcomes[decision["decision"]] += 1

    return {
        "runs": runs,
        "adaptive_questionnaire": adaptive,
        "measure": "POST /submit round trip: final input to Approve/Decline response",
        **_summary(submit_ms),
        "answer_to_next_question": _summary(step_ms),
        "questions_asked": {
            "mean": round(statistics.mean(questions), 2),
            "min": min(questions),
            "max": max(questions),
        },
        "outcomes": outcomes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.base_url, args.runs, args.seed)
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
