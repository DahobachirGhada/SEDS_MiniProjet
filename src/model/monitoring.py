"""Logging of the app's predictions and user feedback.

Every event is written to logs/predictions.jsonl. Events are also sent to W&B
when the app runs with WANDB_MONITORING=1 (after `wandb login`) or with a
WANDB_API_KEY secret. Each Yes/No vote is sent with the inputs and the
prediction it is about (W&B table "feedback"). A logging problem never stops
a prediction or a vote: the user gets a short message instead.

Optional settings: WANDB_ENTITY, WANDB_PROJECT, WANDB_BASE_URL.

Status lines start with "[monitoring]" and go to the console (Render logs):
the W&B settings at startup, whether the W&B run opened (with its link or
the reason it failed), then one line per prediction and per vote.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from src.model.predict import load_model, reference

log = logging.getLogger("monitoring")
if not log.handlers:  # print our status lines even if the app sets up no logging
    _handler = logging.StreamHandler(sys.stdout)  # flushed after every line
    _handler.setFormatter(logging.Formatter("[monitoring] %(levelname)s %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
    log.propagate = False
LOG_FILE = Path(__file__).resolve().parents[2] / "logs" / "predictions.jsonl"
PROJECT = os.getenv("WANDB_PROJECT") or "seds-mini-project"
ENTITY = os.getenv("WANDB_ENTITY") or None   # None = the account's default team
WINDOW = 50                                  # recent predictions compared with the dataset
COLUMNS = ["time", "id", "age", "height", "gender", "sport", "country", "n_events",
           "label", "confidence", "latency_ms"]
FEEDBACK_COLUMNS = COLUMNS + ["vote"]
KEEP = 500                                   # predictions remembered for their feedback
RETRY_S = 300                                # wait before trying W&B again after a failure

_lock = threading.Lock()
_recent: deque = deque(maxlen=WINDOW)
_feedback = {"up": 0, "down": 0}
_events: dict = {}                           # prediction id -> its logged event
_state: dict = {"run": None, "failed_at": None}


def wandb_enabled() -> bool:
    return bool(os.getenv("WANDB_API_KEY")) or os.getenv("WANDB_MONITORING") == "1"


def _startup_report() -> None:
    if not wandb_enabled():
        log.info("W&B is off: WANDB_API_KEY is not set (events are only saved to %s).",
                 LOG_FILE.name)
        return
    log.info("W&B is on: base_url=%s entity=%s project=%s (the run opens at the first "
             "prediction).", os.getenv("WANDB_BASE_URL") or "(not set: W&B default)",
             ENTITY or "(account default)", PROJECT)
    if ENTITY and len(ENTITY) > 64:
        log.warning("WANDB_ENTITY is %d characters long; W&B accepts at most 64. Use the "
                    "team name exactly as in the W&B project URL, or remove WANDB_ENTITY.",
                    len(ENTITY))


_startup_report()


def _run():
    """Open the monitoring run at the first event, then reuse it."""
    failed_at = _state["failed_at"]
    if _state["run"] is None and (failed_at is None or time.time() - failed_at > RETRY_S):
        try:
            import wandb

            log.info("Opening the W&B run (entity=%s, project=%s)...",
                     ENTITY or "(account default)", PROJECT)

            run = wandb.init(entity=ENTITY, project=PROJECT, name="app-monitoring",
                             job_type="inference", settings=wandb.Settings(init_timeout=30))
            model = load_model()
            usual = model["model"].predict_proba(reference()[model["features"]])[:, 1]
            _state["usual_mean"] = float(usual.mean())
            run.summary["dataset_mean_confidence"] = _state["usual_mean"]
            run.log({"dataset_confidence_distribution": wandb.Histogram(usual)})
            _state["table"] = wandb.Table(columns=COLUMNS, log_mode="INCREMENTAL")
            _state["feedback_table"] = wandb.Table(columns=FEEDBACK_COLUMNS,
                                                   log_mode="INCREMENTAL")
            _state["run"] = run
            _state["failed_at"] = None
            log.info("W&B run opened on %s: %s", run.settings.base_url, run.url)
        except Exception as error:  # wandb missing, no network, wrong key, ...
            _state["failed_at"] = time.time()
            log.error("W&B run could not be opened (next try in %d min): %s: %s",
                      RETRY_S // 60, type(error).__name__, error)
    return _state["run"]


def _save(event: dict) -> None:
    try:
        LOG_FILE.parent.mkdir(exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event) + "\n")
    except OSError as error:
        log.warning("Could not write the local log: %s", error)


def log_prediction(inputs: dict, result: dict, latency_ms: float) -> str:
    """Log one prediction and return its id."""
    prediction_id = uuid.uuid4().hex[:12]
    event = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "id": prediction_id, **inputs, "label": result["label"],
             "confidence": result["confidence"], "latency_ms": round(latency_ms, 1)}
    with _lock:
        _save({"type": "prediction", **event})
        _recent.append(result["confidence"])
        _events[prediction_id] = event
        if len(_events) > KEEP:
            _events.pop(next(iter(_events)))
        if wandb_enabled() and _run():
            import wandb

            try:
                recent_mean = sum(_recent) / len(_recent)
                _state["table"].add_data(*[event.get(c) for c in COLUMNS])
                _state["run"].log({
                    "confidence": result["confidence"],
                    "latency_ms": event["latency_ms"],
                    "recent_mean_confidence": recent_mean,
                    "drift_from_dataset": recent_mean - _state["usual_mean"],
                    "recent_confidence_distribution": wandb.Histogram(list(_recent)),
                    "predictions": _state["table"],
                })
                sent = "sent to W&B"
            except Exception as error:
                sent = "NOT sent to W&B"
                log.warning("Prediction not sent to W&B: %s: %s", type(error).__name__, error)
        else:
            sent = "W&B off" if not wandb_enabled() else "NOT sent to W&B (no run)"
    log.info("prediction %s: %s %s %s -> %s %.3f (%s)", prediction_id, inputs.get("sport"),
             inputs.get("gender"), inputs.get("country"), result["label"],
             result["confidence"], sent)
    return prediction_id


def log_feedback(prediction_id: str, value: str) -> str:
    """Log "up" or "down" for a prediction, with its inputs and output.

    Returns a short message for the user. Never raises.
    """
    if value not in _feedback:
        return "Unknown feedback value."
    with _lock:
        event = _events.pop(prediction_id, {"id": prediction_id})
        row = {**event, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "vote": value}
        _save({"type": "feedback", **row})
        _feedback[value] += 1
        if not wandb_enabled():
            status, message = "W&B off", "saved (W&B is not configured)"
        elif not _run():
            status, message = ("NOT sent to W&B (no run)",
                               "saved locally (W&B could not be reached)")
        else:
            try:
                _state["feedback_table"].add_data(*[row.get(c) for c in FEEDBACK_COLUMNS])
                _state["run"].log({
                    "feedback": _state["feedback_table"],
                    "feedback_up": _feedback["up"], "feedback_down": _feedback["down"],
                    "positive_feedback_rate": _feedback["up"] / sum(_feedback.values())})
                status, message = "sent to W&B", "saved and sent to W&B"
            except Exception as error:
                log.warning("Feedback not sent to W&B: %s: %s", type(error).__name__, error)
                status, message = ("NOT sent to W&B",
                                   "saved locally (W&B could not be reached)")
    log.info("vote %s on prediction %s (%s)", value, prediction_id, status)
    return f"Thank you, your feedback was {message}."
