"""Logging of the app's predictions and user feedback.

Every event is written to logs/predictions.jsonl. Events are also sent to W&B
when the app runs with WANDB_MONITORING=1 (after `wandb login`) or with a
WANDB_API_KEY secret. Each Yes/No vote is sent with the inputs and the
prediction it is about (W&B table "feedback"). A logging problem never stops
a prediction or a vote: the user gets a short message instead.

Optional settings: WANDB_ENTITY, WANDB_PROJECT.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from src.model.predict import load_model, reference

log = logging.getLogger(__name__)
LOG_FILE = Path(__file__).resolve().parents[2] / "logs" / "predictions.jsonl"
PROJECT = os.getenv("WANDB_PROJECT") or "seds-mini-project"
ENTITY = os.getenv("WANDB_ENTITY") or None   # None = the account's default team
WINDOW = 50                                  # recent predictions compared with the dataset
COLUMNS = ["time", "id", "age", "height", "gender", "sport", "country", "n_events",
           "label", "confidence", "latency_ms"]
FEEDBACK_COLUMNS = COLUMNS + ["vote"]
KEEP = 500                                   # predictions remembered for their feedback

_lock = threading.Lock()
_recent: deque = deque(maxlen=WINDOW)
_feedback = {"up": 0, "down": 0}
_events: dict = {}                           # prediction id -> its logged event
_state: dict = {"run": None, "failed": False}


def wandb_enabled() -> bool:
    return bool(os.getenv("WANDB_API_KEY")) or os.getenv("WANDB_MONITORING") == "1"


def _run():
    """Open the monitoring run at the first event, then reuse it."""
    if _state["run"] is None and not _state["failed"]:
        try:
            import wandb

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
        except Exception as error:  # wandb missing, no network, wrong key, ...
            _state["failed"] = True
            log.warning("W&B monitoring is off: %s", error)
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
            except Exception as error:
                log.warning("Prediction not sent to W&B: %s", error)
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
            return "Thank you, your feedback was saved (W&B is not configured)."
        if not _run():
            return "Thank you, your feedback was saved locally (W&B could not be reached)."
        try:
            _state["feedback_table"].add_data(*[row.get(c) for c in FEEDBACK_COLUMNS])
            _state["run"].log({
                "feedback": _state["feedback_table"],
                "feedback_up": _feedback["up"], "feedback_down": _feedback["down"],
                "positive_feedback_rate": _feedback["up"] / sum(_feedback.values())})
        except Exception as error:
            log.warning("Feedback not sent to W&B: %s", error)
            return "Thank you, your feedback was saved locally (W&B could not be reached)."
    return "Thank you, your feedback was saved and sent to W&B."
