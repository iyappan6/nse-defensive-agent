
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from config import STATE_FILE

logger = logging.getLogger(__name__)


def load_memory():
    path = Path(STATE_FILE)

    default = {
        "version": 2,
        "last_run": None,
        "previous_status": {},
        "last_bearish_alert": {},
        "last_technical_alert": {},
        "last_corporate_events": {},
    }

    if not path.exists():
        return default

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            return default

        for key, value in default.items():
            data.setdefault(key, value)

        return data

    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Memory load failed: %s", exc)
        return default


def save_memory(memory):
    path = Path(STATE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)

    memory["last_run"] = datetime.now(
        timezone.utc
    ).isoformat()

    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(memory, file, indent=2)

    os.replace(temporary, path)


def should_send_transition(memory, key, new_status):
    previous = memory["previous_status"].get(key)

    memory["previous_status"][key] = new_status

    return previous != new_status


def should_send_daily(memory, category, key, today):
    section = memory.setdefault(category, {})

    if section.get(key) == today:
        return False

    section[key] = today
    return True


def should_send_event(memory, key, event):
    """Suppress duplicate corporate-action notifications."""
    events = memory.setdefault("last_corporate_events", {})

    if events.get(key) == event:
        return False

    events[key] = event
    return True
