"""Small JSON state file the workflows commit back to the repo."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "state" / "state.json"

DEFAULT = {"calendar_index": 0, "videos": [], "milestones_hit": {}, "video_milestones": {},
           "alerts_sent": {}, "last_analytics_date": None, "last_digest_date": None}


def load():
    if STATE.exists():
        data = json.loads(STATE.read_text())
        return {**DEFAULT, **data}
    return json.loads(json.dumps(DEFAULT))


def save(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def load_config():
    import yaml
    return yaml.safe_load(open(ROOT / "config" / "channel.yaml"))
