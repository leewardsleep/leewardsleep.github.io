"""Offline self-test of the upload/monitor/alert logic with a fake YouTube.
No network and no credentials needed.

    python tools/selftest.py
"""
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import metadata, monitor, notify, produce, state as st, youtube  # noqa: E402

sent = []
notify.send = lambda text: sent.append(text) or True


def fake_reports(days, minutes_fn, revenue=True):
    today = datetime.now(timezone.utc).date()

    def report(start, end, metrics, dimensions="day", filters=None):
        rows = []
        for i in range(days, 0, -1):
            d = (today - timedelta(days=i + 2)).isoformat()  # analytics lag
            if metrics == "estimatedRevenue":
                if not revenue:
                    raise RuntimeError("403 monetary scope")
                rows.append({"day": d, "estimatedRevenue": 0.9})
            else:
                m = minutes_fn(i)
                rows.append({"day": d, "views": int(m / 30), "estimatedMinutesWatched": m,
                             "averageViewDuration": 1800 if i > 1 else 4200, "subscribersGained": 3})
        return rows
    return report


def main():
    tmp = Path(tempfile.mkdtemp())
    st.STATE = tmp / "state.json"
    real_cfg = st.load_config

    def cfg_digest_any_hour():  # the digest normally waits for 9 am Kuwait; test it at any hour
        c = real_cfg()
        c["alerts"]["digest_hour_local"] = 0
        return c
    st.load_config = cfg_digest_any_hour
    os.environ.update({"YT_CLIENT_ID": "x", "YT_CLIENT_SECRET": "y", "YT_REFRESH_TOKEN": "z"})
    now = datetime.now(timezone.utc)

    # next_slot: never inside 6 h, skips taken slots
    slots = [{"weekday": "MON", "time": "20:00"}, {"weekday": "THU", "time": "20:00"}]
    s1 = produce.next_slot(now, slots, set())
    s2 = produce.next_slot(now, slots, {s1.strftime("%Y-%m-%dT%H:%M:%SZ")})
    assert s1 >= now + timedelta(hours=6) and s2 > s1 and s1.weekday() in (0, 3) and s2.weekday() in (0, 3)

    # a video whose slot passed 30 min ago and is now public, one stuck 3 h late
    state = st.load()
    past = (now - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    late = (now - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    state["videos"] = [{"id": "AAA", "title": "Rain A", "publish_at": past, "status": "scheduled"},
                       {"id": "BBB", "title": "Rain B", "publish_at": late, "status": "scheduled"}]
    st.save(state)
    youtube.video_status = lambda ids: {
        "AAA": {"status": {"privacyStatus": "public"}, "statistics": {"viewCount": "12500"}},
        "BBB": {"status": {"privacyStatus": "private"}, "statistics": {"viewCount": "0"}}}
    youtube.channel_stats = lambda: {"id": "C", "title": "T", "subscribers": 1040, "views": 52000, "videos": 9}
    youtube.daily_report = fake_reports(400, lambda i: 2000 if i > 1 else 6000)
    monitor.main(["--force-analytics"])
    text = "\n".join(sent)
    for must in ("Live now: Rain A", "Should be live but is private: Rain B", "1,000 subscribers",
                 "50,000 total views", "10,000 views on: Rain A", "watch hours", "Spike in watch time",
                 "Spike in average view duration", "Revenue milestone", "Daily update"):
        assert must in text, f"missing alert: {must}\n---\n{text}"
    n1 = len(sent)
    monitor.main(["--force-analytics"])  # nothing new: every alert is sent once
    assert len(sent) == n1, sent[n1:]

    # not monetized yet: revenue errors are ignored
    youtube.daily_report = fake_reports(30, lambda i: 100, revenue=False)
    st.save({**st.load(), "milestones_hit": {}})
    monitor.main(["--force-analytics"])

    # WhatsApp template text can't carry new lines
    assert "\n" not in notify._template_safe("a\nb\n\nc") and "    " not in notify._template_safe("a      b")

    # titles stay within YouTube's 100 characters for every scene
    from engine.render import load_scenes
    from engine.mix import Mix
    cfg = st.load_config()
    for sid, sc in load_scenes().items():
        for seed in range(20):
            stats = Mix(sc, seed, calibrate=False).describe()
            m = metadata.build(sid, sc, stats, 10, cfg["channel"])
            assert len(m["title"]) <= 100 and len(",".join(m["tags"])) <= 500, m["title"]
            assert ("No Thunder" in m["title"]) != any(s["type"] == "thunder" for s in stats["stems"])
    print(f"selftest passed: {len(sent)} alerts checked, titles valid for {len(load_scenes())} scenes x 20 seeds")


if __name__ == "__main__":
    main()
