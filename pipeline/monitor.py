"""Watch the channel and send WhatsApp alerts.

Runs every few hours. Sends: go-live confirmations, subscriber/view/watch-hour
milestones, revenue milestones, spikes in watch time or average view
duration, and an optional daily digest. Each alert is sent once.

Timing: go-live checks and subscriber/view counts use the Data API (minutes
behind). Watch time, view duration and revenue come from YouTube Analytics,
which runs 2-3 days behind, so those alerts describe a day or two ago.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from . import notify, state as st, youtube


def _cross(kind, value, thresholds, state, fmt):
    hit = state["milestones_hit"].setdefault(kind, [])
    new = [t for t in thresholds if value >= t and t not in hit]
    for t in new:
        hit.append(t)
    return [fmt(max(new))] if new else []  # one message even if several thresholds passed at once


def check_live(state, now, out):
    due = [v for v in state["videos"] if v.get("status") == "scheduled"
           and datetime.strptime(v["publish_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) <= now]
    if not due:
        return
    info = youtube.video_status([v["id"] for v in due])
    for v in due:
        it = info.get(v["id"])
        late = now - datetime.strptime(v["publish_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        if it is None:
            v["status"] = "missing"
            out.append(f"Not on the channel any more (deleted?): {v['title']}")
        elif it["status"].get("privacyStatus") == "public":
            v["status"] = "live"
            out.append(f"Live now: {v['title']}\nhttps://youtu.be/{v['id']}")
        elif late > timedelta(hours=2):
            v["status"] = "stuck"
            out.append(f"Should be live but is {it['status'].get('privacyStatus')}: {v['title']}\n"
                       f"Check it in Studio: https://studio.youtube.com/video/{v['id']}/edit")


def check_counts(state, cfg, out):
    ms = cfg["alerts"]["milestones"]
    cs = youtube.channel_stats()
    out += _cross("subscribers", cs["subscribers"], ms["subscribers"], state,
                  lambda t: f"Milestone: {t:,} subscribers (now {cs['subscribers']:,})")
    out += _cross("total_views", cs["views"], ms["total_views"], state,
                  lambda t: f"Milestone: {t:,} total views (now {cs['views']:,})")
    live = [v for v in state["videos"] if v.get("status") == "live"][-50:]
    info = youtube.video_status([v["id"] for v in live])
    for v in live:
        views = int(info.get(v["id"], {}).get("statistics", {}).get("viewCount", 0))
        hit = state["video_milestones"].setdefault(v["id"], [])
        new = [t for t in ms["video_views"] if views >= t and t not in hit]
        if new:
            hit += new
            out.append(f"{max(new):,} views on: {v['title']}")
    state["last_counts"] = cs
    return cs


def check_analytics(state, cfg, today, out):
    a = cfg["alerts"]
    start = (today - timedelta(days=400)).isoformat()
    rows = youtube.daily_report(start, today.isoformat(),
                                "views,estimatedMinutesWatched,averageViewDuration,subscribersGained")
    rows = [r for r in rows if r.get("estimatedMinutesWatched") is not None]
    if not rows:
        return {}
    cutoff = (today - timedelta(days=365)).isoformat()
    hours_365 = sum(float(r["estimatedMinutesWatched"]) for r in rows if r["day"] >= cutoff) / 60
    progress = (f"about {hours_365:,.0f} of the 4,000 needed for ad revenue" if hours_365 < 4000
                else f"about {hours_365:,.0f}; the 4,000-hour bar for ad revenue is met")
    out += _cross("watch_hours_365d", hours_365, a["milestones"]["watch_hours_365d"], state,
                  lambda t: f"Milestone: {t:,} watch hours in the last 365 days ({progress})")
    # spikes: the newest day with data against the 14 days before it
    last, prev = rows[-1], rows[-15:-1]
    if len(prev) >= 7:
        sent = state["alerts_sent"].setdefault("spikes", [])
        for metric, label in (("estimatedMinutesWatched", "watch time"), ("averageViewDuration", "average view duration")):
            base = statistics.median(float(r[metric]) for r in prev)
            val = float(last[metric])
            key = f"{last['day']}:{metric}"
            if base > 0 and val / base >= a["spike"]["ratio"] and key not in sent and \
                    float(last["estimatedMinutesWatched"]) >= a["spike"]["min_minutes"]:
                sent.append(key)
                shown = f"{val / 60:,.0f} h" if metric == "estimatedMinutesWatched" else f"{val / 60:,.0f} min"
                out.append(f"Spike in {label} on {last['day']}: {shown}, {val / base:.1f}x the 14-day median")
    summary = {"watch_hours_365d": round(hours_365), "last_day": last["day"],
               "last_day_views": int(last["views"]), "last_day_avg_view_min": round(float(last["averageViewDuration"]) / 60)}
    try:  # revenue only exists once the channel is monetized
        rev = youtube.daily_report(start, today.isoformat(), "estimatedRevenue", dimensions="day")
        total = sum(float(r["estimatedRevenue"]) for r in rev)
        out += _cross("revenue_usd_total", total, a["milestones"]["revenue_usd_total"], state,
                      lambda t: f"Revenue milestone: ${t:,} estimated (total ${total:,.2f})")
        summary["revenue_7d"] = round(sum(float(r["estimatedRevenue"]) for r in rev[-7:]), 2)
    except Exception:
        pass
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-analytics", action="store_true")
    a = ap.parse_args(argv)
    missing = youtube.missing_credentials()
    if missing:
        msg = "YouTube secrets not set: " + ", ".join(missing)
        if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":  # a manual run is a login test
            print(msg + ". Add them under Settings > Secrets and variables > Actions; "
                  "the names must match exactly.", file=sys.stderr)
            return 1
        print(msg + "; nothing to monitor yet.")  # scheduled runs stay quiet until setup is done
        return 0
    cfg = st.load_config()
    state = st.load()
    now = datetime.now(timezone.utc)
    tz = ZoneInfo(cfg["alerts"].get("timezone", "Asia/Kuwait"))
    today = now.astimezone(tz).date()
    out = []
    from google.auth.exceptions import RefreshError
    try:
        check_live(state, now, out)
        cs = check_counts(state, cfg, out)
    except RefreshError as e:
        print(youtube.login_help(e), file=sys.stderr)
        return 1
    print(f"Signed in to YouTube as {cs['title']}: {cs['subscribers']:,} subscribers, "
          f"{cs['views']:,} views, {cs['videos']} videos")
    summary = {}
    if a.force_analytics or state.get("last_analytics_date") != today.isoformat():
        summary = check_analytics(state, cfg, today, out)
        state["last_analytics_date"] = today.isoformat()
        state["last_summary"] = summary
    for msg in out:
        notify.send(msg)
    a_cfg = cfg["alerts"]
    if a_cfg.get("daily_digest") and state.get("last_digest_date") != today.isoformat() \
            and now.astimezone(tz).hour >= int(a_cfg.get("digest_hour_local", 9)):
        s = state.get("last_summary") or {}
        prev = state.get("digest_prev_subs", cs["subscribers"])
        lines = [f"Daily update: {cs['subscribers']:,} subscribers ({cs['subscribers'] - prev:+,}), "
                 f"{cs['views']:,} views, {cs['videos']} videos"]
        if s:
            lines.append(f"Watch hours (365 days): {s['watch_hours_365d']:,} of 4,000. "
                         f"{s['last_day']}: {s['last_day_views']:,} views, avg {s['last_day_avg_view_min']} min")
        if "revenue_7d" in s:
            lines.append(f"Estimated revenue, last 7 days of data: ${s['revenue_7d']:,.2f}")
        notify.send("\n".join(lines))
        state["last_digest_date"] = today.isoformat()
        state["digest_prev_subs"] = cs["subscribers"]
    st.save(state)
    print(f"{len(out)} alert(s) sent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
