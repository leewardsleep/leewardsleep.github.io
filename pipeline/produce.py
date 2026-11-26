"""Produce the next video end to end: pick the scene, render the 10-hour
master, build the picture and thumbnail, write the metadata, upload it as a
scheduled video and send a WhatsApp confirmation.

    python -m pipeline.produce                 # next scene in the calendar, next free slot
    python -m pipeline.produce --dry-run       # render only, no upload
    python -m pipeline.produce --scene sheltered_cabin --hours 0.1 --dry-run
"""
from __future__ import annotations

import argparse
import json
import shutil
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from engine.render import load_scenes, render_file
from visuals import assemble as va

from . import metadata, notify, state as st, youtube

ROOT = Path(__file__).resolve().parents[1]
DAYS = {"MON": 0, "TUE": 1, "WED": 2, "THU": 3, "FRI": 4, "SAT": 5, "SUN": 6}


def next_slot(now, slots, taken, min_lead_h=6):
    """First publish slot at least min_lead_h ahead that no other video holds."""
    earliest = now + timedelta(hours=min_lead_h)
    for day in range(0, 21):
        d = (now + timedelta(days=day)).date()
        for s in sorted(slots, key=lambda s: (DAYS[s["weekday"]], s["time"])):
            if d.weekday() != DAYS[s["weekday"]]:
                continue
            hh, mm = map(int, s["time"].split(":"))
            t = datetime(d.year, d.month, d.day, hh, mm, tzinfo=timezone.utc)
            iso = t.strftime("%Y-%m-%dT%H:%M:%SZ")
            if t >= earliest and iso not in taken:
                return t
    raise RuntimeError("no free publish slot in the next three weeks")


def local(t, tz):
    return t.astimezone(ZoneInfo(tz)).strftime("%a %d %b, %H:%M")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--hours", type=float)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the rendered files")
    a = ap.parse_args(argv)

    cfg = st.load_config()
    ch, alerts = cfg["channel"], cfg.get("alerts", {})
    if not ch.get("enabled", True) and not a.dry_run:
        print("Production is paused (channel.enabled is false in config/channel.yaml). Nothing rendered.")
        return 0
    tz = alerts.get("timezone", "Asia/Kuwait")
    scenes = load_scenes()
    state = st.load()
    cal = cfg["calendar"]
    scene_id = a.scene or cal[state["calendar_index"] % len(cal)]
    scene = scenes[scene_id]
    hours = a.hours or float(ch.get("video_hours", 10))
    now = datetime.now(timezone.utc)
    seed = a.seed or int(now.strftime("%Y%m%d")) * 100 + state["calendar_index"] % 100
    taken = {v["publish_at"] for v in state["videos"] if v.get("status") in ("scheduled", "live")}
    slot = next_slot(now, ch["publish_slots"], taken)
    slot_iso = slot.strftime("%Y-%m-%dT%H:%M:%SZ")
    work = ROOT / "out" / "videos" / f"{now:%Y%m%d}_{scene_id}_{seed}"
    work.mkdir(parents=True, exist_ok=True)
    print(f"Producing {scene_id} seed={seed} hours={hours} for slot {slot_iso}")

    try:
        audio = work / "audio.m4a"
        stats = render_file(scene_id, seed, hours * 3600, audio, scenes=scenes,
                            progress=lambda p: print(f"  audio {p:5.1%}", flush=True))
        vstats = va.render_clips(scene["visual"], seed, work, intro_gain=float(ch.get("intro_gain", 3.0)))
        video = work / "video.mp4"
        va.assemble(work, audio, hours * 3600, video)
        meta = metadata.build(scene_id, scene, stats, hours, ch)
        thumb = va.thumbnail(work, meta["thumb"], work / "thumbnail.jpg", template=scene["visual"]["template"])
        manifest = {"scene": scene_id, "seed": seed, "hours": hours, "publish_at": slot_iso, "meta": meta,
                    "audio_stats": stats, "visual_stats": vstats}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2))

        if a.dry_run or not youtube.have_credentials():
            notify.send(f"Rendered (not uploaded): {meta['title']}\nWould go live {local(slot, tz)} Kuwait")
            print(json.dumps({"title": meta["title"], "work": str(work)}, indent=2))
            return 0

        vid = youtube.upload(video, meta, slot_iso, thumb_path=thumb, made_for_kids=ch.get("made_for_kids", False),
                             synthetic=ch.get("contains_synthetic_media", False),
                             playlist_id=(ch.get("playlists") or {}).get(scene_id))
        state["videos"].append({"id": vid, "scene": scene_id, "seed": seed, "title": meta["title"],
                                "publish_at": slot_iso, "status": "scheduled",
                                "uploaded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        state["calendar_index"] += 1
        st.save(state)
        notify.send(f"Scheduled: {meta['title']}\nGoes live {local(slot, tz)} Kuwait ({slot:%H:%M} UTC)\n"
                    f"Watch it or pull it before then: https://studio.youtube.com/video/{vid}/edit")
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
        return 0
    except Exception as e:
        traceback.print_exc()
        notify.send(f"Production failed for {scene_id}: {type(e).__name__}: {str(e)[:300]}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
