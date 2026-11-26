"""Titles, descriptions, tags and thumbnail words, built from what is actually
in each mix, so every claim in a title is true for that video."""
from __future__ import annotations

MAX_TITLE = 100
MAX_TAG_CHARS = 480  # YouTube allows 500 including separators


def features(stats):
    types = {s["type"] for s in stats["stems"]}
    main = stats["stems"][0]["type"] if stats["stems"] else None
    ocean = next((s for s in stats["stems"] if s["type"] == "ocean"), None)
    return {
        "main": main,
        "thunder": "thunder" in types,
        "ocean_extra": "ocean" in types and main != "ocean",
        "fire_extra": "fire" in types and main != "fire",
        "creek_extra": "creek" in types and main != "creek",
        "deep": bool(ocean and float(ocean["params"].get("sub", 1.0)) >= 1.3),
        "lowpass_khz": stats.get("lowpass_hz", 7000) / 1000,
        "labels": [s["label"] for s in stats["stems"]],
    }


def _with_part(f):
    if f["ocean_extra"]:
        return " + Ocean Swells"
    if f["fire_extra"]:
        return " + Crackling Fire"
    if f["creek_extra"]:
        return " + Forest Creek"
    return ""


def title(scene, stats, hours):
    m, f = scene["meta"], features(stats)
    hrs = f"{hours:g} Hours"
    thunder_long = "Soft Distant Thunder" if f["thunder"] else "No Thunder"
    thunder_short = "Soft Thunder" if f["thunder"] else "No Thunder"
    low = "Deep Low-Frequency" if f["deep"] else "No Harsh Highs"
    w = _with_part(f)
    candidates = [
        f"{m['search']} | {m['place']}{w} | {thunder_long}, Dark Screen {hrs}",
        f"{m['search']} | {m['place']}{w} | {thunder_short}, Dark Screen {hrs}",
        f"{m['search']} | {m['place']}{w} | {low}, {thunder_short} | {hours:g} Hrs",
        f"{m['search']} | {m['place']}{w} | {thunder_short} | {hours:g} Hrs",
        f"{m['search']} | {m['place']} | {thunder_short}, Dark Screen {hours:g} Hrs",
        f"{m['search']} | {m['place']} | {hours:g} Hrs",
    ]
    for c in candidates:
        if len(c) <= MAX_TITLE:
            return c
    return candidates[-1][:MAX_TITLE]


def thumb_lines(scene, stats, hours):
    f = features(stats)
    bottom = ("+ OCEAN SWELLS" if f["ocean_extra"] else "+ CRACKLING FIRE" if f["fire_extra"]
              else "+ FOREST CREEK" if f["creek_extra"] else
              "SOFT DISTANT THUNDER" if f["thunder"] else "NO THUNDER")
    return {"top": scene["meta"]["thumb"], "bottom": bottom, "badge": f"{hours:g} HOURS · DARK SCREEN"}


def description(scene, stats, hours, channel):
    f = features(stats)
    labels = f["labels"]
    layers = ", ".join(labels[:-1]) + (f" and {labels[-1]}" if len(labels) > 1 else labels[0])
    thunder = ("Thunder stays far away: slow rolls, no cracks, never more than a few dB above the rain"
               if f["thunder"] else "No thunder at all in this one")
    lines = [
        f"{hours:g} hours of {scene['name'].lower()} for deep, unbroken sleep.",
        f"In the mix: {layers}.",
        "",
        "Made for sleep:",
        f"• Highs rolled off above {f['lowpass_khz']:.1f} kHz: no hiss, no sharp edges",
        f"• {thunder}",
        f"• One steady level all night (−{abs(float(stats.get('target_lufs', -20))):g} LUFS)",
        ("• The screen fades to near-black after the first three minutes, so it won't light up your room"
         if float(channel.get("intro_gain", 3.0)) > 1.0 else
         "• A near-black screen that won't light up your room"),
    ]
    if channel.get("midrolls_off"):
        lines.append("• No mid-roll ads: nothing interrupts the night")
    lines += [
        "",
        "Original sound design: every layer is generated for this channel. No recordings, no samples, no music.",
        "",
        channel.get("description_footer", "").strip(),
        "",
        " ".join(channel.get("hashtags", ["#sleepsounds", "#rainsounds", "#darkscreen"])[:3]),
    ]
    return "\n".join(l for l in lines if l is not None).strip()


def tags(scene, channel):
    out, total = [], 0
    for t in list(scene["meta"].get("tags", [])) + list(channel.get("base_tags", [])):
        t = t.strip()
        if not t or t.lower() in {x.lower() for x in out}:
            continue
        if total + len(t) + 1 > MAX_TAG_CHARS:
            break
        out.append(t)
        total += len(t) + 1
    return out


def build(scene_id, scene, stats, hours, channel):
    return {
        "scene": scene_id,
        "title": title(scene, stats, hours),
        "description": description(scene, stats, hours, channel),
        "tags": tags(scene, channel),
        "thumb": thumb_lines(scene, stats, hours),
        "category_id": str(channel.get("category_id", "22")),
    }
