# Sleep channel engine

Renders original 10-hour sleep soundscapes with ultra-dim visuals, uploads
them to YouTube as scheduled videos, and sends WhatsApp alerts for
publishing, milestones, spikes and revenue. Every sound is synthesized from
scratch: no samples, recordings or music.

The playbook doc explains the strategy and the one-time setup. This file
covers running the code.

## Layout

| Path | What it does |
| --- | --- |
| `engine/` | Sound synthesis: stems, mixer, loudness, streaming renderer |
| `visuals/` | Embers and night-landscape loops, thumbnail, final assembly |
| `pipeline/` | Titles and descriptions, YouTube upload, monitor, WhatsApp |
| `config/scenes.yaml` | The 8 scenes and their ranges (edit to add scenes) |
| `config/channel.yaml` | Slots, calendar, alert thresholds |
| `.github/workflows/` | `produce.yml` (Tue + Sat 03:00 UTC), `monitor.yml` (every 3 h) |
| `tools/` | Preview maker, audio checker, one-time token helper |
| `state/state.json` | Created by the bot: videos, milestones already sent |

## Run locally

Needs Python 3.11+ and ffmpeg.

```bash
pip install -r requirements.txt
# 4-minute preview of a scene, exactly as the real video starts
python tools/make_preview.py --scene coastal_rainforest --seed 111 --minutes 4
# check loudness, peaks, thunder jumps, clicks and the spectrum
python tools/analyze_audio.py out/previews/coastal_rainforest_111/audio.m4a --png report.png
# full pipeline without uploading (0.1 h = 6 minutes)
python -m pipeline.produce --hours 0.1 --dry-run --keep
# send yourself a test WhatsApp (after setting the WA_* variables)
WA_PROVIDER=meta python -m pipeline.notify "hello from the bot"
```

## Secrets (GitHub, Settings > Secrets and variables > Actions)

| Name | Where it comes from |
| --- | --- |
| `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN` | `python tools/get_token.py` |
| `WA_TOKEN` | Meta Business settings > System users > generate token |
| `WA_PHONE_NUMBER_ID` | Meta app > WhatsApp > API setup |
| `WA_TO` | Your WhatsApp number, country code first, digits only |

Optional repository variables: `WA_PROVIDER` (`meta` or `twilio`),
`WA_TEMPLATE` (default `channel_alert`), `WA_TEMPLATE_LANG` (default `en`).
For Twilio set `TWILIO_SID`, `TWILIO_TOKEN`, `TWILIO_FROM` instead.

## How a week runs

1. Tuesday and Saturday 03:00 UTC: `produce` renders the next scene in the
   calendar (new seed), uploads it as private with a publish time of the
   next Monday or Thursday 20:00 UTC slot, and sends a WhatsApp with the
   Studio link. To reject a video, delete it or make it private before then.
2. Every 3 hours and 20 minutes after each slot: `monitor` confirms it went
   live and checks milestones, spikes and revenue.

## Adding a scene

Copy a block in `config/scenes.yaml`, change the stems and ranges, add a
`meta` block, put its id in the `calendar` list, then preview it with
`tools/make_preview.py`. Stem types: `rain_leaves`, `rain_roof`, `ocean`,
`thunder`, `wind`, `creek`, `fire`, `room`.

Fonts: Inter (SIL Open Font License, see `assets/fonts/LICENSE-Inter.txt`).
