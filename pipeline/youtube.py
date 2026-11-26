"""YouTube Data + Analytics API calls: scheduled upload, thumbnail, playlist,
status checks, channel stats and analytics reports.

Credentials come from the environment (GitHub secrets):
  YT_CLIENT_ID, YT_CLIENT_SECRET, YT_REFRESH_TOKEN   (see tools/get_token.py)
"""
from __future__ import annotations

import os
import random
import time

SCOPES = [  # yt-analytics-monetary.readonly covers non-monetary reports too
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube",
    "https://www.googleapis.com/auth/yt-analytics-monetary.readonly",
]
RETRY_STATUS = {500, 502, 503, 504}


def _creds():
    from google.oauth2.credentials import Credentials
    return Credentials(None, refresh_token=os.environ["YT_REFRESH_TOKEN"],
                       client_id=os.environ["YT_CLIENT_ID"], client_secret=os.environ["YT_CLIENT_SECRET"],
                       token_uri="https://oauth2.googleapis.com/token", scopes=SCOPES)


def have_credentials():
    return all(os.environ.get(k) for k in ("YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN"))


def data_api():
    from googleapiclient.discovery import build
    return build("youtube", "v3", credentials=_creds(), cache_discovery=False)


def analytics_api():
    from googleapiclient.discovery import build
    return build("youtubeAnalytics", "v2", credentials=_creds(), cache_discovery=False)


def upload(video_path, meta, publish_at_iso, thumb_path=None, made_for_kids=False,
           synthetic=False, playlist_id=None, log=print):
    """Upload as private with a scheduled publish time. Returns the video id."""
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload
    yt = data_api()
    body = {
        "snippet": {"title": meta["title"], "description": meta["description"], "tags": meta["tags"],
                    "categoryId": meta.get("category_id", "22"), "defaultLanguage": "en"},
        "status": {"privacyStatus": "private", "publishAt": publish_at_iso,
                   "selfDeclaredMadeForKids": bool(made_for_kids), "embeddable": True,
                   "containsSyntheticMedia": bool(synthetic)},
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=64 * 1024 * 1024, resumable=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    response, tries, last = None, 0, -1
    while response is None:
        try:
            status, response = req.next_chunk()
            if status and int(status.progress() * 10) != last:
                last = int(status.progress() * 10)
                log(f"  upload {status.progress():.0%}")
        except HttpError as e:
            if e.resp.status not in RETRY_STATUS or tries >= 8:
                raise
            tries += 1
            time.sleep(min(300, 2 ** tries + random.random()))
        except (ConnectionError, TimeoutError, OSError):
            if tries >= 8:
                raise
            tries += 1
            time.sleep(min(300, 2 ** tries + random.random()))
    vid = response["id"]
    if thumb_path:
        try:
            yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(thumb_path), mimetype="image/jpeg")).execute()
        except HttpError as e:  # custom thumbnails need a phone-verified channel
            log(f"  thumbnail not set: {e}")
    if playlist_id:
        yt.playlistItems().insert(part="snippet", body={"snippet": {
            "playlistId": playlist_id, "resourceId": {"kind": "youtube#video", "videoId": vid}}}).execute()
    return vid


def video_status(ids):
    if not ids:
        return {}
    res = data_api().videos().list(part="status,statistics,snippet", id=",".join(ids[:50])).execute()
    return {v["id"]: v for v in res.get("items", [])}


def channel_stats():
    res = data_api().channels().list(part="statistics,snippet", mine=True).execute()
    item = res["items"][0]
    s = item["statistics"]
    return {"id": item["id"], "title": item["snippet"]["title"],
            "subscribers": int(s.get("subscriberCount", 0)), "views": int(s.get("viewCount", 0)),
            "videos": int(s.get("videoCount", 0))}


def daily_report(start, end, metrics, dimensions="day", filters=None):
    """Rows of the channel's Analytics report (data runs 2-3 days behind)."""
    q = analytics_api().reports().query(ids="channel==MINE", startDate=start, endDate=end,
                                        metrics=metrics, dimensions=dimensions, **({"filters": filters} if filters else {}))
    res = q.execute()
    cols = [h["name"] for h in res.get("columnHeaders", [])]
    return [dict(zip(cols, row)) for row in res.get("rows", [])]
