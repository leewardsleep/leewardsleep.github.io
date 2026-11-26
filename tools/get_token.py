"""One-time: get the YouTube refresh token for the GitHub secrets.

1. In Google Cloud, create an OAuth client of type "Desktop app" and download
   its JSON as client_secret.json next to this file.
2. pip install google-auth-oauthlib
3. python tools/get_token.py
   A browser opens: sign in with the Google account that owns the channel,
   pick the channel, allow access. The script prints three values to paste
   into GitHub > Settings > Secrets and variables > Actions.

Set the OAuth consent screen to "In production" first: while it says
"Testing", Google expires the token after 7 days.
"""
import json
import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.youtube import SCOPES  # noqa: E402

here = Path(__file__).resolve().parent
secret = here / "client_secret.json"
if not secret.exists():
    sys.exit(f"Put your OAuth client file at {secret}")
flow = InstalledAppFlow.from_client_secrets_file(str(secret), SCOPES)
creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")
info = json.loads(secret.read_text())
client = info.get("installed") or info.get("web")
print("\nAdd these three repository secrets:\n")
print(f"YT_CLIENT_ID      = {client['client_id']}")
print(f"YT_CLIENT_SECRET  = {client['client_secret']}")
print(f"YT_REFRESH_TOKEN  = {creds.refresh_token}")
print("\nThen delete client_secret.json from this folder.")
