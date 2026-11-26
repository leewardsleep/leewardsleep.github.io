"""WhatsApp alerts.

Providers (set WA_PROVIDER):
  meta     WhatsApp Cloud API, official and free with Meta's test number for
           up to 5 of your own numbers. Uses an approved template with one
           {{1}} variable (business-initiated messages must be templates).
           Env: WA_TOKEN, WA_PHONE_NUMBER_ID, WA_TO, WA_TEMPLATE, WA_TEMPLATE_LANG
  twilio   Twilio's WhatsApp sender. Env: TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM, WA_TO
  console  print only (default, for dry runs)

WA_TO is your number with country code, digits only (e.g. 965XXXXXXXX).
"""
from __future__ import annotations

import os
import re
import sys

import requests

GRAPH_VERSION = os.environ.get("WA_GRAPH_VERSION", "v26.0")


def _template_safe(text, limit=1000):
    # template parameters may not contain new lines, tabs or 4+ spaces in a row
    t = re.sub(r"\s*\n\s*", " · ", text.strip())
    t = re.sub(r"[\t ]{4,}", "   ", t)
    return t[:limit]


def send(text: str) -> bool:
    provider = os.environ.get("WA_PROVIDER", "console").lower()
    try:
        if provider == "meta":
            url = f"https://graph.facebook.com/{GRAPH_VERSION}/{os.environ['WA_PHONE_NUMBER_ID']}/messages"
            to = os.environ["WA_TO"]
            if os.environ.get("WA_MODE", "template") == "text":  # only inside a 24 h reply window
                body = {"messaging_product": "whatsapp", "to": to, "type": "text",
                        "text": {"body": text[:4000], "preview_url": False}}
            else:
                body = {"messaging_product": "whatsapp", "to": to, "type": "template",
                        "template": {"name": os.environ.get("WA_TEMPLATE", "channel_alert"),
                                     "language": {"code": os.environ.get("WA_TEMPLATE_LANG", "en")},
                                     "components": [{"type": "body", "parameters": [
                                         {"type": "text", "text": _template_safe(text)}]}]}}
            r = requests.post(url, json=body, timeout=30,
                              headers={"Authorization": f"Bearer {os.environ['WA_TOKEN']}"})
        elif provider == "twilio":
            sid = os.environ["TWILIO_SID"]
            r = requests.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json", timeout=30,
                              auth=(sid, os.environ["TWILIO_TOKEN"]),
                              data={"From": f"whatsapp:+{os.environ['TWILIO_FROM'].lstrip('+')}",
                                    "To": f"whatsapp:+{os.environ['WA_TO'].lstrip('+')}", "Body": text[:1500]})
        else:
            print(f"[whatsapp:console] {text}")
            return True
        if r.status_code >= 300:
            print(f"WhatsApp send failed ({provider}): {r.status_code} {r.text[:300]}", file=sys.stderr)
            return False
        return True
    except Exception as e:  # never let an alert failure break a render
        print(f"WhatsApp send error ({provider}): {e}", file=sys.stderr)
        return False


if __name__ == "__main__":
    ok = send(" ".join(sys.argv[1:]) or "Test alert from your sleep channel bot")
    sys.exit(0 if ok else 1)
