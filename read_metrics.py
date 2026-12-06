"""Read an Instagram account's reels through the Graph API (the saved system-user login).

  python3 -I study/read_metrics.py                      Five Wise Tales: every reel's numbers, raw, where analyze.py looks
  python3 -I study/read_metrics.py IG_ID OUT_DIR        another account's numbers into OUT_DIR
  python3 -I study/read_metrics.py manifest IG_ID TSV   only the reel list (name, id, time, link, video link): no numbers
The numbers file's name carries the local read time; analyze.py leaves out reels posted under 7 days before it.
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REELS = Path("/Users/saadanwer/MyExperiments/content-creation/folk-reels")
METRICS = "views,reach,likes,comments,shares,saved,total_interactions,ig_reels_avg_watch_time,ig_reels_video_view_total_time"
tok = next(line.split("=", 1)[1].strip() for line in open(REELS / ".env") if line.startswith("IG_ACCESS_TOKEN="))
args = sys.argv[1:]
manifest = args[:1] == ["manifest"]
IG = args[1] if manifest else args[0] if args else "17841422463036103"
out_dir = Path(args[1]) if len(args) == 2 and not manifest else REELS / "insights" / "api"


def get(path, **p):
    url = f"https://graph.facebook.com/v21.0/{path}?" + urllib.parse.urlencode({**p, "access_token": tok})
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Instagram API error on {path}: {e.read().decode()[:300].replace(tok, '<token>')}")


media, after = [], None
while True:
    p = {"fields": "id,caption,timestamp,media_type,media_product_type,permalink,media_url,thumbnail_url", "limit": 100}
    d = get(f"{IG}/media", **(p | {"after": after} if after else p))
    media += d["data"]
    after = d.get("paging", {}).get("cursors", {}).get("after")
    if not d.get("paging", {}).get("next"):
        break
reels = [m for m in media if m.get("media_product_type") == "REELS"]
if manifest:
    rows = [m for m in reels if m.get("media_url")]
    Path(args[2]).write_text("".join(f"{m['timestamp'][:10]}_{m['id']}\t{m['id']}\t{m['timestamp']}\t{m['permalink']}\t{m['media_url']}\n" for m in rows))
    sys.exit(print(f"saved {args[2]} | {len(rows)} of {len(reels)} reels have a video link"))
ins = {m["id"]: get(f"{m['id']}/insights", metric=METRICS) for m in reels}
out = out_dir / f"{time.strftime('%Y-%m-%dT%H%M%S')}-reels-media-and-insights-raw.json"
out.write_text(json.dumps({"media": media, "insights": ins}, indent=1))
print(f"saved {out} | posts {len(media)}, reels {len(reels)}, newest {media[0]['timestamp']}")
