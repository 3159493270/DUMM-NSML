# -*- coding: utf-8 -*-
"""netease_readonly_collect.py: READ-ONLY NetEase Cloud Music current track meta/lyrics/comments.
Uses only read endpoints (song/detail, song/lyric, resource/comments). No login/cookies, no writes."""
import json, os, re, sys, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = r"G:\_memory\music-meta.log"
OUT = os.path.join(HERE, "netease_now_20261221.json")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"
HDR = {"User-Agent": UA, "Referer": "https://music.163.com/"}


def post(path, data):
    req = urllib.request.Request("https://music.163.com" + path,
                                 data=urllib.parse.urlencode(data).encode(),
                                 headers={**HDR, "Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def current_song():
    sid = None; title = ""
    if os.path.exists(LOG):
        for line in open(LOG, encoding="utf-8", errors="replace").read().splitlines()[-200:]:
            m = re.search(r"song (\d+) \((.*?)\)", line)
            if m: sid, title = m.group(1), m.group(2)
    return sid, title


def main():
    sid, title = current_song()
    rec = {"sid": sid, "title": title, "source": LOG, "song": {}, "lyrics": "", "comments": []}
    if not sid:
        print("no current song"); return
    try:
        d = post("/api/song/detail", {"ids": "[%s]" % sid})
        songs = d.get("songs") or []
        if songs:
            s = songs[0]
            rec["song"] = {"name": s.get("name"), "id": s.get("id"),
                           "artists": [a.get("name") for a in (s.get("artists") or [])],
                           "album": (s.get("album") or {}).get("name")}
    except Exception as e:
        rec["song_error"] = repr(e)
    try:
        l = post("/api/song/lyric", {"id": sid, "lv": "-1", "kv": "-1", "tv": "-1"})
        rec["lyrics"] = (l.get("lrc") or {}).get("lyric", "")
        rec["lyric_error"] = None
    except Exception as e:
        rec["lyric_error"] = repr(e)
    try:
        c = post("/api/v1/resource/comments/R_SO_4_%s" % sid, {"offset": "0", "limit": "20"})
        for x in (c.get("hotComments") or c.get("comments") or [])[:20]:
            rec["comments"].append({"text": (x.get("content") or "")[:500], "like": x.get("likedCount"),
                                    "user": (x.get("user") or {}).get("nickname", "")})
    except Exception as e:
        rec["comments_error"] = repr(e)
    open(OUT, "w", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False, indent=1))
    print("song", rec["song"], "lyrics_chars", len(rec["lyrics"]), "comments", len(rec["comments"]), flush=True)
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
