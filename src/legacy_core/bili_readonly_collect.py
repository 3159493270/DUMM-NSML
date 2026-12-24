# -*- coding: utf-8 -*-
"""bili_readonly_collect.py: READ-ONLY Bilibili material collection (video meta/comments/danmaku/subtitles).
No login, no cookies, no POST, no like/favorite/coin/comment write actions.
Uses only GET requests for recent public video URLs."""
import json, os, re, sys, time, urllib.request, urllib.parse, xml.etree.ElementTree as ET
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bili_readonly_corpus_20261221.jsonl")
ACTIONS = r"G:\_memory\bili-actions.jsonl"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"
HDR = {"User-Agent": UA, "Referer": "https://www.bilibili.com/", "Accept": "application/json,text/plain,*/*"}


def get_json(url):
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def get_text(url):
    req = urllib.request.Request(url, headers={**HDR, "Referer": "https://www.bilibili.com/"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode("utf-8", "replace")


def recent_urls(n=6):
    urls = []
    if os.path.exists(ACTIONS):
        for line in open(ACTIONS, encoding="utf-8", errors="replace"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("action") == "watch" and d.get("url"):
                urls.append(d["url"])
    seen = set(); out = []
    for u in reversed(urls):
        m = re.search(r"BV[0-9A-Za-z]+", u)
        if not m: continue
        bv = m.group(0)
        if bv in seen: continue
        seen.add(bv); out.append(bv)
        if len(out) >= n: break
    return out


def fetch(bv):
    view = get_json("https://api.bilibili.com/x/web-interface/view?bvid=" + bv)
    if view.get("code") != 0:
        return {"bvid": bv, "error": "view code %s" % view.get("code")}
    d = view["data"]; aid = d.get("aid"); cid = d.get("cid")
    rec = {"bvid": bv, "aid": aid, "cid": cid, "title": d.get("title", ""),
           "desc": (d.get("desc") or "")[:2000], "duration": d.get("duration"),
           "owner": (d.get("owner") or {}).get("name", ""), "view": (d.get("stat") or {}).get("view"),
           "url": "https://www.bilibili.com/video/" + bv, "comments": [], "danmaku": [], "subtitles": []}
    # top comments (read-only GET)
    try:
        j = get_json("https://api.bilibili.com/x/v2/reply/main?oid=%s&type=1&mode=3&next=0&ps=20" % aid)
        for c in ((j.get("data") or {}).get("replies") or [])[:20]:
            rec["comments"].append({"text": (c.get("content") or {}).get("message", "")[:500],
                                    "like": c.get("like"), "user": (c.get("member") or {}).get("uname", "")})
    except Exception as e:
        rec["comments_error"] = repr(e)
    # danmaku (video reaction text; read-only GET)
    try:
        xml = get_text("https://comment.bilibili.com/%s.xml" % cid)
        root = ET.fromstring(xml)
        ds = [x.text for x in root.findall(".//d") if x.text]
        rec["danmaku"] = ds[:120]
    except Exception as e:
        rec["danmaku_error"] = repr(e)
    # player subtitles (if any; read-only GET)
    try:
        p = get_json("https://api.bilibili.com/x/player/v2?bvid=%s&cid=%s" % (bv, cid))
        subs = ((p.get("data") or {}).get("subtitle") or {}).get("subtitles") or []
        for s in subs[:6]:
            u = s.get("subtitle_url")
            if not u: continue
            if u.startswith("//"): u = "https:" + u
            try:
                sj = get_json(u)
                body = ((sj.get("body") or []))[:80]
                text = " ".join(str(x.get("content", "")) for x in body)
                rec["subtitles"].append({"lang": s.get("lan_doc") or s.get("lan"), "text": text[:4000]})
            except Exception as e:
                rec["subtitles"].append({"lang": s.get("lan_doc"), "error": repr(e)})
    except Exception as e:
        rec["subtitles_error"] = repr(e)
    return rec


def main():
    bvs = recent_urls(6)
    print("recent bvs", bvs, flush=True)
    rows = []
    for bv in bvs:
        try:
            r = fetch(bv); rows.append(r)
            print(bv, r.get("title"), "comments", len(r.get("comments", [])), "danmaku", len(r.get("danmaku", [])), "subs", len(r.get("subtitles", [])), flush=True)
        except Exception as e:
            print(bv, "ERR", repr(e), flush=True)
            rows.append({"bvid": bv, "error": repr(e)})
        time.sleep(1)
    open(OUT, "w", encoding="utf-8").write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print("WROTE", OUT, "rows", len(rows), flush=True)


if __name__ == "__main__":
    main()
