# -*- coding: utf-8 -*-
"""TEST panel for test_chassis_20m_seed2 (NOT the official 小家伙作战大屏 panel).
Serves a key/value command box (写 k v / 读 k) backed by interact_bridge.
No release; not natural-language chat; not factory."""
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interact_bridge as ib

HOST, PORT = "127.0.0.1", 8780
HTML = """<!doctype html><meta charset='utf-8'><title>小家伙试验底盘</title>
<h3>小家伙 20M 试验底盘 · 测试面板（非官方/非出厂）</h3>
<p>只支持命令：<code>写 81 2</code> / <code>读 81</code></p>
<input id='q' size='40' placeholder='写 81 2'><button onclick='send()'>发送</button><pre id='out'></pre>
<script>
async function send(){const q=document.getElementById('q').value;
 const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:q})});
 document.getElementById('out').textContent=JSON.stringify(await r.json(),null,1);}
</script>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        b = body.encode("utf-8"); self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            self._send(200, HTML, "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self._send(200, json.dumps({"count": int(ib.model.nsml_count.item()),
                                        "status": "test_panel_not_official_not_factory"}), "application/json; charset=utf-8")
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path != "/api/chat":
            self._send(404, "not found", "text/plain"); return
        n = int(self.headers.get("Content-Length", "0"))
        try:
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            res = ib.respond(data.get("text", ""))
        except Exception as e:
            res = {"ok": False, "reply": "error: " + str(e)}
        self._send(200, json.dumps(res, ensure_ascii=False), "application/json; charset=utf-8")


if __name__ == "__main__":
    print("SERVING http://%s:%d" % (HOST, PORT), flush=True)
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()
