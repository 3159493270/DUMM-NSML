# -*- coding: utf-8 -*-
"""20M test-chassis whole-car entry (assembly only; NOT v5 unified-field model,
NOT factory, NOT 3-seed). Wires existing pieces into one runnable entry:
body + prototype 小家伙NSML library + interact_bridge (写/读 = hand append/read)
+ test panel server (panel_server) + self-test.

Run:
  python whole_car.py --selftest
  python whole_car.py --cmd "写 81 2"
  python whole_car.py --serve
  python whole_car.py            # REPL
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def status():
    import interact_bridge as ib
    return {"package": "test_chassis_20m_seed2", "entry": "whole_car.py",
            "body": "body_seed20263402.pt", "nsml_count": int(ib.model.nsml_count.item()),
            "panel": "test panel (NOT official 小家伙作战大屏)",
            "status": "assembled_test_chassis_NOT_v5_NOT_factory_NOT_3seed"}


def selftest():
    import interact_bridge as ib
    rows = [ib.respond("写 81 2"), ib.respond("读 81"), ib.respond("写 81 3"), ib.respond("读 81")]
    res = {"status": status(), "rows": rows,
           "all_ok": bool(all(r.get("ok") for r in rows)),
           "note": "key/value command bridge only; not natural-language chat; not factory; no release"}
    open(os.path.join(HERE, "whole_car_results.json"), "w", encoding="utf-8").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cmd", default=None)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        print(json.dumps(status(), ensure_ascii=False, indent=1)); return
    if a.cmd is not None:
        import interact_bridge as ib
        print(json.dumps(ib.respond(a.cmd), ensure_ascii=False, indent=1)); return
    if a.selftest:
        selftest(); return
    if a.serve:
        from panel_server import H, HOST, PORT
        from http.server import ThreadingHTTPServer
        print("SERVING http://%s:%d" % (HOST, PORT), flush=True)
        ThreadingHTTPServer((HOST, PORT), H).serve_forever(); return
    import interact_bridge as ib
    print("20M test-chassis REPL (写 <key> <value> / 读 <key> / status / quit)")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line in ("quit", "exit"):
            break
        if line == "status":
            print(json.dumps(status(), ensure_ascii=False)); continue
        if not line:
            continue
        print(json.dumps(ib.respond(line), ensure_ascii=False))


if __name__ == "__main__":
    main()
