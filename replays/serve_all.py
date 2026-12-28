"""Serve Baseline vs AETHER-V R2 side-by-side in 4 tabs (one per map) on localhost."""

from __future__ import annotations

import http.server
import socketserver
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIEWER_DIR = ROOT / "decode-the-storm_DIU_ALTEREGO" / "viewer"
REPLAYS_DIR = ROOT / "replays"
HOST = "127.0.0.1"
PORT = 8765

SCENARIOS = [
    ("pub_01_valley_ops", "Valley Ops", "200.95 (28/145, 9 cr)", "568.93 (79/145, 0 cr)", "+367.98"),
    ("pub_02_gale_corridor", "Gale Corridor", "176.90 (26/155, 8 cr)", "579.41 (91/155, 0 cr)", "+402.51"),
    ("pub_03_cold_chain_surge", "Cold Chain Surge", "215.88 (38/160, 9 cr)", "621.49 (99/160, 0 cr)", "+405.61"),
    ("pub_04_frontier_relay", "Frontier Relay", "100.22 (15/145, 10 cr)", "566.47 (72/145, 0 cr)", "+466.25"),
]

SCENARIO_MAP = {s[0]: s for s in SCENARIOS}


def make_compare_html(sid: str, name: str, base_stats: str, new_stats: str, delta: str) -> str:
    nav = "".join(
        f'<a href="/compare/{s[0]}" class="{"active" if s[0] == sid else ""}">{s[1]}</a>'
        for s in SCENARIOS
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{name} — Baseline vs AETHER-V R2</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0d1117; color: #e6edf3; font-family: system-ui, -apple-system, sans-serif; height: 100vh; display: flex; flex-direction: column; }}
  header {{ padding: 8px 16px; background: #161b22; border-bottom: 1px solid #30363d; display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
  header h1 {{ font-size: 15px; font-weight: 600; white-space: nowrap; }}
  .badge {{ background: #238636; color: #fff; padding: 2px 8px; border-radius: 12px; font-size: 12px; margin-left: 8px; }}
  nav a {{ color: #8b949e; text-decoration: none; margin-left: 10px; font-size: 12px; padding: 4px 8px; border-radius: 6px; }}
  nav a:hover {{ color: #e6edf3; background: #21262d; }}
  nav a.active {{ color: #fff; background: #1f6feb; }}
  .split {{ flex: 1; display: grid; grid-template-columns: 1fr 1fr; gap: 4px; padding: 4px; background: #010409; min-height: 0; }}
  .pane {{ display: flex; flex-direction: column; border: 1px solid #30363d; border-radius: 6px; overflow: hidden; min-height: 0; }}
  .pane.old {{ border-color: #f8514955; }}
  .pane.new {{ border-color: #3fb95055; }}
  .pane-head {{ padding: 6px 12px; font-size: 12px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }}
  .pane.old .pane-head {{ background: #2d1215; color: #ffa198; }}
  .pane.new .pane-head {{ background: #12261a; color: #7ee787; }}
  .pane-head a {{ color: inherit; opacity: 0.85; text-decoration: none; font-weight: 400; }}
  iframe {{ flex: 1; width: 100%; border: 0; background: #0d1117; }}
</style>
</head>
<body>
  <header>
    <h1>{name} — Side-by-Side Comparison <span class="badge">{delta} pts</span></h1>
    <nav>{nav}<a href="/">2×2 AETHER-V</a></nav>
  </header>
  <div class="split">
    <div class="pane old">
      <div class="pane-head">
        <span>OLD: Baseline (bot.py) — {base_stats}</span>
        <a href="/index.html?replay=replays/base_{sid}.json" target="_blank">Full screen ↗</a>
      </div>
      <iframe src="/index.html?replay=replays/base_{sid}.json"></iframe>
    </div>
    <div class="pane new">
      <div class="pane-head">
        <span>NEW: AETHER-V R2 — {new_stats}</span>
        <a href="/index.html?replay=replays/{sid}.json" target="_blank">Full screen ↗</a>
      </div>
      <iframe src="/index.html?replay=replays/{sid}.json"></iframe>
    </div>
  </div>
</body>
</html>
"""


GRID_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DIU ALTEREGO — AETHER-V (All 4 Maps Live)</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #0d1117; color: #e6edf3; font-family: system-ui, -apple-system, sans-serif; height: 100vh; display: flex; flex-direction: column; }
  header { padding: 8px 16px; background: #161b22; border-bottom: 1px solid #30363d; display: flex; justify-content: space-between; align-items: center; }
  header h1 { font-size: 15px; font-weight: 600; }
  .links a { color: #58a6ff; text-decoration: none; margin-left: 12px; font-size: 12px; }
  .grid { flex: 1; display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr; gap: 4px; padding: 4px; background: #010409; min-height: 0; }
  .cell { display: flex; flex-direction: column; background: #0d1117; border: 1px solid #30363d; border-radius: 6px; overflow: hidden; min-height: 0; }
  .cell-head { padding: 4px 10px; background: #161b22; font-size: 12px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #21262d; }
  .cell-head a { color: #79c0ff; text-decoration: none; }
  iframe { flex: 1; width: 100%; border: 0; background: #0d1117; }
</style>
</head>
<body>
  <header>
    <h1>DIU ALTEREGO — AETHER-V R2 | Final: 578.79 vs Baseline 151.51 (+427.28)</h1>
    <div class="links">
      """ + "".join(
    f'<a href="/compare/{s[0]}" target="_blank">Compare {s[1]}</a>' for s in SCENARIOS
) + """
    </div>
  </header>
  <div class="grid">
    """ + "".join(
    f"""<div class="cell">
      <div class="cell-head"><span>{s[1]} — {s[3]}</span><a href="/compare/{s[0]}" target="_blank">Side-by-side vs Old ↗</a></div>
      <iframe src="/index.html?replay=replays/{s[0]}.json"></iframe>
    </div>"""
    for s in SCENARIOS
) + """
  </div>
</body>
</html>
"""


class MultiReplayHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/replays/"):
            rel = clean[len("/replays/") :]
            return str(REPLAYS_DIR / rel)
        return super().translate_path(path)

    def do_GET(self) -> None:
        clean = self.path.split("?", 1)[0]
        if clean in ("/", "/grid", "/grid.html"):
            data = GRID_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if clean.startswith("/compare/"):
            sid = clean[len("/compare/") :].strip("/")
            if sid in SCENARIO_MAP:
                data = make_compare_html(*SCENARIO_MAP[sid]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
        super().do_GET()

    def log_message(self, format: str, *args) -> None:
        pass


class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    server = ThreadedServer((HOST, PORT), MultiReplayHandler)
    print(f"Serving side-by-side comparison tabs on http://{HOST}:{PORT}/")
    for s in SCENARIOS:
        url = f"http://{HOST}:{PORT}/compare/{s[0]}"
        print(f"  - {s[1]}: {url}")
        try:
            webbrowser.open_new_tab(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
