"""Local browser interface for the Patient Metadata Agent.

Zero external dependencies — uses only the stdlib http.server.
Run with:  py ui_metadata_agent.py
Then open the printed URL (opens automatically in your default browser).
"""

from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

from patient_metadata_agent.metadata_agent import run

HOST = "127.0.0.1"
PORT = 8765

PAGE_TEMPLATE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Metadata Agent</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 720px; margin: 40px auto; padding: 0 16px; color: #222; }}
  h1 {{ font-size: 1.3rem; }}
  label {{ display: block; margin-top: 12px; font-weight: 600; font-size: 0.9rem; }}
  input, select {{ width: 100%; padding: 8px; font-size: 1rem; box-sizing: border-box; margin-top: 4px; }}
  button {{ margin-top: 16px; padding: 10px 20px; font-size: 1rem; cursor: pointer; }}
  pre {{ background: #f5f5f5; border: 1px solid #ddd; padding: 12px; overflow-x: auto; white-space: pre-wrap; }}
  .row {{ display: flex; gap: 16px; }}
  .row > div {{ flex: 1; }}
</style>
</head>
<body>
<h1>Patient Metadata Agent</h1>
<form method="post">
  <label>Case ID</label>
  <input name="case_id" value="{case_id}" required>
  <div class="row">
    <div>
      <label>Age (e.g. 072Y, 072, or 45)</label>
      <input name="age" value="{age}">
    </div>
    <div>
      <label>Sex</label>
      <select name="sex">
        <option value="" {sex_blank}>(none)</option>
        <option value="M" {sex_m}>M</option>
        <option value="F" {sex_f}>F</option>
        <option value="Other" {sex_other}>Other / invalid</option>
      </select>
    </div>
    <div>
      <label>View position</label>
      <select name="view_position">
        <option value="" {view_blank}>(none)</option>
        <option value="AP" {view_ap}>AP</option>
        <option value="PA" {view_pa}>PA</option>
        <option value="LAT" {view_lat}>LAT / invalid</option>
      </select>
    </div>
  </div>
  <button type="submit">Run agent</button>
</form>
{output}
</body>
</html>
"""


def render(case_id="rsna_00123", age="072Y", sex="M", view="AP", output_html=""):
    def sel(val, target):
        return "selected" if val == target else ""

    return PAGE_TEMPLATE.format(
        case_id=case_id,
        age=age,
        sex_blank=sel(sex, ""), sex_m=sel(sex, "M"), sex_f=sel(sex, "F"), sex_other=sel(sex, "Other"),
        view_blank=sel(view, ""), view_ap=sel(view, "AP"), view_pa=sel(view, "PA"), view_lat=sel(view, "LAT"),
        output=output_html,
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # keep console quiet

    def _send_html(self, body: str):
        encoded = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        self._send_html(render())

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8")
        fields = {k: v[0] for k, v in parse_qs(body).items()}

        case_id = fields.get("case_id", "").strip() or "case-001"
        age = fields.get("age", "").strip()
        sex = fields.get("sex", "").strip()
        view = fields.get("view_position", "").strip()

        agent_input = {
            "case_id": case_id,
            "metadata": {
                "age": age or None,
                "sex": sex or None,
                "view_position": view or None,
            },
        }

        try:
            result = run(agent_input)
            output_json = json.dumps(result, indent=2)
            output_html = f"<h2>Output</h2><pre>{output_json}</pre>"
        except Exception as exc:  # surface validation errors in the UI
            output_html = f"<h2>Error</h2><pre>{exc}</pre>"

        self._send_html(render(case_id, age, sex, view, output_html))


def main():
    server = HTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}/"
    print(f"Serving Metadata Agent UI at {url} (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
        server.server_close()


if __name__ == "__main__":
    main()
