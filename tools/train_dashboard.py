import argparse
import csv
import json
import math
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


METRICS = ("sim_rew", "ep_len", "term_frac", "wm_err8")
PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PartyMimic · 训练进度</title>
<style>
body{margin:2rem auto;padding:0 1rem;max-width:64rem;background:#101923;color:#e9f1f7;font:1rem system-ui}
header p,small{color:#9eb4c6} progress{width:100%;height:1rem;accent-color:#65d6b2}
#charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,19rem),1fr));gap:1rem}
section,pre{background:#1a2938;border-radius:.75rem;padding:1rem}
section strong{display:block;margin-top:.4rem;font-size:1.5rem}
svg{width:100%;display:block;margin-top:.5rem} pre{white-space:pre-wrap;overflow-wrap:anywhere}
</style>
<header><h1>PartyMimic · 训练进度</h1><p id="run"></p></header>
<p id="status" role="status">正在加载日志…</p>
<progress id="progress" value="0" max="1" aria-label="训练进度"></progress>
<p id="summary"></p>
<div id="charts"></div>
<h2>最新终端日志</h2><pre id="log"></pre>
<script>
const metrics = {sim_rew:'仿真回报',ep_len:'平均回合步数',term_frac:'终止比例',wm_err8:'世界模型误差'};
const byId = id => document.getElementById(id);
async function refresh() {
  try {
    const response = await fetch('/status', {cache:'no-store'});
    if (!response.ok) throw new Error(response.status);
    const data = await response.json();
    const last = data.rows.at(-1);
    const step = last?.iteration ?? 0;
    byId('run').textContent = data.run + ' · 每 3 秒刷新';
    byId('status').textContent = data.error || (step >= data.total && data.total ? '已达到目标迭代数'
      : last ? '已读取训练指标' : '等待第一批训练指标');
    byId('progress').max = data.total || 1;
    byId('progress').value = step;
    byId('summary').textContent = step + ' / ' + (data.total || '—') + ' 次迭代' +
      (last?.it_per_s > 0 ? ' · ' + last.it_per_s.toFixed(2) + ' it/s' : '');
    byId('log').textContent = data.log || '日志尚未生成';
    byId('charts').innerHTML = Object.entries(metrics).map(([key,label]) => {
      const rows = data.rows.filter(row => Number.isFinite(row[key]));
      const values = rows.map(row => row[key]);
      const low = Math.min(...values), high = Math.max(...values);
      const points = rows.map(row => [6+308*row.iteration/Math.max(1,step),
        high === low ? 50 : 94-88*(row[key]-low)/(high-low)].join(',')).join(' ');
      return `<section><small>${label}</small><strong>${values.at(-1)?.toFixed(3) ?? '—'}</strong>
        <svg viewBox="0 0 320 100" role="img" aria-label="${label}曲线">
          <polyline fill="none" stroke="#65d6b2" stroke-width="2" points="${points}"/>
        </svg></section>`;
    }).join('');
  } catch {
    byId('status').textContent = '暂时无法读取看板服务，正在重试…';
  } finally {
    setTimeout(refresh, 3000);
  }
}
refresh();
</script></html>
"""


def read_status(run_dir: Path) -> dict:
    args_path = run_dir / "args.json"
    try:
        total = json.loads(args_path.read_text()).get("iterations")
    except (FileNotFoundError, json.JSONDecodeError):
        total = None
    rows = []
    csv_path = run_dir / "train_log.csv"
    if csv_path.is_file():
        with csv_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    point = {"iteration": int(row["iteration"])}
                    for key in (*METRICS, "it_per_s"):
                        value = float(row[key])
                        point[key] = value if math.isfinite(value) else None
                except (KeyError, TypeError, ValueError):
                    continue
                rows.append(point)
    log = run_dir / "stdout.log"
    lines = []
    if log.is_file():
        with log.open(errors="replace") as stream:
            lines = list(deque(stream, maxlen=24))
    error = next((line.strip() for line in reversed(lines) if "Error:" in line), "")
    return dict(run=run_dir.name, total=total, rows=rows, log="".join(lines), error=error)


def main():
    parser = argparse.ArgumentParser(description="Serve a read-only training dashboard on localhost.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body, content_type = PAGE, "text/html"
            elif self.path == "/status":
                body, content_type = json.dumps(read_status(args.run_dir)), "application/json"
            else:
                self.send_error(404)
                return
            encoded = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Training dashboard: http://localhost:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
