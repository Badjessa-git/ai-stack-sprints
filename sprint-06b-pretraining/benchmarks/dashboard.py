#!/usr/bin/env python3
"""Live training dashboard: charts from runs/<run>/train.log. (Scaffold.)

    python3 benchmarks/dashboard.py            # http://127.0.0.1:8100
    make dash                                  # same

Read-only: it only parses the log, so it's safe to open, close and reload
while `make train` runs. The page refreshes itself every 30 seconds.
Standard library only (no PyTorch import, no extra packages).
"""

import argparse
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")

STEP = re.compile(
    r"^step (\d+)/(\d+) \| loss ([\d.naninf]+) \| lr ([\d.e+-]+) \| grad ([\d.naninf]+) \| "
    r"([\d,]+) tok/s \| ([\d.]+)% \| eta (.+)$"
)
EVAL = re.compile(r"^eval step (\d+) \| val_loss ([\d.naninf]+)$")
SAVED = re.compile(r"^saved step (\d+)$")
RESUMED = re.compile(r"^resumed \S+ at step (\d+)$")


def parse(run: str) -> dict:
    run_dir = os.path.join(RUNS, run)
    cfg = {}
    try:
        cfg = json.load(open(os.path.join(run_dir, "config.json")))
    except (OSError, ValueError):
        pass
    steps, evals, samples = {}, {}, {}
    saves, resumes, header, last_eval, eta, total = [], [], "", None, "", 0
    try:
        lines = open(os.path.join(run_dir, "train.log"), encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        lines = []
    for line in lines:
        if m := STEP.match(line):
            s = int(m[1])
            total = int(m[2])
            # after a resume, steps since the last checkpoint run again: keep the newest
            steps[s] = {"step": s, "loss": float(m[3]), "lr": float(m[4]), "grad": float(m[5]),
                        "toks": int(m[6].replace(",", ""))}
            eta = m[8]
        elif m := EVAL.match(line):
            last_eval = int(m[1])
            evals[last_eval] = float(m[2])
            samples[last_eval] = []
        elif line.startswith("  > ") and last_eval is not None:
            samples[last_eval].append(line[4:])
        elif m := SAVED.match(line):
            saves.append(int(m[1]))
        elif m := RESUMED.match(line):
            resumes.append(int(m[1]))
        elif not header and " params) on " in line:
            header = line
    return {
        "run": run,
        "header": header,
        "config": cfg,
        "total": total or cfg.get("total_steps", 0),
        "eta": eta,
        "done": any(l.startswith("done:") for l in lines[-3:]),
        "steps": [steps[k] for k in sorted(steps)],
        "evals": [{"step": k, "val": evals[k]} for k in sorted(evals)],
        "samples": [{"step": k, "text": samples[k]} for k in sorted(samples, reverse=True) if samples[k]],
        "saves": sorted(set(saves)),
        "resumes": resumes,
        "mtime": os.path.getmtime(os.path.join(run_dir, "train.log")) if lines else None,
    }


def runs() -> list:
    if not os.path.isdir(RUNS):
        return []
    found = [d for d in os.listdir(RUNS) if os.path.exists(os.path.join(RUNS, d, "train.log"))]
    return sorted(found, key=lambda d: -os.path.getmtime(os.path.join(RUNS, d, "train.log")))


class Handler(BaseHTTPRequestHandler):
    default_run = "fineweb-124m"

    def log_message(self, *args):
        pass

    def send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/data":
            available = runs()
            run = parse_qs(url.query).get("run", [None])[0]
            if run not in available:
                run = self.default_run if self.default_run in available else (available[0] if available else "")
            data = parse(run) if run else {}
            data["runs"] = available
            self.send(json.dumps(data).encode(), "application/json")
        elif url.path == "/":
            self.send(PAGE.encode(), "text/html; charset=utf-8")
        else:
            self.send_error(404)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Training Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root {
  --bg: #f7f7f5; --panel: #ffffff; --ink: #1d1d1b; --muted: #6b6b66; --line: #e4e4df;
  --train: #9fb7d9; --smooth: #1f5fbf; --val: #d9622b; --ref: #4a9a5b; --lr: #7a4fbf;
  --grad: #b8860b; --clip: #c0392b; --toks: #2a8a8a; --mark: #b0b0a8;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #151514; --panel: #1f1f1d; --ink: #ecece8; --muted: #9a9a93; --line: #33332f;
    --train: #3b5274; --smooth: #6fa3ff; --val: #ff8a50; --ref: #6cc47f; --lr: #b18cff;
    --grad: #e0b341; --clip: #ff6b5b; --toks: #4fc4c4; --mark: #55554f;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
main { max-width: 1200px; margin: 0 auto; padding: 20px 16px 48px; }
header { display: flex; flex-wrap: wrap; gap: 12px; align-items: baseline; justify-content: space-between; }
h1 { font-size: 20px; margin: 0; }
.sub { color: var(--muted); font-size: 13px; }
.controls { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; font-size: 13px; }
select, button { font: inherit; color: var(--ink); background: var(--panel); border: 1px solid var(--line);
  border-radius: 6px; padding: 4px 8px; }
label { color: var(--muted); display: flex; gap: 6px; align-items: center; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 16px 0; }
.tile { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.tile .k { color: var(--muted); font-size: 12px; }
.tile .v { font-size: 22px; font-variant-numeric: tabular-nums; margin-top: 2px; }
.tile .d { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.good { color: var(--ref) !important; } .bad { color: var(--clip) !important; }
.bar { height: 6px; background: var(--line); border-radius: 3px; margin-top: 8px; overflow: hidden; }
.bar > div { height: 100%; background: var(--smooth); }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px; min-width: 0; }
.card.wide { grid-column: 1 / -1; }
.card h2 { font-size: 14px; margin: 0 0 2px; }
.card p { margin: 0 0 8px; color: var(--muted); font-size: 12px; }
.chart { position: relative; height: 240px; }
.card.wide .chart { height: 380px; }
.samples { max-height: 420px; overflow: auto; }
.sample { border-top: 1px solid var(--line); padding: 8px 0; }
.sample .s { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.sample div.t { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px;
  white-space: pre-wrap; overflow-wrap: anywhere; margin-top: 2px; }
.empty { color: var(--muted); padding: 40px 0; text-align: center; }
@media (max-width: 760px) { .grid { grid-template-columns: 1fr; } .card.wide .chart { height: 300px; } }
</style>
</head>
<body>
<main>
  <header>
    <div>
      <h1 id="title">Training dashboard</h1>
      <div class="sub" id="header"></div>
    </div>
    <div class="controls">
      <select id="run" aria-label="Run"></select>
      <label><input type="checkbox" id="logx"> log x</label>
      <label>smoothing <input type="range" id="smooth" min="0" max="0.99" step="0.01" value="0.9"></label>
      <label>x axis <select id="xaxis"><option value="step">steps</option><option value="tokens">tokens</option></select></label>
      <span class="sub" id="updated"></span>
    </div>
  </header>

  <div class="tiles" id="tiles"></div>

  <div class="grid">
    <div class="card wide">
      <h2>Loss</h2>
      <p>Faint: every step. Bold: smoothed (slider). Orange dots: held-out val loss. Green dashed: GPT-2-small-level ballpark (3.28, plain FineWeb). Lower is better.</p>
      <div class="chart"><canvas id="loss"></canvas></div>
    </div>
    <div class="card">
      <h2>Improvement per eval</h2>
      <p>How much val loss dropped since the previous eval. Shrinking bars are normal; negative ones (red) mean it got worse.</p>
      <div class="chart"><canvas id="delta"></canvas></div>
    </div>
    <div class="card">
      <h2>Learning rate</h2>
      <p>Your lr_at schedule: warmup, then cosine down to 10% of the peak.</p>
      <div class="chart"><canvas id="lr"></canvas></div>
    </div>
    <div class="card">
      <h2>Gradient norm</h2>
      <p>Before clipping. Red line: the clip (1.0). Isolated spikes are fine; a climbing trend isn't.</p>
      <div class="chart"><canvas id="grad"></canvas></div>
    </div>
    <div class="card">
      <h2>Throughput</h2>
      <p>Tokens per second. Dips usually mean the Mac was busy with something else.</p>
      <div class="chart"><canvas id="toks"></canvas></div>
    </div>
    <div class="card wide">
      <h2>Samples</h2>
      <p>What the model writes at each eval, newest first. Watch gibberish turn into words, then grammar, then staying on topic.</p>
      <div class="samples" id="samples"></div>
    </div>
  </div>
</main>

<script>
const $ = (id) => document.getElementById(id);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const REF_LOSS = 3.28;
let data = null, charts = {};

try { $("logx").checked = localStorage.getItem("logx") === "1";
      $("smooth").value = localStorage.getItem("smooth") ?? "0.9";
      $("xaxis").value = localStorage.getItem("xaxis") ?? "step"; } catch (e) {}
function remember() { try { localStorage.setItem("logx", $("logx").checked ? "1" : "0");
  localStorage.setItem("smooth", $("smooth").value); localStorage.setItem("xaxis", $("xaxis").value); } catch (e) {} }

function ema(ys, a) {
  // TensorBoard's smoothing: an exponential moving average, divided by
  // (1 - a^n) so the early points aren't dragged toward the starting value
  const out = []; let m = 0, n = 0;
  for (const y of ys) {
    if (!isFinite(y)) { out.push(null); continue; }
    n++; m = a * m + (1 - a) * y;
    out.push(m / (1 - Math.pow(a, n)));
  }
  return out;
}
const fmt = (x, d = 3) => (x === null || x === undefined || !isFinite(x)) ? "–" : x.toFixed(d);
const fmtTok = (t) => t >= 1e9 ? (t / 1e9).toFixed(2) + "B" : t >= 1e6 ? (t / 1e6).toFixed(1) + "M" : t.toLocaleString();

function xOf(step) {
  const bt = (data.config && data.config.batch_tokens) || 1;
  return $("xaxis").value === "tokens" ? step * bt / 1e6 : step;
}
function xTitle() { return $("xaxis").value === "tokens" ? "tokens seen (millions)" : "step"; }

function baseOpts(yTitle, extra = {}) {
  const grid = css("--line"), ink = css("--muted");
  return {
    animation: false, responsive: true, maintainAspectRatio: false, parsing: false, normalized: true,
    interaction: { mode: "nearest", axis: "x", intersect: false },
    plugins: { legend: { labels: { color: ink, boxWidth: 12 } },
               tooltip: { callbacks: { title: (it) => it.length ? `${xTitle()} ${Math.round(it[0].parsed.x * 100) / 100}` : "" } } },
    scales: {
      x: { type: $("logx").checked ? "logarithmic" : "linear", title: { display: true, text: xTitle(), color: ink },
           ticks: { color: ink }, grid: { color: grid } },
      y: { title: { display: true, text: yTitle, color: ink }, ticks: { color: ink }, grid: { color: grid }, ...extra },
    },
  };
}
function line(label, pts, color, o = {}) {
  return { label, data: pts, borderColor: color, backgroundColor: color, pointRadius: 0, borderWidth: 1.5, ...o };
}
function draw(id, datasets, opts) {
  if (charts[id]) { charts[id].data.datasets = datasets; charts[id].options = opts; charts[id].update("none"); return; }
  charts[id] = new Chart($(id), { type: "line", data: { datasets }, options: opts });
}

function render() {
  if (!data || !data.steps) return;
  const S = data.steps, E = data.evals;
  if (!S.length) {
    $("tiles").innerHTML = ""; $("samples").innerHTML = '<div class="empty">No steps logged yet.</div>';
    Object.values(charts).forEach(c => c.destroy()); charts = {}; return;
  }
  const a = parseFloat($("smooth").value);
  const pts = (key) => S.map(s => ({ x: xOf(s.step), y: s[key] }));
  const sm = ema(S.map(s => s.loss), a);
  const smPts = S.map((s, i) => ({ x: xOf(s.step), y: sm[i] }));
  const valPts = E.map(e => ({ x: xOf(e.step), y: e.val }));
  const xMin = xOf(S[0].step), xMax = xOf(Math.max(S[S.length - 1].step, 1));

  // tiles
  const last = S[S.length - 1], total = data.total || last.step;
  const bt = (data.config && data.config.batch_tokens) || 0;
  const bestVal = E.length ? Math.min(...E.map(e => e.val)) : null;
  const lastVal = E.length ? E[E.length - 1].val : null, prevVal = E.length > 1 ? E[E.length - 2].val : null;
  const back = S.find(s => s.step >= last.step - Math.max(10, Math.round(total * 0.05)));
  const i0 = S.indexOf(back), trend = i0 >= 0 ? sm[S.length - 1] - sm[i0] : null;
  const recentToks = S.slice(-50).reduce((t, s) => t + s.toks, 0) / Math.min(50, S.length);
  const pct = 100 * last.step / total;
  const tile = (k, v, d = "", cls = "") => `<div class="tile"><div class="k">${k}</div><div class="v ${cls}">${v}</div><div class="d">${d}</div></div>`;
  const dv = (lastVal !== null && prevVal !== null) ? lastVal - prevVal : null;
  $("tiles").innerHTML =
    tile("Progress", `${pct.toFixed(1)}%`, `step ${last.step.toLocaleString()} / ${total.toLocaleString()}${bt ? " · " + fmtTok(last.step * bt) + " tokens" : ""}` +
         `<div class="bar"><div style="width:${Math.min(100, pct)}%"></div></div>`) +
    tile("Time left", data.done ? "done" : (data.eta || "–"), data.mtime ? "log updated " + ago(data.mtime) : "") +
    tile("Loss (smoothed)", fmt(sm[S.length - 1]), trend === null ? "" : `${trend <= 0 ? "▼" : "▲"} ${fmt(Math.abs(trend))} over last ${last.step - back.step} steps`, trend !== null && trend > 0 ? "bad" : "") +
    tile("Val loss", fmt(lastVal), dv === null ? "first eval pending" : `${dv <= 0 ? "▼" : "▲"} ${fmt(Math.abs(dv))} vs previous eval`, dv !== null && dv > 0 ? "bad" : "good") +
    tile("Best val loss", fmt(bestVal), bestVal === null ? "" : `${fmt(bestVal - REF_LOSS)} above the 3.28 ballpark`) +
    tile("Speed", Math.round(recentToks).toLocaleString(), "tok/s, last 50 steps") +
    tile("Grad norm", fmt(last.grad, 2), `lr ${last.lr.toExponential(2)}`);

  // charts
  const lossMax = Math.min(11, Math.max(...S.slice(Math.min(5, S.length - 1)).map(s => s.loss).filter(isFinite)) + 0.2);
  draw("loss", [
    line("loss (each step)", pts("loss"), css("--train"), { borderWidth: 1 }),
    line(`smoothed (${a})`, smPts, css("--smooth"), { borderWidth: 2.5 }),
    line("val loss", valPts, css("--val"), { showLine: true, pointRadius: 4, borderWidth: 1.5 }),
    line("3.28 ballpark", [{ x: xMin, y: REF_LOSS }, { x: xMax, y: REF_LOSS }], css("--ref"), { borderDash: [6, 4], borderWidth: 1.5 }),
  ], baseOpts("cross-entropy loss", { suggestedMin: Math.min(REF_LOSS - 0.2, ...S.map(s => s.loss).filter(isFinite)), max: lossMax }));

  const deltas = E.slice(1).map((e, i) => ({ x: xOf(e.step), y: E[i].val - e.val }));
  const dOpts = baseOpts("val loss drop");
  dOpts.scales.x.type = "linear";
  if (charts.delta) charts.delta.destroy();
  charts.delta = new Chart($("delta"), { type: "bar", data: { datasets: [{
    label: "drop since previous eval", data: deltas,
    backgroundColor: deltas.map(d => d.y >= 0 ? css("--ref") : css("--clip")), barPercentage: 1, categoryPercentage: 1, maxBarThickness: 18,
  }] }, options: dOpts });

  draw("lr", [line("learning rate", pts("lr"), css("--lr"), { borderWidth: 2 })],
       baseOpts("lr", { ticks: { color: css("--muted"), callback: (v) => Number(v).toExponential(1) } }));
  draw("grad", [
    line("grad norm", pts("grad"), css("--grad"), { borderWidth: 1 }),
    line("clip 1.0", [{ x: xMin, y: 1 }, { x: xMax, y: 1 }], css("--clip"), { borderDash: [6, 4] }),
  ], baseOpts("L2 norm", { suggestedMin: 0 }));
  draw("toks", [line("tok/s", pts("toks"), css("--toks"), { borderWidth: 1.5 })], baseOpts("tokens / second", { suggestedMin: 0 }));

  // samples
  $("samples").innerHTML = data.samples.length ? data.samples.map(s =>
    `<div class="sample"><div class="s">step ${s.step.toLocaleString()}${bt ? " · " + fmtTok(s.step * bt) + " tokens" : ""} · val ${fmt(E.find(e => e.step === s.step)?.val)}</div>` +
    s.text.map(t => `<div class="t">${esc(t)}</div>`).join("") + "</div>").join("")
    : '<div class="empty">No samples yet: they appear at each eval.</div>';
}

function esc(s) { return s.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function ago(t) { const s = Date.now() / 1000 - t; return s < 90 ? Math.round(s) + "s ago" : s < 5400 ? Math.round(s / 60) + "m ago" : (s / 3600).toFixed(1) + "h ago"; }

async function load() {
  const run = $("run").value || new URLSearchParams(location.search).get("run") || "";
  try {
    const r = await fetch("/data" + (run ? "?run=" + encodeURIComponent(run) : ""), { cache: "no-store" });
    data = await r.json();
  } catch (e) { $("updated").textContent = "server not reachable"; return; }
  const sel = $("run");
  const opts = (data.runs || []).map(r => `<option${r === data.run ? " selected" : ""}>${esc(r)}</option>`).join("");
  if (sel.innerHTML !== opts) sel.innerHTML = opts;
  $("title").textContent = data.run ? `Training: ${data.run}` : "Training dashboard";
  $("header").textContent = data.header || (data.run ? "" : "No runs yet: start `make train` or `make smoke`.");
  $("updated").textContent = "refreshed " + new Date().toLocaleTimeString();
  render();
}

$("run").addEventListener("change", () => { history.replaceState(null, "", "?run=" + encodeURIComponent($("run").value)); load(); });
["logx", "smooth", "xaxis"].forEach(id => $(id).addEventListener("input", () => { remember(); render(); }));
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { Object.values(charts).forEach(c => c.destroy()); charts = {}; render(); });
load();
setInterval(load, 30000);
</script>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="fineweb-124m", help="shown first if it exists (pick others in the page)")
    p.add_argument("--port", type=int, default=8100)
    args = p.parse_args()
    Handler.default_run = args.run
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"dashboard: http://127.0.0.1:{args.port}   (Ctrl-C to stop; reads runs/*/train.log)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
