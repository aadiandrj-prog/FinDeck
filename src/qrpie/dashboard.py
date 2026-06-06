"""Static dashboard renderer."""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
from pathlib import Path

from qrpie.backtester import BacktestResult
from qrpie.optimization import OptimizationResult
from qrpie.risk import RiskReport, analytics_payload


@dataclass(frozen=True)
class DashboardContext:
    title: str
    training_start: str
    training_end: str
    backtest_start: str
    backtest_end: str
    volatility_estimates: dict[str, float]
    optimization: OptimizationResult
    backtest: BacktestResult
    risk_report: RiskReport


def _format_percent(value: float) -> str:
    return f"{value * 100.0:,.2f}%"


def _format_money(value: float) -> str:
    return f"${value:,.0f}"


def _metric_cards(report: RiskReport) -> str:
    metrics = [
        ("Final Equity", _format_money(report.final_equity), "Capital after event-driven execution"),
        ("Total Return", _format_percent(report.total_return), "Cumulative out-of-sample performance"),
        ("Ann. Return", _format_percent(report.annualized_return), "Compounded annualized return"),
        ("Ann. Volatility", _format_percent(report.annualized_volatility), "Realized annualized volatility"),
        ("Sharpe", f"{report.sharpe:,.2f}", "Excess return per unit volatility"),
        ("Max Drawdown", _format_percent(report.max_drawdown), "Largest peak-to-trough decline"),
        ("VaR 95", _format_percent(report.historical_var_95), "Historical one-day value at risk"),
        ("CVaR 95", _format_percent(report.historical_cvar_95), "Average loss inside the 5% tail"),
    ]
    cards = []
    for label, value, caption in metrics:
        cards.append(
            f"""
            <article class="metric-card">
              <span>{html.escape(label)}</span>
              <strong>{html.escape(value)}</strong>
              <small>{html.escape(caption)}</small>
            </article>
            """
        )
    return "\n".join(cards)


def _allocation_rows(context: DashboardContext) -> str:
    rows = []
    for asset in context.optimization.assets:
        weight = context.optimization.weights.get(asset, 0.0)
        contribution = context.optimization.risk_contributions.get(asset, 0.0)
        volatility = context.volatility_estimates.get(asset, 0.0)
        rows.append(
            f"""
            <tr>
              <td>{html.escape(asset)}</td>
              <td><div class="bar-track"><span style="width:{max(weight, 0.0) * 100.0:.2f}%"></span></div></td>
              <td>{_format_percent(weight)}</td>
              <td>{_format_percent(contribution)}</td>
              <td>{_format_percent(volatility)}</td>
            </tr>
            """
        )
    return "\n".join(rows)


def _trade_rows(result: BacktestResult) -> str:
    rows = []
    for trade in result.trades[-12:]:
        rows.append(
            f"""
            <tr>
              <td>{html.escape(trade.date)}</td>
              <td>{html.escape(trade.asset)}</td>
              <td><span class="side {html.escape(trade.side.lower())}">{html.escape(trade.side)}</span></td>
              <td>{trade.quantity:,.2f}</td>
              <td>${trade.price:,.2f}</td>
              <td>${trade.notional:,.0f}</td>
            </tr>
            """
        )
    return "\n".join(rows)


def _dashboard_payload(context: DashboardContext) -> dict[str, object]:
    payload = analytics_payload(context.backtest)
    return {
        "title": context.title,
        "risk": context.risk_report.as_dict(),
        "equity": payload["equity"],
        "trades": payload["trades"],
        "weights": context.optimization.weights,
        "riskContributions": context.optimization.risk_contributions,
        "volatility": context.volatility_estimates,
        "optimizer": {
            "expectedReturn": context.optimization.expected_return,
            "volatility": context.optimization.volatility,
            "sharpe": context.optimization.sharpe,
            "iterations": context.optimization.iterations,
        },
    }


def render_dashboard(context: DashboardContext, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    data = json.dumps(_dashboard_payload(context), separators=(",", ":"))
    template = _template()
    html_output = (
        template.replace("__TITLE__", html.escape(context.title))
        .replace("__METRIC_CARDS__", _metric_cards(context.risk_report))
        .replace("__ALLOCATION_ROWS__", _allocation_rows(context))
        .replace("__TRADE_ROWS__", _trade_rows(context.backtest))
        .replace("__TRAINING_WINDOW__", f"{context.training_start} to {context.training_end}")
        .replace("__BACKTEST_WINDOW__", f"{context.backtest_start} to {context.backtest_end}")
        .replace("__DATA__", data)
    )
    output.write_text(html_output, encoding="utf-8")
    return output


def _template() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f4f7f8;
      --panel: #ffffff;
      --panel-strong: #eef4f2;
      --text: #172126;
      --muted: #64727a;
      --line: #d9e2e2;
      --teal: #147d7e;
      --blue: #2f5f98;
      --gold: #b3831b;
      --red: #b84a52;
      --green: #2f7d52;
      --shadow: 0 12px 28px rgba(24, 39, 45, 0.08);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-width: 320px;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }

    .shell {
      width: min(1440px, 100%);
      margin: 0 auto;
      padding: 24px;
    }

    .topbar {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 20px;
      align-items: center;
      padding: 20px 0 18px;
    }

    h1, h2, h3, p { margin: 0; }

    h1 {
      font-size: clamp(24px, 4vw, 42px);
      line-height: 1.05;
      font-weight: 780;
      letter-spacing: 0;
    }

    .meta {
      display: grid;
      gap: 6px;
      justify-items: end;
      color: var(--muted);
      font-size: 13px;
      white-space: nowrap;
    }

    .pipeline {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin: 8px 0 18px;
    }

    .pipeline div {
      border: 1px solid var(--line);
      background: var(--panel);
      border-radius: 8px;
      padding: 12px 14px;
      min-height: 64px;
      box-shadow: var(--shadow);
    }

    .pipeline span {
      display: block;
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      font-weight: 760;
      margin-bottom: 7px;
    }

    .pipeline strong {
      display: block;
      font-size: 14px;
      line-height: 1.2;
    }

    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin: 12px 0 18px;
    }

    .metric-card, .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }

    .metric-card {
      min-height: 132px;
      padding: 16px;
      display: grid;
      align-content: space-between;
      gap: 8px;
    }

    .metric-card span {
      color: var(--muted);
      font-size: 12px;
      font-weight: 760;
      text-transform: uppercase;
    }

    .metric-card strong {
      font-size: clamp(22px, 3vw, 32px);
      line-height: 1;
      letter-spacing: 0;
    }

    .metric-card small {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
    }

    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(360px, 0.65fr);
      gap: 14px;
      align-items: start;
    }

    .stack {
      display: grid;
      gap: 14px;
    }

    .panel {
      padding: 16px;
      min-width: 0;
    }

    .panel-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 16px;
      margin-bottom: 12px;
    }

    .panel h2 {
      font-size: 16px;
      line-height: 1.2;
      font-weight: 780;
    }

    .panel-header span {
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }

    canvas {
      display: block;
      width: 100%;
      height: 280px;
    }

    .short-chart {
      height: 220px;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
    }

    th, td {
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      font-size: 13px;
      text-align: right;
      vertical-align: middle;
      overflow-wrap: anywhere;
    }

    th {
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      font-weight: 780;
    }

    td:first-child, th:first-child { text-align: left; }

    .allocation-table td:first-child,
    .allocation-table th:first-child {
      white-space: nowrap;
      overflow-wrap: normal;
    }

    tr:last-child td { border-bottom: 0; }

    .bar-track {
      height: 10px;
      min-width: 86px;
      background: #e8eeee;
      border-radius: 999px;
      overflow: hidden;
    }

    .bar-track span {
      display: block;
      height: 100%;
      background: var(--teal);
      border-radius: 999px;
    }

    .side {
      display: inline-grid;
      min-width: 50px;
      justify-content: center;
      padding: 4px 7px;
      border-radius: 6px;
      font-size: 11px;
      font-weight: 780;
    }

    .side.buy {
      color: var(--green);
      background: rgba(47, 125, 82, 0.12);
    }

    .side.sell {
      color: var(--red);
      background: rgba(184, 74, 82, 0.12);
    }

    .footer {
      color: var(--muted);
      font-size: 12px;
      padding: 18px 0 8px;
    }

    @media (max-width: 980px) {
      .shell { padding: 16px; }
      .topbar { grid-template-columns: 1fr; }
      .meta { justify-items: start; white-space: normal; }
      .pipeline { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .grid { grid-template-columns: 1fr; }
    }

    @media (max-width: 620px) {
      .shell { padding: 12px; }
      .pipeline, .metrics { grid-template-columns: 1fr; }
      .panel { padding: 12px; }
      canvas { height: 240px; }
      th, td { padding: 9px 6px; font-size: 12px; }
      .panel-header { align-items: start; flex-direction: column; gap: 4px; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header class="topbar">
      <h1>__TITLE__</h1>
      <div class="meta">
        <span>Training: __TRAINING_WINDOW__</span>
        <span>Backtest: __BACKTEST_WINDOW__</span>
      </div>
    </header>

    <section class="pipeline" aria-label="Engine pipeline">
      <div><span>Layer 01</span><strong>Data &amp; Simulation</strong></div>
      <div><span>Layer 02</span><strong>Optimization</strong></div>
      <div><span>Layer 03</span><strong>Event-Driven Backtest</strong></div>
      <div><span>Layer 04</span><strong>Risk &amp; Analytics</strong></div>
    </section>

    <section class="metrics" aria-label="Risk metrics">
      __METRIC_CARDS__
    </section>

    <section class="grid">
      <div class="stack">
        <article class="panel">
          <div class="panel-header">
            <h2>Equity Curve</h2>
            <span id="optimizerSummary"></span>
          </div>
          <canvas id="equityChart" aria-label="Equity curve"></canvas>
        </article>

        <article class="panel">
          <div class="panel-header">
            <h2>Drawdown &amp; Daily Returns</h2>
            <span>One-day observations</span>
          </div>
          <canvas id="riskChart" class="short-chart" aria-label="Drawdown and daily return chart"></canvas>
        </article>
      </div>

      <div class="stack">
        <article class="panel">
          <div class="panel-header">
            <h2>Allocation &amp; Risk</h2>
            <span>Optimized weights</span>
          </div>
          <table class="allocation-table">
            <thead>
              <tr>
                <th>Asset</th>
                <th>Weight</th>
                <th>Weight</th>
                <th>Risk</th>
                <th>EWMA Vol</th>
              </tr>
            </thead>
            <tbody>
              __ALLOCATION_ROWS__
            </tbody>
          </table>
        </article>

        <article class="panel">
          <div class="panel-header">
            <h2>Return Distribution</h2>
            <span>VaR tail</span>
          </div>
          <canvas id="histogramChart" class="short-chart" aria-label="Return distribution"></canvas>
        </article>

        <article class="panel">
          <div class="panel-header">
            <h2>Recent Trades</h2>
            <span>Latest fills</span>
          </div>
          <table>
            <thead>
              <tr>
                <th>Date</th>
                <th>Asset</th>
                <th>Side</th>
                <th>Qty</th>
                <th>Price</th>
                <th>Notional</th>
              </tr>
            </thead>
            <tbody>
              __TRADE_ROWS__
            </tbody>
          </table>
        </article>
      </div>
    </section>

    <footer class="footer">Synthetic market data, out-of-sample backtest, historical tail-risk analytics.</footer>
  </main>

  <script>
    const data = __DATA__;

    const colors = {
      text: "#172126",
      muted: "#64727a",
      line: "#d9e2e2",
      teal: "#147d7e",
      blue: "#2f5f98",
      gold: "#b3831b",
      red: "#b84a52"
    };

    const money = new Intl.NumberFormat("en-US", {
      style: "currency",
      currency: "USD",
      maximumFractionDigits: 0
    });

    function pct(value) {
      return `${(value * 100).toFixed(2)}%`;
    }

    function setupCanvas(canvas) {
      const ratio = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.floor(rect.width * ratio));
      canvas.height = Math.max(1, Math.floor(rect.height * ratio));
      const ctx = canvas.getContext("2d");
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      return { ctx, width: rect.width, height: rect.height };
    }

    function range(values) {
      let min = Math.min(...values);
      let max = Math.max(...values);
      if (Math.abs(max - min) < 1e-12) {
        max += 1;
        min -= 1;
      }
      return [min, max];
    }

    function drawGrid(ctx, width, height, padding) {
      ctx.strokeStyle = colors.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i <= 4; i += 1) {
        const y = padding.top + ((height - padding.top - padding.bottom) * i / 4);
        ctx.moveTo(padding.left, y);
        ctx.lineTo(width - padding.right, y);
      }
      ctx.stroke();
    }

    function drawLineChart(canvas, series, key, color, formatter) {
      const { ctx, width, height } = setupCanvas(canvas);
      const padding = { top: 16, right: 18, bottom: 30, left: 66 };
      const values = series.map(point => point[key]);
      const [min, max] = range(values);
      const plotW = width - padding.left - padding.right;
      const plotH = height - padding.top - padding.bottom;

      ctx.clearRect(0, 0, width, height);
      drawGrid(ctx, width, height, padding);

      ctx.fillStyle = colors.muted;
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(formatter(max), padding.left - 8, padding.top + 4);
      ctx.fillText(formatter(min), padding.left - 8, height - padding.bottom);

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      values.forEach((value, index) => {
        const x = padding.left + (plotW * index / Math.max(values.length - 1, 1));
        const y = padding.top + plotH - ((value - min) / (max - min)) * plotH;
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    function drawRiskChart(canvas, series) {
      const { ctx, width, height } = setupCanvas(canvas);
      const padding = { top: 16, right: 18, bottom: 28, left: 58 };
      const values = series.map(point => point.drawdown);
      const returns = series.map(point => point.return);
      const [min, max] = range(values.concat(returns));
      const plotW = width - padding.left - padding.right;
      const plotH = height - padding.top - padding.bottom;

      ctx.clearRect(0, 0, width, height);
      drawGrid(ctx, width, height, padding);

      returns.forEach((value, index) => {
        const x = padding.left + (plotW * index / Math.max(returns.length - 1, 1));
        const yZero = padding.top + plotH - ((0 - min) / (max - min)) * plotH;
        const y = padding.top + plotH - ((value - min) / (max - min)) * plotH;
        ctx.strokeStyle = value >= 0 ? "rgba(47, 125, 82, 0.34)" : "rgba(184, 74, 82, 0.34)";
        ctx.beginPath();
        ctx.moveTo(x, yZero);
        ctx.lineTo(x, y);
        ctx.stroke();
      });

      ctx.strokeStyle = colors.red;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      values.forEach((value, index) => {
        const x = padding.left + (plotW * index / Math.max(values.length - 1, 1));
        const y = padding.top + plotH - ((value - min) / (max - min)) * plotH;
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    function drawHistogram(canvas, series) {
      const { ctx, width, height } = setupCanvas(canvas);
      const padding = { top: 16, right: 18, bottom: 28, left: 36 };
      const values = series.slice(1).map(point => point.return);
      const [min, max] = range(values);
      const binCount = 24;
      const bins = Array.from({ length: binCount }, () => 0);
      values.forEach(value => {
        const rawIndex = Math.floor(((value - min) / (max - min)) * binCount);
        const index = Math.max(0, Math.min(binCount - 1, rawIndex));
        bins[index] += 1;
      });
      const maxBin = Math.max(...bins, 1);
      const plotW = width - padding.left - padding.right;
      const plotH = height - padding.top - padding.bottom;
      const varCutoff = -data.risk.historical_var_95;

      ctx.clearRect(0, 0, width, height);
      bins.forEach((count, index) => {
        const binStart = min + ((max - min) * index / binCount);
        const barWidth = plotW / binCount - 2;
        const barHeight = (count / maxBin) * plotH;
        const x = padding.left + index * (plotW / binCount);
        const y = padding.top + plotH - barHeight;
        ctx.fillStyle = binStart <= varCutoff ? colors.red : colors.blue;
        ctx.globalAlpha = binStart <= varCutoff ? 0.82 : 0.72;
        ctx.fillRect(x, y, Math.max(1, barWidth), barHeight);
      });
      ctx.globalAlpha = 1;
      ctx.fillStyle = colors.muted;
      ctx.font = "12px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`Worst ${pct(min)}`, padding.left, height - 6);
      ctx.textAlign = "right";
      ctx.fillText(`Best ${pct(max)}`, width - padding.right, height - 6);
    }

    function renderCharts() {
      drawLineChart(document.getElementById("equityChart"), data.equity, "equity", colors.teal, money.format);
      drawRiskChart(document.getElementById("riskChart"), data.equity);
      drawHistogram(document.getElementById("histogramChart"), data.equity);
      document.getElementById("optimizerSummary").textContent =
        `Optimizer Sharpe ${data.optimizer.sharpe.toFixed(2)} | Iterations ${data.optimizer.iterations}`;
    }

    renderCharts();
    window.addEventListener("resize", renderCharts);
  </script>
</body>
</html>
"""
