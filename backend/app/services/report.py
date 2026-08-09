"""HTML experiment reports (print → PDF from the browser)."""

from __future__ import annotations

import html
from typing import Any


def experiment_report_html(experiment: dict[str, Any]) -> str:
    """Build a self-contained printable HTML report."""
    name = html.escape(str(experiment.get("name") or experiment.get("id") or "Experiment"))
    goal = html.escape(str(experiment.get("goal_id") or "-"))
    strategy = html.escape(str(experiment.get("strategy") or "-"))
    created = html.escape(str(experiment.get("created_at") or "-"))
    best = html.escape(str(experiment.get("best_by_weighted_score") or "-"))
    best_score = experiment.get("best_weighted_score")
    best_score_s = f"{float(best_score):.2f}" if isinstance(best_score, (int, float)) else "-"
    tags = experiment.get("tags") or []
    notes = experiment.get("notes") or experiment.get("memo") or ""
    tags_html = " ".join(
        f'<span class="tag">{html.escape(str(t))}</span>' for t in tags
    ) or '<span class="muted">no tags</span>'
    notes_html = html.escape(str(notes)) if notes else '<span class="muted">—</span>'

    input_img = experiment.get("image_base64")
    input_block = (
        f'<img src="data:image/png;base64,{input_img}" alt="input" />'
        if input_img
        else '<p class="muted">No input preview</p>'
    )

    rows = []
    for cand in experiment.get("candidates") or []:
        cname = html.escape(str(cand.get("name") or "-"))
        score = cand.get("weighted_score")
        score_s = f"{float(score):.2f}" if isinstance(score, (int, float)) else "-"
        template = html.escape(" → ".join(cand.get("template") or []))
        elapsed = cand.get("total_elapsed_ms")
        elapsed_s = f"{float(elapsed):.1f}" if isinstance(elapsed, (int, float)) else "-"
        pareto = "yes" if cand.get("is_pareto_optimal") else ""
        img = cand.get("output_base64")
        img_html = (
            f'<img src="data:image/png;base64,{img}" alt="{cname}" />' if img else ""
        )
        metrics = (cand.get("evaluation") or {}).get("metrics") or {}
        metric_items = "".join(
            f"<li><code>{html.escape(k)}</code>: {float(v):.4f}</li>"
            for k, v in sorted(metrics.items())
            if isinstance(v, (int, float))
        )
        rows.append(
            f"""
            <article class="cand">
              <header>
                <h3>{cname}{" · Pareto" if pareto else ""}</h3>
                <strong>score {score_s}</strong>
              </header>
              <p class="mono">{template}</p>
              <p class="muted">{elapsed_s} ms</p>
              {img_html}
              <ul class="metrics">{metric_items}</ul>
            </article>
            """
        )

    budget = experiment.get("budget_history") or []
    budget_points = ""
    if budget:
        max_score = max(
            (float(p["best_score"]) for p in budget if p.get("best_score") is not None),
            default=1.0,
        ) or 1.0
        pts = []
        for i, p in enumerate(budget):
            x = 40 + (i / max(len(budget) - 1, 1)) * 520
            y_score = p.get("best_score")
            y = 160 - (float(y_score) / max_score) * 130 if y_score is not None else 160
            pts.append(f"{x:.1f},{y:.1f}")
        budget_points = f'<polyline fill="none" stroke="#0f766e" stroke-width="2" points="{" ".join(pts)}" />'

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="utf-8" />
  <title>Report · {name}</title>
  <style>
    :root {{
      --ink: #14212b;
      --muted: #5b6b76;
      --line: #d5dde3;
      --accent: #0f766e;
      --bg: #f7f4ef;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at 10% 0%, #e7eef2 0%, transparent 40%),
        linear-gradient(180deg, #fbf8f3, var(--bg));
      padding: 32px;
    }}
    h1 {{ font-family: "Fraunces", Georgia, serif; font-weight: 600; margin: 0 0 8px; }}
    h2 {{ margin: 28px 0 12px; font-size: 1.1rem; }}
    .meta {{ color: var(--muted); font-size: 0.92rem; }}
    .mono {{ font-family: "IBM Plex Mono", Consolas, monospace; font-size: 0.85rem; }}
    .muted {{ color: var(--muted); }}
    .tag {{
      display: inline-block;
      margin: 2px 4px 2px 0;
      padding: 2px 8px;
      border: 1px solid var(--line);
      background: #fff;
      font-size: 0.8rem;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
      margin-top: 16px;
    }}
    .panel {{
      background: rgba(255,255,255,0.72);
      border: 1px solid var(--line);
      padding: 16px;
    }}
    img {{ max-width: 100%; height: auto; display: block; border: 1px solid var(--line); }}
    .cands {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
      gap: 14px;
    }}
    .cand header {{ display: flex; justify-content: space-between; gap: 8px; }}
    .metrics {{ padding-left: 18px; font-size: 0.85rem; }}
    .actions {{ margin: 16px 0 24px; }}
    .actions button {{
      background: var(--accent);
      color: white;
      border: 0;
      padding: 10px 16px;
      cursor: pointer;
      font-size: 0.95rem;
    }}
    @media print {{
      body {{ background: white; padding: 12px; }}
      .actions {{ display: none; }}
      .panel, .cand {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div class="actions">
    <button onclick="window.print()">Print / Save as PDF</button>
  </div>
  <h1>{name}</h1>
  <p class="meta mono">goal={goal} · strategy={strategy} · created={created}</p>
  <p class="meta">Best: <strong>{best}</strong> (score {best_score_s})</p>
  <p>Tags: {tags_html}</p>
  <p>Notes: {notes_html}</p>

  <div class="grid">
    <section class="panel">
      <h2>Input</h2>
      {input_block}
    </section>
    <section class="panel">
      <h2>Search Budget</h2>
      <svg viewBox="0 0 600 180" width="100%" height="180" role="img" aria-label="budget chart">
        <rect x="0" y="0" width="600" height="180" fill="#fff" stroke="#d5dde3"/>
        <text x="40" y="20" fill="#5b6b76" font-size="12">best score vs trial</text>
        {budget_points}
      </svg>
    </section>
  </div>

  <h2>Candidates</h2>
  <div class="cands">
    {"".join(rows) or '<p class="muted">No candidates</p>'}
  </div>
</body>
</html>
"""
