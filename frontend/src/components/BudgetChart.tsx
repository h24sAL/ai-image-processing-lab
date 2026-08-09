import type { BudgetPoint, OptimizeProgressEvent } from "../types";

interface Props {
  history: BudgetPoint[];
  progress?: OptimizeProgressEvent | null;
}

export function BudgetChart({ history, progress }: Props) {
  const points = history.length
    ? history
    : (progress?.budget_history ?? []);
  const width = 420;
  const height = 140;
  const pad = 28;
  const scores = points
    .map((p) => p.best_score)
    .filter((v): v is number => typeof v === "number");
  const maxScore = Math.max(...scores, 1);
  const minScore = Math.min(...scores, 0);
  const span = Math.max(maxScore - minScore, 1e-6);

  const polyline = points
    .map((p, i) => {
      const x = pad + (i / Math.max(points.length - 1, 1)) * (width - pad * 2);
      const yVal = typeof p.best_score === "number" ? p.best_score : minScore;
      const y = height - pad - ((yVal - minScore) / span) * (height - pad * 2);
      return `${x},${y}`;
    })
    .join(" ");

  const trial = progress?.trial ?? points.length;
  const total = progress?.total_trials ?? points.length;
  const pct = total > 0 ? Math.min(100, Math.round((trial / total) * 100)) : 0;

  return (
    <div className="budget-chart">
      <div className="budget-chart__meta">
        <span>
          Trial {trial}/{total || "—"} ({pct}%)
        </span>
        <span className="mono">
          best {progress?.best_score?.toFixed(1) ?? scores.at(-1)?.toFixed(1) ?? "—"}
          {progress?.best_name ? ` · ${progress.best_name}` : ""}
        </span>
        <span className="muted mono">
          {((progress?.elapsed_ms ?? points.at(-1)?.elapsed_ms ?? 0) / 1000).toFixed(1)}s
        </span>
      </div>
      <div className="budget-chart__bar">
        <span style={{ width: `${pct}%` }} />
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} width="100%" height={height} role="img">
        <rect x="0" y="0" width={width} height={height} className="budget-chart__bg" />
        <text x={pad} y={16} className="budget-chart__label">
          best score vs trial (search budget)
        </text>
        {polyline && (
          <polyline
            fill="none"
            stroke="currentColor"
            strokeWidth="2.2"
            points={polyline}
            className="budget-chart__line"
          />
        )}
      </svg>
      {progress?.current_name && (
        <p className="muted mono">
          now: {progress.current_name}
          {progress.current_score != null ? ` → ${progress.current_score.toFixed(1)}` : ""}
          {progress.message ? ` · ${progress.message}` : ""}
        </p>
      )}
    </div>
  );
}
