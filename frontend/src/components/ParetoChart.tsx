import type { OptimizeCandidate } from "../types";

interface Props {
  candidates: OptimizeCandidate[];
  xKey: string;
  yKey: string;
  xLabel: string;
  yLabel: string;
}

export function ParetoChart({ candidates, xKey, yKey, xLabel, yLabel }: Props) {
  const width = 420;
  const height = 260;
  const pad = 36;

  const xs = candidates.map((c) => c.objective_scores[xKey] ?? 0);
  const ys = candidates.map((c) => c.objective_scores[yKey] ?? 0);
  const minX = Math.min(...xs, 0);
  const maxX = Math.max(...xs, 100);
  const minY = Math.min(...ys, 0);
  const maxY = Math.max(...ys, 100);

  const sx = (v: number) =>
    pad + ((v - minX) / Math.max(maxX - minX, 1e-6)) * (width - pad * 2);
  const sy = (v: number) =>
    height - pad - ((v - minY) / Math.max(maxY - minY, 1e-6)) * (height - pad * 2);

  const pareto = candidates
    .filter((c) => c.is_pareto_optimal)
    .slice()
    .sort(
      (a, b) =>
        (a.objective_scores[xKey] ?? 0) - (b.objective_scores[xKey] ?? 0),
    );

  const path = pareto
    .map((c, i) => {
      const x = sx(c.objective_scores[xKey] ?? 0);
      const y = sy(c.objective_scores[yKey] ?? 0);
      return `${i === 0 ? "M" : "L"} ${x} ${y}`;
    })
    .join(" ");

  return (
    <div className="pareto">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Pareto front">
        <rect x="0" y="0" width={width} height={height} className="pareto__bg" />
        <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} className="pareto__axis" />
        <line x1={pad} y1={pad} x2={pad} y2={height - pad} className="pareto__axis" />
        <text x={width / 2} y={height - 8} textAnchor="middle" className="pareto__label">
          {xLabel}
        </text>
        <text
          x={14}
          y={height / 2}
          textAnchor="middle"
          className="pareto__label"
          transform={`rotate(-90 14 ${height / 2})`}
        >
          {yLabel}
        </text>
        {path && <path d={path} className="pareto__front" />}
        {candidates.map((c) => (
          <circle
            key={c.name}
            cx={sx(c.objective_scores[xKey] ?? 0)}
            cy={sy(c.objective_scores[yKey] ?? 0)}
            r={c.is_pareto_optimal ? 5.5 : 4}
            className={c.is_pareto_optimal ? "pareto__point pareto__point--front" : "pareto__point"}
          >
            <title>
              {c.name}: {xLabel}={(c.objective_scores[xKey] ?? 0).toFixed(1)}, {yLabel}=
              {(c.objective_scores[yKey] ?? 0).toFixed(1)}, score={c.weighted_score.toFixed(1)}
            </title>
          </circle>
        ))}
      </svg>
      <p className="muted">● Pareto Front / ○ その他候補（定量スコア空間）</p>
    </div>
  );
}
