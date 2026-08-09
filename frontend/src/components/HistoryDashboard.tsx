import type { HistoryDashboard as Dashboard } from "../types";

interface Props {
  data: Dashboard | null;
  busy: boolean;
  onRefresh: () => void;
}

export function HistoryDashboard({ data, busy, onRefresh }: Props) {
  if (!data) {
    return (
      <section className="panel panel--wide">
        <header className="panel__header">
          <h2>History Dashboard</h2>
          <p>Score×Time / パラメータ感度</p>
        </header>
        <button type="button" disabled={busy} onClick={onRefresh}>
          Load Dashboard
        </button>
      </section>
    );
  }

  const series = data.score_over_time;
  const width = 560;
  const height = 160;
  const pad = 24;
  const scores = series.map((s) => s.score);
  const max = Math.max(...scores, 1);
  const min = Math.min(...scores, 0);
  const span = Math.max(max - min, 1e-6);
  const poly = series
    .map((s, i) => {
      const x = pad + (i / Math.max(series.length - 1, 1)) * (width - pad * 2);
      const y = height - pad - ((s.score - min) / span) * (height - pad * 2);
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>History Dashboard</h2>
        <p>
          {data.experiment_count} experiments · Score over time · param sensitivity
        </p>
      </header>
      <button type="button" disabled={busy} onClick={onRefresh}>
        Refresh Dashboard
      </button>

      <div className="dashboard-grid">
        <div className="dashboard-card">
          <h3>Score × Time</h3>
          <svg viewBox={`0 0 ${width} ${height}`} width="100%" height={height}>
            <rect x="0" y="0" width={width} height={height} className="budget-chart__bg" />
            {poly && (
              <polyline
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                points={poly}
                className="budget-chart__line"
              />
            )}
          </svg>
        </div>

        <div className="dashboard-card">
          <h3>By Goal</h3>
          <ul className="dash-list">
            {data.by_goal.map((g) => (
              <li key={g.key}>
                <span>{g.key}</span>
                <strong>{g.mean_score.toFixed(1)}</strong>
                <span className="muted">n={g.count}</span>
              </li>
            ))}
            {data.by_goal.length === 0 && <li className="muted">No data</li>}
          </ul>
        </div>

        <div className="dashboard-card">
          <h3>By Strategy</h3>
          <ul className="dash-list">
            {data.by_strategy.map((g) => (
              <li key={g.key}>
                <span>{g.key}</span>
                <strong>{g.mean_score.toFixed(1)}</strong>
                <span className="muted">n={g.count}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="dashboard-card">
          <h3>By Tag</h3>
          <ul className="dash-list">
            {data.by_tag.map((g) => (
              <li key={g.key}>
                <span className="tag">{g.key}</span>
                <strong>{g.mean_score.toFixed(1)}</strong>
                <span className="muted">n={g.count}</span>
              </li>
            ))}
            {data.by_tag.length === 0 && <li className="muted">タグ付き実験がありません</li>}
          </ul>
        </div>
      </div>

      <div className="dashboard-card">
        <h3>Param Sensitivity (spread of mean score)</h3>
        <ul className="dash-list dash-list--wide">
          {data.param_sensitivity.slice(0, 12).map((p) => (
            <li key={p.parameter}>
              <code>{p.parameter}</code>
              <strong>Δ {p.spread.toFixed(1)}</strong>
              <span className="muted mono">
                {p.values
                  .slice(0, 4)
                  .map((v) => `${v.value}:${v.mean_score.toFixed(0)}`)
                  .join(" · ")}
              </span>
            </li>
          ))}
          {data.param_sensitivity.length === 0 && (
            <li className="muted">候補パラメータが足りません</li>
          )}
        </ul>
      </div>
    </section>
  );
}
