import type { RunDetail } from "../types";
import { formatMetric } from "../utils/pipeline";

interface Props {
  run: RunDetail | null;
}

export function StudyResultsView({ run }: Props) {
  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>Study Results</h2>
        <p>split ごとの aggregate metrics</p>
      </header>
      {!run ? (
        <p className="muted">Run を選択すると集計結果が表示されます。</p>
      ) : (
        <div className="dashboard-grid">
          {run.split_aggregates.map((aggregate) => (
            <div key={aggregate.split} className="dashboard-card">
              <h3>{aggregate.split}</h3>
              <ul className="dash-list dash-list--wide">
                {Object.entries(aggregate.metrics).map(([metric, stat]) => (
                  <li key={metric}>
                    <span>{metric}</span>
                    <strong>{formatMetric(stat.mean ?? undefined)}</strong>
                    <span className="muted mono">
                      median {formatMetric(stat.median ?? undefined)} · CI [{formatMetric(
                        stat.ci95_low ?? undefined,
                      )}
                      , {formatMetric(stat.ci95_high ?? undefined)}]
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
