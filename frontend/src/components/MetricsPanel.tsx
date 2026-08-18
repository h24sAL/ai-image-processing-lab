import type { EvaluationResult } from "../types";
import { formatMetric } from "../utils/pipeline";
import { metricBadge, metricEntries, metricLabel, metricRatio } from "../utils/metricMeta";

interface Props {
  evaluation: EvaluationResult | null;
  elapsedMs?: number;
  title?: string;
}

export function MetricsPanel({ evaluation, elapsedMs, title = "Evaluation" }: Props) {
  if (!evaluation) {
    return (
      <section className="panel">
        <header className="panel__header">
          <h2>{title}</h2>
        </header>
        <p className="muted">Pipeline を実行すると定量評価が表示されます。</p>
      </section>
    );
  }

  const entries = metricEntries(evaluation).map((entry) =>
    entry.id === "processing_time_ms" && elapsedMs !== undefined
      ? { ...entry, value: elapsedMs }
      : entry,
  );

  return (
    <section className="panel">
      <header className="panel__header">
        <h2>{title}</h2>
        <p>定量指標（AI推薦ではなく実測値）</p>
      </header>
      <ul className="metrics">
        {entries.map(({ id, value, detail }) => {
          const badge = metricBadge(detail);
          const unavailable = detail?.status === "unavailable" || value == null;
          const ratio = unavailable ? 0 : metricRatio(id, value);
          return (
            <li key={id}>
              <div className="metrics__row">
                <span>
                  {metricLabel(id, detail)}
                  {badge ? ` (${badge})` : ""}
                </span>
                <strong>{unavailable ? "N/A" : formatMetric(value)}</strong>
              </div>
              <div className="bar">
                <span style={{ width: `${ratio * 100}%` }} />
              </div>
              {detail?.note && <small className="muted">{detail.note}</small>}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
