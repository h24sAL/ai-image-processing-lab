import type { StudyComparison } from "../types";
import { formatMetric } from "../utils/pipeline";

interface Props {
  comparisons: StudyComparison[];
}

export function StatSummaryPanel({ comparisons }: Props) {
  return (
    <div className="dashboard-card">
      <h3>Stat Summary</h3>
      <ul className="dash-list dash-list--wide">
        {comparisons.map((item) => (
          <li key={`${item.metric}-${item.split}`}>
            <span>
              {item.metric} / {item.split}
            </span>
            <strong>p={formatMetric(item.corrected_p_value ?? item.p_value ?? undefined)}</strong>
            <span className="muted mono">
              effect {formatMetric(item.effect_size ?? undefined)} · n={item.n_pairs}
            </span>
          </li>
        ))}
        {comparisons.length === 0 && <li className="muted">比較結果はまだありません。</li>}
      </ul>
    </div>
  );
}
