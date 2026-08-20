import type { StudyDetail, StudySummary } from "../types";
import { lifecycleLabel } from "../utils/studyLifecycle";

interface Props {
  items: StudySummary[];
  selected: StudyDetail | null;
  busy: boolean;
  onRefresh: () => void;
  onSelect: (id: string) => void;
}

export function StudyHistory({ items, selected, busy, onRefresh, onSelect }: Props) {
  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Study History</h2>
        <p>dataset 単位の study 一覧</p>
      </header>
      <button type="button" disabled={busy} onClick={onRefresh}>
        Refresh
      </button>
      <ul className="history-list">
        {items.map((item) => (
          <li key={item.id}>
            <button
              type="button"
              className={selected?.id === item.id ? "history-item history-item--active" : "history-item"}
              onClick={() => onSelect(item.id)}
            >
              <strong>{item.name}</strong>
              {item.lifecycle_state && (
                <span className="lifecycle-badge lifecycle-badge--inline">
                  {lifecycleLabel(item.lifecycle_state)}
                </span>
              )}
              <span className="muted mono">
                {item.goal_id} · {item.strategy} · runs {item.run_count}
                {item.profile ? ` · ${item.profile}` : ""}
              </span>
            </button>
          </li>
        ))}
        {items.length === 0 && <li className="muted">Study はまだありません。</li>}
      </ul>
    </section>
  );
}
