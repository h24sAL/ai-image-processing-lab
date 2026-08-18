import type { RunDetail, RunSummary } from "../types";

interface Props {
  items: RunSummary[];
  selected: RunDetail | null;
  busy: boolean;
  onSelect: (id: string) => void;
}

export function RunHistory({ items, selected, busy, onSelect }: Props) {
  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Run History</h2>
        <p>seed ごとの reproducible run</p>
      </header>
      <ul className="history-list">
        {items.map((item) => (
          <li key={item.id}>
            <button
              type="button"
              disabled={busy}
              className={selected?.id === item.id ? "history-item history-item--active" : "history-item"}
              onClick={() => onSelect(item.id)}
            >
              <strong>seed {item.seed}</strong>
              <span className="muted mono">{item.selected_pipeline_label || "pipeline"}</span>
            </button>
          </li>
        ))}
        {items.length === 0 && <li className="muted">Run はまだありません。</li>}
      </ul>
    </section>
  );
}
