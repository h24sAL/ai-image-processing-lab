import type { EvaluationResult } from "../types";
import { formatMetric } from "../utils/pipeline";

interface Props {
  evaluation: EvaluationResult | null;
  elapsedMs?: number;
  title?: string;
}

const LABELS: Record<string, string> = {
  mse: "MSE",
  psnr: "PSNR",
  ssim: "SSIM",
  edge_density: "Edge Density",
  processing_time_ms: "Processing Time (ms)",
};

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

  const metrics = { ...evaluation.metrics };
  if (elapsedMs !== undefined) {
    metrics.processing_time_ms = elapsedMs;
  }

  return (
    <section className="panel">
      <header className="panel__header">
        <h2>{title}</h2>
        <p>定量指標（AI推薦ではなく実測値）</p>
      </header>
      <ul className="metrics">
        {Object.entries(metrics).map(([key, value]) => {
          const ratio =
            key === "ssim" || key === "edge_density"
              ? Math.max(0, Math.min(1, value))
              : key === "psnr"
                ? Math.max(0, Math.min(1, value / 50))
                : key === "mse"
                  ? Math.max(0, 1 - Math.min(1, value / 5000))
                  : 0.5;
          return (
            <li key={key}>
              <div className="metrics__row">
                <span>{LABELS[key] ?? key}</span>
                <strong>{formatMetric(value)}</strong>
              </div>
              <div className="bar">
                <span style={{ width: `${ratio * 100}%` }} />
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
