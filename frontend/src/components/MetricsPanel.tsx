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
  sharpness: "Sharpness",
  contrast: "Contrast",
  edge_continuity: "Edge Continuity",
  edge_preservation: "Edge Preservation",
  noise_estimate: "Noise Estimate",
  region_count: "Region Count",
  detection_density: "Detection Density",
  text_region_density: "Text Region Density",
  precision: "Precision",
  recall: "Recall",
  f1: "F1",
  iou: "IoU",
  dice: "Dice",
  map: "mAP",
  mean_iou: "Mean IoU",
  gt_precision: "GT Precision",
  gt_recall: "GT Recall",
  gt_f1: "GT F1",
  gt_iou: "GT IoU",
  gt_dice: "GT Dice",
  gt_map: "GT mAP",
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
            key === "ssim" ||
            key === "edge_density" ||
            key === "edge_preservation" ||
            key === "precision" ||
            key === "recall" ||
            key === "f1" ||
            key === "iou" ||
            key === "dice" ||
            key === "map" ||
            key === "mean_iou" ||
            key.startsWith("gt_")
              ? Math.max(0, Math.min(1, value))
              : key === "psnr"
                ? Math.max(0, Math.min(1, value / 50))
                : key === "mse" || key === "noise_estimate"
                  ? Math.max(0, 1 - Math.min(1, value / 5000))
                  : key === "sharpness"
                    ? Math.max(0, Math.min(1, value / 800))
                    : key === "contrast"
                      ? Math.max(0, Math.min(1, value / 90))
                      : key === "edge_continuity"
                        ? Math.max(0, Math.min(1, value / 0.5))
                        : key === "detection_density" || key === "text_region_density"
                          ? Math.max(0, Math.min(1, value))
                          : key === "region_count"
                            ? Math.max(0, Math.min(1, value / 10))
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
