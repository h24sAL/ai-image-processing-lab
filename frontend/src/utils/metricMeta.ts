import type { EvaluationResult, MetricDetail } from "../types";

const FALLBACK_LABELS: Record<string, string> = {
  mse: "MSE",
  psnr: "PSNR",
  ssim: "SSIM",
  edge_density: "Edge Density",
  proxy_edge_density: "Edge Density",
  sharpness: "Sharpness",
  contrast: "Contrast",
  edge_continuity: "Edge Continuity",
  edge_preservation: "Edge Preservation",
  noise_estimate: "Noise Estimate",
  region_count: "Region Count",
  proxy_region_count: "Region Count",
  diagnostic_detection_coverage: "Diagnostic Detection Coverage",
  proxy_diagnostic_detection_coverage: "Diagnostic Detection Coverage",
  detection_density: "Diagnostic Detection Coverage",
  text_region_density: "Text Region Coverage",
  proxy_text_region_density: "Text Region Coverage",
  precision: "Precision",
  recall: "Recall",
  f1: "F1",
  iou: "IoU",
  dice: "Dice",
  ap50: "AP@0.5",
  ap75: "AP@0.75",
  coco_map: "COCO AP@[.50:.95]",
  map: "AP@0.5",
  mean_iou: "Mean IoU",
  gt_precision: "GT Precision",
  gt_recall: "GT Recall",
  gt_f1: "GT F1",
  gt_iou: "GT IoU",
  gt_dice: "GT Dice",
  gt_ap50: "GT AP@0.5",
  gt_map: "GT AP@0.5",
  processing_time_ms: "Processing Time (ms)",
};

export function metricLabel(metricId: string, detail?: MetricDetail): string {
  return detail?.label ?? FALLBACK_LABELS[metricId] ?? metricId;
}

export function metricBadge(detail?: MetricDetail): string | null {
  if (!detail) return null;
  if (detail.kind === "diagnostic") return "Diagnostic";
  if (detail.kind === "supervised") return "Supervised";
  if (detail.kind === "full_reference") return "Clean Ref";
  return null;
}

export function metricRatio(metricId: string, value: number): number {
  if (
    [
      "ssim",
      "edge_density",
      "edge_preservation",
      "precision",
      "recall",
      "f1",
      "iou",
      "dice",
      "ap50",
      "map",
      "mean_iou",
      "diagnostic_detection_coverage",
      "detection_density",
      "text_region_density",
    ].includes(metricId) ||
    metricId.startsWith("gt_")
  ) {
    return Math.max(0, Math.min(1, value));
  }
  if (metricId === "psnr") return Math.max(0, Math.min(1, value / 50));
  if (metricId === "mse" || metricId === "noise_estimate") {
    return Math.max(0, 1 - Math.min(1, value / 5000));
  }
  if (metricId === "sharpness") return Math.max(0, Math.min(1, value / 800));
  if (metricId === "contrast") return Math.max(0, Math.min(1, value / 90));
  if (metricId === "edge_continuity") return Math.max(0, Math.min(1, value / 0.5));
  if (metricId === "region_count") return Math.max(0, Math.min(1, value / 10));
  return 0.5;
}

export function metricEntries(evaluation: EvaluationResult): {
  id: string;
  value: number | null;
  detail?: MetricDetail;
}[] {
  const details = evaluation.metric_details ?? {};
  const detailEntries = Object.entries(details).map(([id, detail]) => ({
    id,
    value: detail.value,
    detail,
  }));
  const seen = new Set(detailEntries.map((entry) => entry.id));
  const legacyEntries = Object.entries(evaluation.metrics)
    .filter(([id]) => !seen.has(id))
    .map(([id, value]) => ({ id, value }));
  return [...detailEntries, ...legacyEntries];
}
