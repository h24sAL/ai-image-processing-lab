import type { CompareResponse, PipelineRunResponse } from "../types";
import { toDataUrl } from "../api";
import { formatMetric } from "../utils/pipeline";

interface Props {
  originalBase64: string | null;
  runResult: PipelineRunResponse | null;
  compareResult: CompareResponse | null;
}

export function ComparisonView({ originalBase64, runResult, compareResult }: Props) {
  const cards: {
    title: string;
    image: string | null;
    scoreLabel: string;
    scoreValue: string;
  }[] = [];

  if (originalBase64) {
    cards.push({
      title: "Original",
      image: originalBase64,
      scoreLabel: "Reference",
      scoreValue: "—",
    });
  }

  if (compareResult) {
    for (const candidate of compareResult.candidates) {
      cards.push({
        title: candidate.name,
        image: candidate.output_base64,
        scoreLabel: "SSIM",
        scoreValue: formatMetric(candidate.evaluation.metrics.ssim),
      });
    }
  } else if (runResult) {
    cards.push({
      title: "Pipeline Output",
      image: runResult.output_base64,
      scoreLabel: "SSIM",
      scoreValue: formatMetric(runResult.evaluation?.metrics.ssim),
    });
  }

  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>Comparison</h2>
        <p>Original と Candidate A–C を並べて比較</p>
      </header>

      {cards.length === 0 ? (
        <p className="muted">画像を読み込み、Pipeline を実行してください。</p>
      ) : (
        <div className="compare-grid">
          {cards.map((card) => (
            <article key={card.title} className="compare-card">
              <h3>{card.title}</h3>
              {card.image ? (
                <img src={toDataUrl(card.image)} alt={card.title} />
              ) : (
                <div className="placeholder">No image</div>
              )}
              <p>
                {card.scoreLabel}: <strong>{card.scoreValue}</strong>
              </p>
            </article>
          ))}
        </div>
      )}

      {runResult && runResult.intermediate_base64.length > 1 && (
        <div className="intermediates">
          <h3>Process Trail</h3>
          <div className="compare-grid compare-grid--compact">
            {runResult.intermediate_base64.map((img, index) => (
              <article key={`mid-${index}`} className="compare-card">
                <h3>{index === 0 ? "Input" : `Step ${index}`}</h3>
                <img src={toDataUrl(img)} alt={`Intermediate ${index}`} />
              </article>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
