import { useMemo, useState } from "react";
import type { CompareResponse, OptimizeResponse, PipelineRunResponse } from "../types";
import { toDataUrl } from "../api";
import { formatMetric } from "../utils/pipeline";

interface Props {
  originalBase64: string | null;
  runResult: PipelineRunResponse | null;
  compareResult: CompareResponse | null;
  optimizeResult?: OptimizeResponse | null;
}

export function ComparisonView({
  originalBase64,
  runResult,
  compareResult,
  optimizeResult = null,
}: Props) {
  const [abStep, setAbStep] = useState(0);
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
  } else if (optimizeResult?.candidates?.length) {
    for (const candidate of optimizeResult.candidates) {
      cards.push({
        title: candidate.name,
        image: candidate.output_base64 ?? null,
        scoreLabel: "Score",
        scoreValue: formatMetric(candidate.weighted_score),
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

  const emptyHint = !originalBase64
    ? "画像をアップロードしてください。その後 Manual で Run Pipeline、または Optimize を実行するとここに結果が並びます。"
    : "Manual: Graph FieldでMethodを分岐し、Run Graph Outputsを実行すると各Leaf Outputが並びます。Optimizeの結果も表示されます。";

  return (
    <section className="panel panel--wide">
      <header className="panel__header">
        <h2>Comparison</h2>
        <p>Original と Run / Compare / Optimize の出力を並べて比較</p>
      </header>

      {cards.length === 0 ? (
        <p className="muted">{emptyHint}</p>
      ) : cards.length === 1 && originalBase64 && !runResult && !compareResult && !optimizeResult ? (
        <>
          <div className="compare-grid">
            {cards.map((card, index) => (
              <CompareCard key={`${card.title}-${index}`} card={card} />
            ))}
          </div>
          <p className="muted" style={{ marginTop: "0.75rem" }}>
            まだ出力がありません。Manualで選択中のPipeline、または全Pipelineを実行してください。
          </p>
        </>
      ) : (
        <div className="compare-grid">
          {cards.map((card, index) => (
            <CompareCard key={`${card.title}-${index}`} card={card} />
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

      {compareResult && compareResult.candidates.length >= 2 && (
        <IntermediateAB
          originalBase64={originalBase64}
          compareResult={compareResult}
          step={abStep}
          onStepChange={setAbStep}
        />
      )}
    </section>
  );
}

function CompareCard({
  card,
}: {
  card: {
    title: string;
    image: string | null;
    scoreLabel: string;
    scoreValue: string;
  };
}) {
  return (
    <article className="compare-card">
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
  );
}

function IntermediateAB({
  originalBase64,
  compareResult,
  step,
  onStepChange,
}: {
  originalBase64: string | null;
  compareResult: CompareResponse;
  step: number;
  onStepChange: (n: number) => void;
}) {
  const a = compareResult.candidates[0];
  const b = compareResult.candidates[1];
  const maxSteps = useMemo(
    () => Math.max(a.steps?.length ?? 0, b.steps?.length ?? 0),
    [a, b],
  );
  const aImg =
    step === 0 ? originalBase64 : a.steps?.[step - 1]?.image_base64 ?? a.output_base64;
  const bImg =
    step === 0 ? originalBase64 : b.steps?.[step - 1]?.image_base64 ?? b.output_base64;
  const hasStepImages = (a.steps ?? []).some((s) => s.image_base64);

  if (!hasStepImages) return null;

  return (
    <div className="intermediates">
      <h3>Intermediate A/B</h3>
      <label className="field">
        Step {step}/{maxSteps}
        <input
          type="range"
          min={0}
          max={maxSteps}
          value={Math.min(step, maxSteps)}
          onChange={(e) => onStepChange(Number(e.target.value))}
        />
      </label>
      <div className="ab-grid">
        <article className="compare-card">
          <h3>
            {a.name} · {step === 0 ? "Input" : a.steps?.[step - 1]?.algorithm_id}
          </h3>
          {aImg ? <img src={toDataUrl(aImg)} alt="A" /> : <div className="placeholder">—</div>}
        </article>
        <article className="compare-card">
          <h3>
            {b.name} · {step === 0 ? "Input" : b.steps?.[step - 1]?.algorithm_id}
          </h3>
          {bImg ? <img src={toDataUrl(bImg)} alt="B" /> : <div className="placeholder">—</div>}
        </article>
      </div>
    </div>
  );
}
