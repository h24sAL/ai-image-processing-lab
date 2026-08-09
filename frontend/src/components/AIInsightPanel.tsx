import type {
  AIAnalysis,
  AIExplanation,
  AIOptimizationSuggestion,
  AIRecommendation,
  ParsedGoal,
} from "../types";

interface Props {
  analysis?: AIAnalysis | null;
  recommendation?: AIRecommendation | null;
  explanation?: AIExplanation | null;
  suggestion?: AIOptimizationSuggestion | null;
  parsedGoal?: ParsedGoal | null;
  aiMode?: string | null;
}

export function AIInsightPanel({
  analysis,
  recommendation,
  explanation,
  suggestion,
  parsedGoal,
  aiMode,
}: Props) {
  if (!analysis && !recommendation && !explanation && !parsedGoal) {
    return null;
  }

  return (
    <section className="panel panel--wide ai-panel">
      <header className="panel__header">
        <h2>AI Interpretation</h2>
        <p>
          定量評価の後段で結果を解釈します（mode: {aiMode ?? "heuristic"}）。最適性そのものはスコアが決定します。
        </p>
      </header>

      <div className="ai-grid">
        {parsedGoal && (
          <article className="ai-card">
            <h3>Parsed Goal</h3>
            <p>
              <strong>{parsedGoal.interpreted_goal}</strong>{" "}
              <span className="muted mono">({parsedGoal.goal_id})</span>
            </p>
            <p className="muted">{parsedGoal.rationale}</p>
            <p className="muted mono">
              confidence {(parsedGoal.confidence * 100).toFixed(0)}% · algorithms:{" "}
              {parsedGoal.suggested_algorithms.join(", ")}
            </p>
          </article>
        )}

        {analysis && (
          <article className="ai-card">
            <h3>Image Analysis</h3>
            <p>{analysis.narrative}</p>
            <ul className="level-list">
              {Object.entries(analysis.levels).map(([key, value]) => (
                <li key={key}>
                  <span>{key}</span>
                  <strong className={`level level--${value.toLowerCase()}`}>{value}</strong>
                </li>
              ))}
            </ul>
          </article>
        )}

        {recommendation && (
          <article className="ai-card ai-card--accent">
            <h3>Recommendation</h3>
            <p className="mono">
              {recommendation.recommended_candidate ?? "-"} · score{" "}
              {recommendation.recommendation_score?.toFixed(1) ?? "-"}
            </p>
            <p className="muted mono">{recommendation.pipeline_summary.join(" → ")}</p>
            <p>{recommendation.reason}</p>
            {recommendation.comparison_notes.length > 0 && (
              <ul className="note-list">
                {recommendation.comparison_notes.map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            )}
            <p className="muted">{recommendation.caution}</p>
          </article>
        )}

        {explanation && (
          <article className="ai-card">
            <h3>Result Explanation</h3>
            <p>{explanation.summary}</p>
          </article>
        )}

        {suggestion && (
          <article className="ai-card">
            <h3>Next Optimization Suggestion</h3>
            <p className="muted mono">
              strategy={suggestion.strategy} · trials={suggestion.max_trials_per_template}
            </p>
            <ul className="note-list">
              {suggestion.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          </article>
        )}
      </div>
    </section>
  );
}
