import { useEffect, useMemo, useState } from "react";
import type { StudyJob } from "../types";
import {
  formatDuration,
  heartbeatAgeSeconds,
  heartbeatHealth,
  progressSnapshot,
  STUDY_PHASES,
  studyPhaseIndex,
} from "../utils/jobProgress";

interface Props {
  job: StudyJob;
  workerRunning: boolean;
}

const HEALTH_LABELS = {
  active: "Computing",
  delayed: "Signal delayed",
  stale: "Heartbeat stale",
  waiting: "Waiting for worker",
  done: "Stopped",
} as const;

function shortValue(value: unknown, fallback = "—"): string {
  if (value == null || value === "") return fallback;
  const text = String(value);
  return text.length > 42 ? `${text.slice(0, 39)}…` : text;
}

export function StudyProgressMonitor({ job, workerRunning }: Props) {
  const [now, setNow] = useState(() => Date.now());
  const active = ["QUEUED", "RUNNING", "PAUSING", "PAUSED"].includes(job.state);

  useEffect(() => {
    if (!active) return undefined;
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [active]);

  const progress = job.progress ?? {};
  const snapshot = useMemo(
    () =>
      progressSnapshot(
        progress.completed,
        progress.total,
        progress.elapsed_ms,
        job.state,
      ),
    [job.state, progress.completed, progress.elapsed_ms, progress.total],
  );
  const health = heartbeatHealth(job.heartbeat_at, job.state, now);
  const heartbeatAge = heartbeatAgeSeconds(job.heartbeat_at, now);
  const phaseIndex = studyPhaseIndex(progress.phase, job.state);
  const circumference = 2 * Math.PI * 46;
  const ringOffset =
    snapshot.percent == null ? circumference * 0.72 : circumference * (1 - snapshot.percent / 100);
  const tentative = (job.tentative_validation_best ?? {}) as Record<string, unknown>;
  const tentativeScore = tentative.validation_score;

  return (
    <section className={`compute-monitor compute-monitor--${health}`} aria-label="Study computation progress">
      <div className="compute-monitor__topline">
        <div className="compute-signal" role="status" aria-live="polite">
          <span className="compute-signal__dot" aria-hidden="true" />
          <span>{HEALTH_LABELS[health]}</span>
          {heartbeatAge != null && active && <small>signal {heartbeatAge}s ago</small>}
        </div>
        <span className="compute-monitor__job mono">
          {job.id.slice(0, 8)} · {job.state}
        </span>
      </div>

      <div className="compute-monitor__core">
        <div
          className={`progress-orbit ${snapshot.percent == null && active ? "progress-orbit--indeterminate" : ""}`}
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={snapshot.percent == null ? undefined : Math.round(snapshot.percent)}
          aria-label="Overall study progress"
        >
          <svg viewBox="0 0 112 112" aria-hidden="true">
            <circle className="progress-orbit__track" cx="56" cy="56" r="46" />
            <circle
              className="progress-orbit__value"
              cx="56"
              cy="56"
              r="46"
              strokeDasharray={circumference}
              strokeDashoffset={ringOffset}
            />
          </svg>
          <div className="progress-orbit__label">
            <strong>{snapshot.percent == null ? "···" : `${Math.round(snapshot.percent)}%`}</strong>
            <span>
              {snapshot.completed}/{snapshot.total ?? "?"}
            </span>
          </div>
        </div>

        <div className="compute-monitor__readout">
          <div className="compute-activity" aria-hidden="true">
            {Array.from({ length: 13 }, (_, index) => (
              <span key={index} style={{ animationDelay: `${index * -0.075}s` }} />
            ))}
          </div>
          <div className="compute-readout-grid">
            <div>
              <span>Elapsed</span>
              <strong>{formatDuration(progress.elapsed_ms)}</strong>
            </div>
            <div>
              <span>ETA</span>
              <strong>{snapshot.remainingMs == null ? "calculating" : `≈ ${formatDuration(snapshot.remainingMs)}`}</strong>
            </div>
            <div>
              <span>Failed</span>
              <strong className={(progress.failed_count ?? 0) > 0 ? "value-danger" : ""}>
                {progress.failed_count ?? 0}
              </strong>
            </div>
          </div>
        </div>
      </div>

      <ol className="phase-rail" aria-label="Study phases">
        {STUDY_PHASES.map((phase, index) => {
          const phaseState = index < phaseIndex ? "done" : index === phaseIndex ? "current" : "pending";
          return (
            <li key={phase.id} className={`phase-rail__item phase-rail__item--${phaseState}`}>
              <span className="phase-rail__node">{phaseState === "done" ? "✓" : index + 1}</span>
              <span>{phase.label}</span>
            </li>
          );
        })}
      </ol>

      <div className="compute-context">
        <div>
          <span>Current phase</span>
          <strong>{shortValue(progress.phase)}</strong>
        </div>
        <div>
          <span>Split / seed</span>
          <strong>{shortValue(progress.current_split)} / {shortValue(progress.current_seed)}</strong>
        </div>
        <div>
          <span>Image</span>
          <strong title={String(progress.current_image ?? "")}>{shortValue(progress.current_image)}</strong>
        </div>
        <div>
          <span>Candidate</span>
          <strong title={String(progress.current_candidate ?? "")}>{shortValue(progress.current_candidate)}</strong>
        </div>
      </div>

      {(tentative.signature != null || tentativeScore != null) && (
        <div className="compute-best">
          <span>Tentative validation best</span>
          <strong>{typeof tentativeScore === "number" ? tentativeScore.toFixed(5) : "score pending"}</strong>
          <code title={String(tentative.signature ?? "")}>{shortValue(tentative.signature, "candidate selected")}</code>
        </div>
      )}

      {(progress.recovery || job.state === "QUEUED") && (
        <p className="compute-monitor__notice">
          {progress.recovery
            ? "Checkpointを検証し、完了済みtrialを飛ばして再開しています。"
            : workerRunning
              ? "Single Study Workerの空きを待っています。"
              : "Workerの起動を待っています。start-worker.ps1を確認してください。"}
        </p>
      )}
      {job.error && <p className="compute-monitor__error">{job.error}</p>}
    </section>
  );
}
