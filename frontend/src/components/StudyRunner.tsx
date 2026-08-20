import { useEffect, useMemo, useState } from "react";
import type { RunDetail, SplitPreview, StudyDetail, StudyJob } from "../types";
import { fetchWorkerStatus, type WorkerStatus } from "../api";
import {
  executionModeForProfile,
  isStudySealed,
  lifecycleLabel,
} from "../utils/studyLifecycle";

interface Props {
  study: StudyDetail | null;
  latestRuns: RunDetail[];
  splitPreview?: SplitPreview | null;
  activeJob?: StudyJob | null;
  busy: boolean;
  /** Shown when job create fails with ResearchDependencyError (install hint). */
  dependencyError?: string | null;
  onStartJob: () => void;
  onPauseJob?: () => void;
  onResumeJob?: () => void;
  onCancelJob?: () => void;
  onCreateStudyVersion?: () => void;
  onVerifyManifest?: (manifestRunId: string) => void;
}

function formatElapsed(ms?: number): string {
  if (ms == null || Number.isNaN(ms)) return "—";
  const sec = Math.round(ms / 1000);
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}m ${s}s`;
}

function runKindLabel(kind?: string): string {
  if (!kind) return "run";
  if (kind === "primary_test" || kind === "primary") return "primary";
  if (kind === "reproducibility_verification" || kind === "verification") return "verification";
  return kind;
}

export function StudyRunner({
  study,
  latestRuns,
  splitPreview = null,
  activeJob = null,
  busy,
  dependencyError = null,
  onStartJob,
  onPauseJob,
  onResumeJob,
  onCancelJob,
  onCreateStudyVersion,
  onVerifyManifest,
}: Props) {
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [manifestRunId, setManifestRunId] = useState("");
  const [workerStatus, setWorkerStatus] = useState<WorkerStatus | null>(null);

  const sealed = isStudySealed(study);
  const lifecycle = study?.lifecycle_state ?? study?.status;
  const profile = study?.profile ?? "research_exact";
  const execMode = study?.execution_mode ?? executionModeForProfile(profile);
  const fullRes =
    profile === "research_exact" ||
    study?.preview_max_side == null ||
    study?.full_resolution === true;

  const jobActive = Boolean(
    activeJob && ["QUEUED", "RUNNING", "PAUSING", "PAUSED"].includes(activeJob.state),
  );
  const progress = activeJob?.progress ?? {};

  useEffect(() => {
    let cancelled = false;
    async function refresh() {
      try {
        const status = await fetchWorkerStatus();
        if (!cancelled) setWorkerStatus(status);
      } catch {
        if (!cancelled) setWorkerStatus(null);
      }
    }
    void refresh();
    const intervalMs = jobActive ? 2000 : 8000;
    const id = setInterval(() => {
      void refresh();
    }, intervalMs);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [jobActive, activeJob?.id, activeJob?.heartbeat_at]);

  const primaryRunId = useMemo(() => {
    const primary = latestRuns.find(
      (r) => !r.run_kind || r.run_kind === "primary_test" || r.run_kind === "primary",
    );
    return primary?.id ?? latestRuns[0]?.id ?? "";
  }, [latestRuns]);

  const selectedPipeline = latestRuns[0]?.selected_pipeline_label || "—";

  const validationScore = (() => {
    const basis = latestRuns[0]?.selection_basis;
    if (!basis || typeof basis !== "object") return null;
    const score = (basis as Record<string, unknown>).validation_score;
    return typeof score === "number" ? score : null;
  })();

  const evalCfg = study?.evaluation_config ?? {};
  const fovNote =
    evalCfg.has_roi_mask != null
      ? `has_roi_mask=${String(evalCfg.has_roi_mask)}`
      : evalCfg.roi_fov_hash
        ? `roi_fov_hash=${String(evalCfg.roi_fov_hash)}`
        : "FOV: default (no ROI)";
  const gtPolicy = String(evalCfg.empty_ground_truth_policy ?? "exclude");

  function handleRequestRun() {
    if (!study || sealed || jobActive) return;
    setConfirmOpen(true);
  }

  function handleConfirmRun() {
    setConfirmOpen(false);
    onStartJob();
  }

  function handleVerify() {
    const id = manifestRunId.trim() || primaryRunId;
    if (!id || !onVerifyManifest) return;
    onVerifyManifest(id);
  }

  const workerLabel = workerStatus?.running
    ? `running pid=${workerStatus.pid ?? "?"}`
    : workerStatus?.process_alive && !workerStatus.command_matches
      ? "pid alive but command mismatch"
      : "not running";

  return (
    <section className="panel">
      <header className="panel__header">
        <h2>Study Runner</h2>
        <p>search で候補生成 → validation で選択 → test は最終評価のみ</p>
      </header>
      {!study ? (
        <p className="muted">先に Study を作成してください。</p>
      ) : (
        <>
          <p className="lifecycle-badge" title={lifecycle ?? undefined}>
            {lifecycleLabel(lifecycle)}
          </p>
          <p className="muted mono">
            study={study.name} · v{study.version ?? 1} · profile={profile} · domain=
            {study.evaluation_domain ?? "—"} · execution_mode={execMode}
          </p>
          <p className="muted mono">
            {fullRes ? "full-resolution: yes" : `preview_max_side=${study.preview_max_side}`}
            {" · "}
            seeds={study.seeds.join(", ")}
          </p>
          <p className="muted mono" title={workerStatus?.command_line ?? undefined}>
            worker: {workerLabel}
            {workerStatus?.heartbeat_hint?.heartbeat_at
              ? ` · job heartbeat=${workerStatus.heartbeat_hint.heartbeat_at}`
              : ""}
          </p>
          {profile === "research_exact" && (
            <p className="muted">
              Under research_exact, processing_speed is excluded from Score (recorded separately).
              Sync POST /run is disabled — use Study Jobs + worker. Detection COCOeval needs
              pycocotools.
            </p>
          )}
          {dependencyError && (
            <div className="banner banner--error" role="alert" style={{ whiteSpace: "pre-wrap" }}>
              {dependencyError}
            </div>
          )}

          {sealed ? (
            <>
              <p className="muted">
                Study is sealed / test-evaluated. Config edits are locked. Create a new Study
                version to retest, or run Manifest Verification only.
              </p>
              <div className="button-row">
                <button type="button" disabled={busy} onClick={onCreateStudyVersion}>
                  New Study Version
                </button>
              </div>
              <label className="field" style={{ marginTop: "0.75rem" }}>
                Manifest run id (verification)
                <input
                  type="text"
                  value={manifestRunId}
                  placeholder={primaryRunId || "run id"}
                  onChange={(e) => setManifestRunId(e.target.value)}
                />
              </label>
              <button type="button" disabled={busy || !(manifestRunId.trim() || primaryRunId)} onClick={handleVerify}>
                Manifest Verification Rerun
              </button>
            </>
          ) : (
            <>
              {!confirmOpen && (
                <button
                  type="button"
                  className="primary"
                  disabled={busy || jobActive}
                  onClick={handleRequestRun}
                >
                  {jobActive ? "Job running…" : busy ? "Starting…" : "Run Study (Job)"}
                </button>
              )}
              {confirmOpen && (
                <div className="confirm-panel">
                  <p>
                    <strong>Confirm test / job start</strong>
                  </p>
                  <ul className="dash-list dash-list--wide">
                    <li>
                      <span>dataset</span>
                      <strong className="mono">{study.dataset_id}</strong>
                    </li>
                    <li>
                      <span>split counts</span>
                      <strong className="mono">
                        {splitPreview?.counts
                          ? Object.entries(splitPreview.counts)
                              .map(([k, v]) => `${k}=${v}`)
                              .join(" · ")
                          : "n/a (preview split first)"}
                      </strong>
                    </li>
                    <li>
                      <span>group leakage</span>
                      <strong>
                        {splitPreview ? (splitPreview.group_leakage ? "yes" : "no") : "n/a"}
                      </strong>
                    </li>
                    <li>
                      <span>selected pipeline</span>
                      <strong className="mono">{selectedPipeline}</strong>
                    </li>
                    <li>
                      <span>validation score</span>
                      <strong className="mono">
                        {validationScore != null ? validationScore.toFixed(4) : "n/a (after search)"}
                      </strong>
                    </li>
                    <li>
                      <span>metrics / weights</span>
                      <strong className="mono">
                        {(study.metrics.length ? study.metrics : Object.keys(study.weights)).join(", ") ||
                          "—"}
                      </strong>
                    </li>
                    <li>
                      <span>active weights</span>
                      <strong className="mono">{JSON.stringify(study.weights)}</strong>
                    </li>
                    <li>
                      <span>FOV / GT</span>
                      <strong className="mono">
                        {fovNote} · empty_gt={gtPolicy}
                      </strong>
                    </li>
                    <li>
                      <span>seeds</span>
                      <strong className="mono">{study.seeds.join(", ")}</strong>
                    </li>
                  </ul>
                  <p className="muted">
                    Warning: running test evaluation seals the study (TEST_EVALUATED → SEALED).
                    Config becomes immutable afterward.
                  </p>
                  <div className="button-row">
                    <button type="button" className="primary" disabled={busy} onClick={handleConfirmRun}>
                      Confirm &amp; Start Job
                    </button>
                    <button type="button" disabled={busy} onClick={() => setConfirmOpen(false)}>
                      Cancel
                    </button>
                  </div>
                </div>
              )}
            </>
          )}

          {activeJob && (
            <div className="job-progress" style={{ marginTop: "0.75rem" }}>
              <p className="muted mono">
                job={activeJob.id.slice(0, 8)}… · state={activeJob.state} · concurrency=1
                (fixed)
              </p>
              <p className="muted mono">
                heartbeat={activeJob.heartbeat_at ?? "—"} · updated=
                {activeJob.updated_at ?? "—"} · lease=
                {activeJob.lease_owner
                  ? `${activeJob.lease_owner} until ${activeJob.lease_expires_at ?? "?"}`
                  : "unclaimed / waiting for worker"}
              </p>
              {(progress.recovery || activeJob.state === "QUEUED") && (
                <p className="muted">
                  {progress.recovery
                    ? "Recovery: resuming from checkpoints / reclaiming stale lease…"
                    : workerStatus?.running
                      ? "Queued — waiting for single Study worker to claim…"
                      : "Waiting for Study worker (python -m app.workers.study_worker)…"}
                </p>
              )}
              <p className="muted mono">
                progress {progress.completed ?? 0}/{progress.total ?? "?"} · failed=
                {progress.failed_count ?? 0} · elapsed={formatElapsed(progress.elapsed_ms)}
              </p>
              <p className="muted mono">
                phase={progress.phase ?? "—"} · split={progress.current_split ?? "—"} · seed=
                {progress.current_seed ?? "—"} · image={progress.current_image ?? "—"} · cand=
                {progress.current_candidate ?? "—"}
              </p>
              {activeJob.tentative_validation_best != null && (
                <p className="muted mono">
                  tentative validation best:{" "}
                  {JSON.stringify(activeJob.tentative_validation_best)}
                </p>
              )}
              {activeJob.error && <p className="muted">error: {activeJob.error}</p>}
              {jobActive && (
                <div className="button-row">
                  {activeJob.state === "RUNNING" && (
                    <button type="button" disabled={busy} onClick={onPauseJob}>
                      Pause
                    </button>
                  )}
                  {(activeJob.state === "PAUSED" || activeJob.state === "PAUSING") && (
                    <button type="button" disabled={busy} onClick={onResumeJob}>
                      Resume
                    </button>
                  )}
                  <button type="button" disabled={busy} onClick={onCancelJob}>
                    Cancel
                  </button>
                </div>
              )}
            </div>
          )}

          {latestRuns.length > 0 && (
            <ul className="dash-list" style={{ marginTop: "0.75rem" }}>
              {latestRuns.map((run) => (
                <li key={run.id}>
                  <span>
                    seed {run.seed} · {runKindLabel(run.run_kind)}
                  </span>
                  <strong>{run.selected_pipeline_label || "pipeline selected"}</strong>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </section>
  );
}
