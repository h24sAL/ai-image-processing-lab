"""Durable long-running Study execution with checkpoint / pause / resume."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from app.core.evaluation import EvaluationConfig, EvaluationContext, EvaluationEngine
from app.core.evaluation.domains import (
    ensure_pycocotools_for_research,
    is_detection_domain,
    resolve_evaluation_domain,
)
from app.core.image_io import base64_to_image
from app.core.optimization.engine import OptimizationEngine
from app.core.optimization.goals import get_goal
from app.core.optimization.scoring import build_score_bundle, normalize_weights
from app.core.pipeline import PipelineEngine, PipelineStep
from app.core.pipeline_mode import ExecutionMode
from app.core.study_lifecycle import is_sealed
from app.core.study_profiles import apply_profile_to_weights, resolve_study_profile
from app.services.asset_store import AssetStore
from app.services.dataset_detection_study import (
    annotate_per_image_detection_diagnostic,
    build_detection_eval_payload,
    finalize_run_detection_metrics,
    score_candidate_dataset_ap,
    uses_dataset_detection_metrics,
)
from app.services.dataset_store import DatasetStore
from app.services.failpoints import FailpointAbort, check_failpoint
from app.services.lease_errors import LeaseLostError
from app.services.manifest_service import ManifestService
from app.services.result_publication import ResultPublicationService
from app.services.run_identity import deterministic_run_id, make_run_key
from app.services.run_store import RunStore
from app.services.split_service import SplitService
from app.services.stats_service import StatsService
from app.services.study_job_store import StudyJobStore, sha256_json
from app.services.study_store import StudyStore

logger = logging.getLogger(__name__)


class StudyJobService:
    def __init__(
        self,
        *,
        jobs: StudyJobStore | None = None,
        datasets: DatasetStore | None = None,
        studies: StudyStore | None = None,
        runs: RunStore | None = None,
        assets: AssetStore | None = None,
    ) -> None:
        self.jobs = jobs or StudyJobStore()
        self.datasets = datasets or DatasetStore()
        self.studies = studies or StudyStore()
        self.runs = runs or RunStore()
        self.assets = assets or AssetStore()
        self.publication = ResultPublicationService(
            self.jobs, self.runs, self.studies
        )
        self.split_service = SplitService()
        self.manifest_service = ManifestService()
        self.stats_service = StatsService()
        self.evaluation_engine = EvaluationEngine()

    def _find_job_publication(
        self,
        job_id: str,
        *,
        seed: int,
        run_kind: str,
    ) -> dict[str, Any] | None:
        for pub in self.jobs.list_publications_for_job(job_id):
            if int(pub.get("seed", -1)) == int(seed) and str(pub.get("run_kind")) == str(
                run_kind
            ):
                return pub
        return None

    def create_and_start(
        self,
        study_id: str,
        *,
        worker_count: int = 1,
        rerun_from_manifest: str | None = None,
    ) -> dict[str, Any]:
        study = self.studies.get(study_id)
        is_verification = bool(rerun_from_manifest)
        if is_sealed(study) and study.get("test_evaluated") and not is_verification:
            raise ValueError(
                "Study already TEST_EVALUATED/SEALED. "
                "Create a new Study version or enqueue verification with rerun_from_manifest."
            )
        if int(worker_count) != 1:
            raise ValueError("Only worker_count=1 is supported.")
        active = [j for j in self.jobs.list_active() if j.get("state") in {"QUEUED", "RUNNING", "PAUSING"}]
        if active:
            raise ValueError(
                f"Another study job is active ({active[0]['id']}). "
                "Concurrency is fixed at 1 for reproducibility."
            )

        profile = resolve_study_profile(study)
        evaluation_domain = resolve_evaluation_domain(study, study.get("goal_id"))
        study["evaluation_domain"] = evaluation_domain
        goal = get_goal(study["goal_id"])
        metrics = list(study.get("metrics") or goal.metrics)
        if is_verification:
            source = self.runs.get(str(rerun_from_manifest))
            manifest = source.get("manifest") or {}
            metrics = list(manifest.get("metrics") or metrics)
            if source.get("study_id") and source.get("study_id") != study_id:
                raise ValueError("Manifest run does not belong to this study.")
        ensure_pycocotools_for_research(
            domain=evaluation_domain,
            profile=str(profile.get("id") or study.get("profile") or ""),
            metrics=metrics,
        )
        config = {
            "study_id": study_id,
            "study_version": int(study.get("version", 1)),
            "dataset_id": study["dataset_id"],
            "goal_id": study["goal_id"],
            "metrics": metrics,
            "weights": dict(study.get("weights") or {}),
            "seeds": list(study.get("optimizer_seeds") or study.get("seeds") or [42]),
            "split_policy": dict(study.get("split_policy") or {}),
            "split_seed": study.get("split_seed"),
            "profile": profile,
            "evaluation_config": study.get("evaluation_config") or {},
            "evaluation_domain": evaluation_domain,
            "max_candidates": study.get("max_candidates", 6),
            "max_trials_per_template": study.get("max_trials_per_template", 3),
            "preview_max_side": profile.get("preview_max_side", study.get("preview_max_side")),
            "full_res_refine": profile.get("full_res_refine", study.get("full_res_refine", True)),
            "strategy": study.get("strategy", "random"),
            "job_kind": "verification" if is_verification else "primary",
            "rerun_from_manifest": str(rerun_from_manifest) if is_verification else None,
        }
        eval_cfg = dict(config["evaluation_config"])
        eval_cfg.setdefault("empty_ground_truth_policy", "exclude")
        eval_cfg.setdefault("detection_out_of_bounds_policy", "error")
        config["evaluation_config"] = eval_cfg

        config_sha = sha256_json(config)
        job = self.jobs.create(
            {
                "study_id": study_id,
                "state": "QUEUED",
                "config": config,
                "config_sha256": config_sha,
                "manifest_sha256": None,
                "worker_count": 1,
                "progress": {
                    "completed": 0,
                    "total": 0,
                    "failed_count": 0,
                    "elapsed_ms": 0.0,
                    "phase": "queued",
                    "current_split": None,
                    "current_candidate": None,
                    "current_image": None,
                    "current_seed": None,
                },
                "tentative_validation_best": None,
                "run_ids": [],
                "pause_requested": False,
                "cancel_requested": False,
            }
        )
        return self.jobs.get(job["id"])

    def resume(self, job_id: str, *, expected_config_sha256: str | None = None) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if expected_config_sha256 and expected_config_sha256 != job.get("config_sha256"):
            raise ValueError("config_sha256 mismatch; refusing resume (Job config is sealed by hash).")
        if job.get("config_sha256") != sha256_json(job.get("config") or {}):
            raise ValueError("Stored config does not match config_sha256; refusing resume.")
        if job.get("state") not in {"PAUSED", "FAILED", "QUEUED"}:
            raise ValueError(f"Cannot resume job in state {job.get('state')}")
        return self.jobs.update(
            job_id,
            {
                "state": "QUEUED",
                "pause_requested": False,
                "cancel_requested": False,
                "cancel_confirmed": False,
                "lease_owner": None,
                "lease_token": None,
                "lease_expires_at": None,
                "heartbeat_at": None,
                "error": None,
            },
        )

    def pause(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if job.get("state") not in {"RUNNING", "PAUSING"}:
            raise ValueError("Only RUNNING jobs can be paused")
        return self.jobs.update(job_id, {"state": "PAUSING", "pause_requested": True})

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Request cancel; worker confirms CANCELLED at trial boundary."""
        return self.jobs.update(job_id, {"cancel_requested": True, "state": "PAUSING"})

    def retry_failed(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        failed = list(job.get("failed_trials") or [])
        for trial_key in failed:
            path = self.jobs.checkpoint_path(job_id, trial_key)
            if path.exists():
                path.unlink()
        return self.jobs.update(
            job_id,
            {
                "failed_trials": [],
                "state": "QUEUED",
                "cancel_requested": False,
                "cancel_confirmed": False,
                "lease_owner": None,
                "lease_token": None,
                "lease_expires_at": None,
                "heartbeat_at": None,
            },
        )

    @staticmethod
    def _raise_if_lease_lost(lease_lost: threading.Event, reason_box: list[str]) -> None:
        if lease_lost.is_set():
            reason = reason_box[0] if reason_box else "Lease lost"
            raise LeaseLostError(reason)

    def _check_control(
        self,
        job_id: str,
        worker_id: str,
        lease_token: str,
        *,
        lease_lost: threading.Event,
        lease_lost_reason: list[str],
    ) -> str | None:
        self._raise_if_lease_lost(lease_lost, lease_lost_reason)
        job = self.jobs.get(job_id)
        if job.get("cancel_requested"):
            self.jobs.confirm_cancel(job_id, worker_id, lease_token)
            return "CANCELLED"
        if job.get("pause_requested") or job.get("state") == "PAUSING":
            self.jobs.update_fenced(
                job_id,
                worker_id,
                lease_token,
                {"state": "PAUSED", "pause_requested": False},
            )
            return "PAUSED"
        return None

    def run_claimed_job(
        self,
        job_id: str,
        worker_id: str,
        *,
        lease_token: str | None = None,
        lease_seconds: int = 60,
    ) -> None:
        """Execute a job already claimed by worker_id. Used by study_worker."""
        token = lease_token
        if not token:
            job = self.jobs.get(job_id)
            token = job.get("lease_token")
        if not token:
            raise LeaseLostError(f"No lease_token for claimed job {job_id}")
        try:
            self._execute(
                job_id,
                worker_id=worker_id,
                lease_token=str(token),
                lease_seconds=int(lease_seconds),
            )
        except FailpointAbort:
            # Simulated crash: leave job RUNNING (lease still held) for reclaim tests.
            raise
        except RuntimeError as exc:
            msg = str(exc)
            if msg in {"PAUSED", "CANCELLED"}:
                return
            self._fail_claimed_job(job_id, worker_id, str(token), msg)
        except LeaseLostError as exc:
            self._fail_claimed_job(
                job_id,
                worker_id,
                str(token),
                f"Lease lost: {exc}",
                lease_already_lost=True,
            )
        except Exception as exc:  # noqa: BLE001
            self._fail_claimed_job(job_id, worker_id, str(token), str(exc))

    def _fail_claimed_job(
        self,
        job_id: str,
        worker_id: str,
        lease_token: str,
        error: str,
        *,
        lease_already_lost: bool = False,
    ) -> None:
        prog = {}
        try:
            prog = dict(self.jobs.get(job_id).get("progress") or {})
        except Exception:  # noqa: BLE001
            prog = {}
        prog["phase"] = "failed"
        prog["lease_lost"] = True
        prog["lease_lost_reason"] = error
        patch = {
            "state": "FAILED",
            "error": error,
            "progress": prog,
        }
        try:
            self.jobs.update_fenced(job_id, worker_id, lease_token, patch)
        except LeaseLostError:
            logger.warning(
                "Job %s lease lost; not overwriting state owned by another worker (%s)",
                job_id,
                error,
            )
        except Exception:  # noqa: BLE001
            if lease_already_lost:
                logger.warning(
                    "Job %s could not record lease-loss failure: %s",
                    job_id,
                    error,
                )
            else:
                raise

    def _start_heartbeat(
        self,
        job_id: str,
        worker_id: str,
        lease_token: str,
        lease_seconds: int,
        *,
        lease_lost: threading.Event,
        lease_lost_reason: list[str],
        stop_heartbeat: threading.Event,
    ) -> threading.Thread:
        interval = max(0.05, float(lease_seconds) / 3.0)

        def _loop() -> None:
            # Immediate heartbeat so short leases stay alive before first interval.
            while True:
                try:
                    self.jobs.heartbeat(job_id, worker_id, lease_token, lease_seconds)
                except Exception as exc:  # noqa: BLE001
                    lease_lost_reason.clear()
                    lease_lost_reason.append(str(exc))
                    lease_lost.set()
                    return
                if stop_heartbeat.wait(interval):
                    return

        thread = threading.Thread(
            target=_loop,
            name=f"study-job-heartbeat-{job_id[:8]}",
            daemon=True,
        )
        thread.start()
        return thread

    @staticmethod
    def _stop_heartbeat(stop_heartbeat: threading.Event, thread: threading.Thread | None) -> None:
        stop_heartbeat.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    def _execute_verification(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        config: dict[str, Any],
    ) -> None:
        """Manifest verification as a durable job (research_exact must not sync-block)."""
        from app.services.study_execution_service import StudyExecutionService

        manifest_run_id = str(config.get("rerun_from_manifest") or "")
        if not manifest_run_id:
            raise ValueError("verification job requires rerun_from_manifest")

        self.jobs.update_fenced(
            job_id,
            worker_id,
            lease_token,
            {
                "state": "RUNNING",
                "progress": {
                    "completed": 0,
                    "total": 1,
                    "failed_count": 0,
                    "elapsed_ms": 0.0,
                    "phase": "verification",
                    "current_split": None,
                    "current_candidate": None,
                    "current_image": None,
                    "current_seed": None,
                },
            },
        )

        # Crash recovery: finish PREPARED verification publications before recompute.
        resumed = self.publication.resume_pending_publications(
            job_id,
            worker_id,
            lease_token,
            seal_study_for_primary=False,
        )
        if resumed:
            run_ids = [r["id"] for r in resumed]
            check_failpoint("before_completed")
            self.jobs.update_fenced(
                job_id,
                worker_id,
                lease_token,
                {
                    "state": "COMPLETED",
                    "run_ids": run_ids,
                    "progress": {
                        "completed": 1,
                        "total": 1,
                        "failed_count": 0,
                        "elapsed_ms": 0.0,
                        "phase": "completed",
                        "current_split": None,
                        "current_candidate": None,
                        "current_image": None,
                        "current_seed": None,
                    },
                },
            )
            return

        exec_service = StudyExecutionService(
            datasets=self.datasets,
            studies=self.studies,
            runs=self.runs,
            assets=self.assets,
        )
        payloads = exec_service.execute_study(
            str(config["study_id"]),
            rerun_from_manifest=manifest_run_id,
            persist=False,
        )
        if not payloads:
            raise ValueError("verification produced no run payload")
        payload = dict(payloads[0])
        study = self.studies.get(str(config["study_id"]))
        study_version = int(study.get("version", 1))
        manifest = payload.get("manifest") if isinstance(payload.get("manifest"), dict) else {}
        manifest_sha = sha256_json(manifest) if manifest else None
        seed = int(payload.get("seed", 42))
        run = self.publication.publish_primary_run(
            job_id=job_id,
            worker_id=worker_id,
            lease_token=lease_token,
            study_id=str(config["study_id"]),
            study_version=study_version,
            seed=seed,
            run_kind="reproducibility_verification",
            manifest=manifest if manifest else None,
            manifest_sha256=manifest_sha,
            run_payload=payload,
            seal_study=False,
        )
        run_ids = [run["id"]]
        check_failpoint("before_completed")
        self.jobs.update_fenced(
            job_id,
            worker_id,
            lease_token,
            {
                "state": "COMPLETED",
                "run_ids": run_ids,
                "manifest_sha256": manifest_sha,
                "progress": {
                    "completed": 1,
                    "total": 1,
                    "failed_count": 0,
                    "elapsed_ms": 0.0,
                    "phase": "completed",
                    "current_split": None,
                    "current_candidate": None,
                    "current_image": None,
                    "current_seed": None,
                },
            },
        )

    def _execute(
        self,
        job_id: str,
        worker_id: str,
        lease_token: str,
        lease_seconds: int = 60,
    ) -> None:
        job = self.jobs.get(job_id)
        token = lease_token or job.get("lease_token")
        if not token:
            raise LeaseLostError(f"Missing lease_token at start of job {job_id}")
        lease_token = str(token)

        lease_lost = threading.Event()
        lease_lost_reason: list[str] = []
        stop_heartbeat = threading.Event()
        hb_thread = self._start_heartbeat(
            job_id,
            worker_id,
            lease_token,
            lease_seconds,
            lease_lost=lease_lost,
            lease_lost_reason=lease_lost_reason,
            stop_heartbeat=stop_heartbeat,
        )
        # Exposed for tests (heartbeat stop on completion).
        self._active_heartbeat_thread = hb_thread
        self._active_heartbeat_stop = stop_heartbeat

        try:
            config_early = dict(job.get("config") or {})
            if config_early.get("job_kind") == "verification" or config_early.get(
                "rerun_from_manifest"
            ):
                self._raise_if_lease_lost(lease_lost, lease_lost_reason)
                self._execute_verification(
                    job_id,
                    worker_id=worker_id,
                    lease_token=lease_token,
                    config=config_early,
                )
            else:
                self._execute_body(
                    job_id,
                    worker_id=worker_id,
                    lease_token=lease_token,
                    lease_lost=lease_lost,
                    lease_lost_reason=lease_lost_reason,
                )
        finally:
            self._stop_heartbeat(stop_heartbeat, hb_thread)
            self._active_heartbeat_thread = None

    def _execute_body(
        self,
        job_id: str,
        *,
        worker_id: str,
        lease_token: str,
        lease_lost: threading.Event,
        lease_lost_reason: list[str],
    ) -> None:
        job = self.jobs.get(job_id)
        config = dict(job["config"])
        if sha256_json(config) != job.get("config_sha256"):
            raise ValueError("config hash mismatch at start")

        study_id = config["study_id"]
        study = self.studies.get(study_id)
        dataset = self.datasets.get(config["dataset_id"])
        profile = config.get("profile") or resolve_study_profile(study)
        goal = get_goal(config["goal_id"])
        metrics = list(config.get("metrics") or goal.metrics)
        weights = normalize_weights(config.get("weights") or goal.default_weights, goal)
        weights = apply_profile_to_weights(weights, profile)
        eval_config = EvaluationConfig.from_dict(config.get("evaluation_config"))
        evaluation_domain = resolve_evaluation_domain(
            {**study, **config},
            config.get("goal_id") or study.get("goal_id"),
        )
        study["evaluation_domain"] = evaluation_domain
        config["evaluation_domain"] = evaluation_domain
        ensure_pycocotools_for_research(
            domain=evaluation_domain,
            profile=str((profile or {}).get("id") or study.get("profile") or ""),
            metrics=metrics,
        )

        exec_mode = ExecutionMode(profile.get("execution_mode", ExecutionMode.COMPATIBILITY.value))
        pipeline_engine = PipelineEngine(execution_mode=exec_mode)
        optimization_engine = OptimizationEngine(
            pipeline_engine=pipeline_engine,
            evaluation_engine=self.evaluation_engine,
        )

        split_policy = dict(config.get("split_policy") or {})
        split_seed = config.get("split_seed")
        if split_seed is None:
            split_seed = split_policy.get("seed", 42)
        split_policy["seed"] = int(split_seed)
        preview = self.split_service.preview(dataset, split_policy)
        assignments = preview["assignments"]

        optimizer_seeds = [int(s) for s in (config.get("seeds") or [42])]
        val_items = [i for i in dataset.get("items") or [] if assignments.get(str(i["id"])) == "validation"]
        search_items = [i for i in dataset.get("items") or [] if assignments.get(str(i["id"])) == "search"]
        if not search_items:
            search_items = [i for i in dataset.get("items") or [] if assignments.get(str(i["id"])) != "test"][:1]
        test_items = [i for i in dataset.get("items") or [] if assignments.get(str(i["id"])) == "test"]

        started = time.perf_counter()
        self._raise_if_lease_lost(lease_lost, lease_lost_reason)
        self.jobs.update_fenced(
            job_id,
            worker_id,
            lease_token,
            {
                "state": "RUNNING",
                "progress": {
                    "completed": 0,
                    "total": max(1, len(optimizer_seeds) * (len(search_items) + len(val_items) + len(test_items))),
                    "failed_count": 0,
                    "elapsed_ms": 0.0,
                    "phase": "search",
                    "current_split": "search",
                    "current_candidate": None,
                    "current_image": None,
                    "current_seed": None,
                },
            },
        )

        run_ids: list[str] = []
        for seed in optimizer_seeds:
            stop = self._check_control(
                job_id,
                worker_id,
                lease_token,
                lease_lost=lease_lost,
                lease_lost_reason=lease_lost_reason,
            )
            if stop:
                return

            candidate_pool = self._durable_search(
                job_id=job_id,
                seed=seed,
                search_items=search_items,
                study=study,
                config=config,
                optimization_engine=optimization_engine,
                started=started,
                worker_id=worker_id,
                lease_token=lease_token,
                lease_lost=lease_lost,
                lease_lost_reason=lease_lost_reason,
            )
            stop = self._check_control(
                job_id,
                worker_id,
                lease_token,
                lease_lost=lease_lost,
                lease_lost_reason=lease_lost_reason,
            )
            if stop:
                return

            matrix, means, best_dataset_metrics = self._durable_validation(
                job_id=job_id,
                seed=seed,
                candidate_pool=candidate_pool,
                val_items=val_items,
                study=study,
                metrics=metrics,
                weights=weights,
                eval_config=eval_config,
                pipeline_engine=pipeline_engine,
                started=started,
                worker_id=worker_id,
                lease_token=lease_token,
                lease_lost=lease_lost,
                lease_lost_reason=lease_lost_reason,
            )
            if not means:
                raise ValueError("No complete validation candidates")
            means.sort(key=lambda r: r[1], reverse=True)
            best_sig, best_score, best_steps = means[0]
            self._raise_if_lease_lost(lease_lost, lease_lost_reason)
            self.jobs.update_fenced(
                job_id,
                worker_id,
                lease_token,
                {
                    "tentative_validation_best": {
                        "signature": best_sig,
                        "validation_score": best_score,
                        "seed": seed,
                    }
                },
            )
            use_dataset_ap = uses_dataset_detection_metrics(
                metrics, evaluation_domain=evaluation_domain
            )
            selection_basis = {
                "method": (
                    "dataset_level_coco_ap_on_validation"
                    if use_dataset_ap
                    else "mean_validation_score_over_full_candidate_pool"
                ),
                "validation_score": best_score,
                "selected_signature": best_sig,
                "validation_image_count": len(val_items),
                "candidate_count": len(candidate_pool),
                "active_weights": weights,
                "dataset_detection_metrics": best_dataset_metrics,
            }

            stop = self._check_control(
                job_id,
                worker_id,
                lease_token,
                lease_lost=lease_lost,
                lease_lost_reason=lease_lost_reason,
            )
            if stop:
                return

            raw_records = self._durable_evaluate_selected(
                job_id=job_id,
                seed=seed,
                chosen_steps=best_steps,
                items=list(dataset.get("items") or []),
                assignments=assignments,
                study=study,
                metrics=metrics,
                weights=weights,
                eval_config=eval_config,
                pipeline_engine=pipeline_engine,
                started=started,
                worker_id=worker_id,
                lease_token=lease_token,
                lease_lost=lease_lost,
                lease_lost_reason=lease_lost_reason,
            )

            # Crash recovery: reuse PREPARED/PUBLISHED for this seed (same run_key),
            # do not recompute a new manifest that would fork identity.
            existing_pub = self._find_job_publication(
                job_id, seed=seed, run_kind="primary_test"
            )
            if existing_pub is not None:
                self._raise_if_lease_lost(lease_lost, lease_lost_reason)
                is_last_seed = seed == optimizer_seeds[-1]
                if existing_pub["state"] == "PREPARED":
                    resumed = self.publication.resume_pending_publications(
                        job_id,
                        worker_id,
                        lease_token,
                        seal_study_for_primary=is_last_seed,
                        evaluation_domain=evaluation_domain if is_last_seed else None,
                        all_run_ids_for_seal=(
                            list(run_ids) + [str(existing_pub["run_id"])]
                            if is_last_seed
                            else None
                        ),
                    )
                    run = resumed[0] if resumed else self.runs.get(str(existing_pub["run_id"]))
                else:
                    run = self.runs.get(str(existing_pub["run_id"]))
                if run["id"] not in run_ids:
                    run_ids.append(run["id"])
                self.jobs.update_fenced(
                    job_id,
                    worker_id,
                    lease_token,
                    {
                        "manifest_sha256": existing_pub.get("manifest_sha256"),
                        "run_ids": run_ids,
                    },
                )
                continue

            timing_ms = {
                "decode": 0.0,
                "process": 0.0,
                "evaluate": float((time.perf_counter() - started) * 1000.0),
                "encode": 0.0,
                "total": float((time.perf_counter() - started) * 1000.0),
            }
            manifest = self.manifest_service.build_manifest(
                study={**study, **config},
                dataset=dataset,
                seed=seed,
                selected_pipeline=[self._step_to_dict(s) for s in best_steps],
                split_policy=preview["policy"],
                timing_ms=timing_ms,
                candidate_pool=candidate_pool,
                selection_basis=selection_basis,
                weights=weights,
                active_weights=weights,
                evaluation_config=eval_config.to_dict(),
                metrics=metrics,
                assignments=assignments,
                profile=profile,
                optimizer_seed=seed,
                split_seed=int(split_seed),
                execution_mode=exec_mode.value,
                nondeterminism={},
                pareto_front=[],
            )
            manifest_sha = sha256_json(manifest)
            aggregates = self.stats_service.aggregate_run({"raw_records": raw_records})
            research_exact = str((profile or {}).get("id") or "") == "research_exact"
            if is_detection_domain(evaluation_domain) and use_dataset_ap:
                split_aggregates, dataset_metrics = finalize_run_detection_metrics(
                    raw_records=raw_records,
                    aggregates=aggregates,
                    research_exact=research_exact,
                )
            else:
                split_aggregates, dataset_metrics = aggregates, {}
            self._raise_if_lease_lost(lease_lost, lease_lost_reason)
            study_version = int(study.get("version", 1))
            is_last_seed = seed == optimizer_seeds[-1]
            run_payload = {
                "study_id": study_id,
                "status": "completed",
                "run_kind": "primary_test",
                "seed": seed,
                "job_id": job_id,
                "study_version": study_version,
                "selected_pipeline_label": " -> ".join(s.algorithm_id for s in best_steps),
                "manifest": manifest,
                "manifest_sha256": manifest_sha,
                "raw_records": raw_records,
                "split_aggregates": split_aggregates,
                "dataset_metrics": dataset_metrics,
                "candidate_summary": candidate_pool[:10],
                "selection_basis": selection_basis,
                "validation_matrix": matrix,
            }
            predicted_run_id = deterministic_run_id(
                make_run_key(
                    study_id=study_id,
                    study_version=study_version,
                    job_id=job_id,
                    seed=seed,
                    run_kind="primary_test",
                    manifest_sha256=manifest_sha,
                )
            )
            seal_ids = list(run_ids) + [predicted_run_id] if is_last_seed else None
            run = self.publication.publish_primary_run(
                job_id=job_id,
                worker_id=worker_id,
                lease_token=lease_token,
                study_id=study_id,
                study_version=study_version,
                seed=seed,
                run_kind="primary_test",
                manifest=manifest,
                manifest_sha256=manifest_sha,
                run_payload=run_payload,
                seal_study=is_last_seed,
                all_run_ids_for_seal=seal_ids,
                evaluation_domain=evaluation_domain if is_last_seed else None,
            )
            run_ids.append(run["id"])
            self._raise_if_lease_lost(lease_lost, lease_lost_reason)
            self.jobs.update_fenced(
                job_id,
                worker_id,
                lease_token,
                {"manifest_sha256": manifest_sha, "run_ids": run_ids},
            )

        self.publication.resume_pending_publications(
            job_id,
            worker_id,
            lease_token,
            seal_study_for_primary=True,
            evaluation_domain=evaluation_domain,
            all_run_ids_for_seal=run_ids,
        )
        self._raise_if_lease_lost(lease_lost, lease_lost_reason)
        prog = self.jobs.get(job_id).get("progress") or {}
        prog["phase"] = "completed"
        prog["elapsed_ms"] = float((time.perf_counter() - started) * 1000.0)
        check_failpoint("before_completed")
        self.jobs.update_fenced(
            job_id,
            worker_id,
            lease_token,
            {"state": "COMPLETED", "progress": prog, "run_ids": run_ids},
        )

    def _durable_search(
        self,
        *,
        job_id: str,
        seed: int,
        search_items: list[dict[str, Any]],
        study: dict[str, Any],
        config: dict[str, Any],
        optimization_engine: OptimizationEngine,
        started: float,
        worker_id: str,
        lease_token: str,
        lease_lost: threading.Event,
        lease_lost_reason: list[str],
    ) -> list[dict[str, Any]]:
        pool: dict[str, dict[str, Any]] = {}
        for item in search_items:
            stop = self._check_control(
                job_id,
                worker_id,
                lease_token,
                lease_lost=lease_lost,
                lease_lost_reason=lease_lost_reason,
            )
            if stop:
                raise RuntimeError(stop)
            trial_key = f"search|seed={seed}|image={item['id']}"
            cached = self.jobs.load_checkpoint(job_id, trial_key)
            if cached and cached.get("status") == "completed":
                for cand in cached.get("candidates") or []:
                    pool.setdefault(cand["signature"], cand)
                self._bump_progress(
                    job_id,
                    started,
                    phase="search",
                    seed=seed,
                    image=item["id"],
                    split="search",
                    worker_id=worker_id,
                    lease_token=lease_token,
                    lease_lost=lease_lost,
                    lease_lost_reason=lease_lost_reason,
                )
                continue
            image = base64_to_image(self.assets.get_base64(item["image_hash"]))
            gt_mask = (
                base64_to_image(self.assets.get_base64(item["ground_truth_mask_hash"]))
                if item.get("ground_truth_mask_hash")
                else None
            )
            result = optimization_engine.optimize(
                image,
                config["goal_id"],
                strategy=config.get("strategy", "random"),
                max_candidates=int(config.get("max_candidates", 6)),
                max_trials_per_template=int(config.get("max_trials_per_template", 3)),
                weights=config.get("weights") or None,
                seed=seed,
                preview_max_side=config.get("preview_max_side"),
                full_res_refine=bool(config.get("full_res_refine", True)),
                ground_truth_mask=gt_mask,
                ground_truth_boxes=item.get("ground_truth_boxes") or [],
            )
            candidates = []
            for candidate in result.candidates:
                signature = json.dumps(
                    [self._step_to_dict(s) for s in candidate.steps],
                    sort_keys=True,
                    ensure_ascii=False,
                )
                entry = {
                    "signature": signature,
                    "pipeline_label": " -> ".join(s.algorithm_id for s in candidate.steps),
                    "steps": [self._step_to_dict(s) for s in candidate.steps],
                    "search_probe_score": candidate.weighted_score,
                }
                candidates.append(entry)
                pool.setdefault(signature, entry)
            self._raise_if_lease_lost(lease_lost, lease_lost_reason)
            self.jobs.commit_trial_fenced(
                job_id,
                worker_id,
                lease_token,
                trial_key,
                {"status": "completed", "candidates": candidates, "phase": "search"},
            )
            self._bump_progress(
                job_id,
                started,
                phase="search",
                seed=seed,
                image=item["id"],
                split="search",
                worker_id=worker_id,
                lease_token=lease_token,
                lease_lost=lease_lost,
                lease_lost_reason=lease_lost_reason,
            )
        if not pool:
            raise ValueError("No search candidates")
        return list(pool.values())

    def _durable_validation(
        self,
        *,
        job_id: str,
        seed: int,
        candidate_pool: list[dict[str, Any]],
        val_items: list[dict[str, Any]],
        study: dict[str, Any],
        metrics: list[str],
        weights: dict[str, float],
        eval_config: EvaluationConfig,
        pipeline_engine: PipelineEngine,
        started: float,
        worker_id: str,
        lease_token: str,
        lease_lost: threading.Event,
        lease_lost_reason: list[str],
    ) -> tuple[list[dict[str, Any]], list[tuple[str, float, list[PipelineStep]]], dict[str, Any] | None]:
        matrix: list[dict[str, Any]] = []
        means: list[tuple[str, float, list[PipelineStep]]] = []
        total_extra = len(candidate_pool) * len(val_items)
        job = self.jobs.get(job_id)
        prog = dict(job.get("progress") or {})
        prog["total"] = max(int(prog.get("total") or 0), int(prog.get("completed") or 0) + total_extra)
        self._raise_if_lease_lost(lease_lost, lease_lost_reason)
        self.jobs.update_fenced(job_id, worker_id, lease_token, {"progress": prog})
        profile = resolve_study_profile(study)
        research_exact = str(profile.get("id") or "") == "research_exact"
        evaluation_domain = resolve_evaluation_domain(study, study.get("goal_id"))
        use_dataset_ap = uses_dataset_detection_metrics(
            metrics, evaluation_domain=evaluation_domain
        )
        dataset_metrics_by_sig: dict[str, dict[str, Any]] = {}

        for candidate in candidate_pool:
            steps = [
                PipelineStep(
                    algorithm_id=s["algorithm_id"],
                    parameters=dict(s.get("parameters") or {}),
                    enabled=bool(s.get("enabled", True)),
                    step_id=s.get("step_id"),
                )
                for s in candidate["steps"]
            ]
            scores: list[float | None] = []
            val_records: list[dict[str, Any]] = []
            for item in val_items:
                stop = self._check_control(
                    job_id,
                    worker_id,
                    lease_token,
                    lease_lost=lease_lost,
                    lease_lost_reason=lease_lost_reason,
                )
                if stop:
                    raise RuntimeError(stop)
                trial_key = f"validation|seed={seed}|sig={candidate['signature'][:48]}|image={item['id']}"
                cached = self.jobs.load_checkpoint(job_id, trial_key)
                if cached and cached.get("status") == "completed":
                    score = cached.get("weighted_score")
                    matrix.append(
                        {
                            "signature": candidate["signature"],
                            "image_id": item["id"],
                            "weighted_score": score,
                            "failed": score is None,
                            "from_checkpoint": True,
                        }
                    )
                    scores.append(float(score) if score is not None else None)
                    if cached.get("detection_eval"):
                        val_records.append(
                            {
                                "image_id": item["id"],
                                "split": "validation",
                                "detection_eval": cached["detection_eval"],
                                "weighted_score": score,
                            }
                        )
                    self._bump_progress(
                        job_id,
                        started,
                        phase="validation",
                        seed=seed,
                        image=item["id"],
                        split="validation",
                        candidate=candidate.get("pipeline_label"),
                        worker_id=worker_id,
                        lease_token=lease_token,
                        lease_lost=lease_lost,
                        lease_lost_reason=lease_lost_reason,
                    )
                    continue
                try:
                    record = self._score(
                        item=item,
                        steps=steps,
                        study=study,
                        metrics=metrics,
                        weights=weights,
                        eval_config=eval_config,
                        pipeline_engine=pipeline_engine,
                    )
                    score = record["weighted_score"]
                    self._raise_if_lease_lost(lease_lost, lease_lost_reason)
                    self.jobs.commit_trial_fenced(
                        job_id,
                        worker_id,
                        lease_token,
                        trial_key,
                        {
                            "status": "completed",
                            "weighted_score": score,
                            "raw_metrics": record.get("raw_metrics"),
                            "artifact_content_hash": record.get("artifact_content_hash"),
                            "detection_eval": record.get("detection_eval"),
                            "phase": "validation",
                        },
                    )
                    matrix.append(
                        {
                            "signature": candidate["signature"],
                            "image_id": item["id"],
                            "weighted_score": score,
                            "failed": score is None,
                        }
                    )
                    scores.append(float(score) if score is not None else None)
                    val_records.append(record)
                except LeaseLostError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    self._raise_if_lease_lost(lease_lost, lease_lost_reason)
                    self.jobs.commit_trial_fenced(
                        job_id,
                        worker_id,
                        lease_token,
                        trial_key,
                        {"status": "failed", "error": str(exc), "phase": "validation"},
                    )
                    failed = list(self.jobs.get(job_id).get("failed_trials") or [])
                    failed.append(trial_key)
                    prog = self.jobs.get(job_id).get("progress") or {}
                    prog["failed_count"] = int(prog.get("failed_count") or 0) + 1
                    self.jobs.update_fenced(
                        job_id,
                        worker_id,
                        lease_token,
                        {"failed_trials": failed, "progress": prog},
                    )
                    matrix.append(
                        {
                            "signature": candidate["signature"],
                            "image_id": item["id"],
                            "weighted_score": None,
                            "failed": True,
                            "error": str(exc),
                        }
                    )
                    scores.append(None)
                self._bump_progress(
                    job_id,
                    started,
                    phase="validation",
                    seed=seed,
                    image=item["id"],
                    split="validation",
                    candidate=candidate.get("pipeline_label"),
                    worker_id=worker_id,
                    lease_token=lease_token,
                    lease_lost=lease_lost,
                    lease_lost_reason=lease_lost_reason,
                )

            if any(s is None for s in scores) or len(scores) != len(val_items):
                continue
            if use_dataset_ap:
                if len(val_records) != len(val_items):
                    continue
                ap_score, dataset_metrics = score_candidate_dataset_ap(
                    val_records=val_records,
                    metrics=metrics,
                    research_exact=research_exact,
                )
                if ap_score is None:
                    continue
                mean_score = float(ap_score)
                dataset_metrics_by_sig[candidate["signature"]] = dataset_metrics
            else:
                mean_score = sum(float(s) for s in scores) / len(scores)
            means.append((candidate["signature"], mean_score, steps))

        best_dataset_metrics = None
        if means:
            means_sorted = sorted(means, key=lambda r: r[1], reverse=True)
            best_dataset_metrics = dataset_metrics_by_sig.get(means_sorted[0][0])
        return matrix, means, best_dataset_metrics

    def _durable_evaluate_selected(
        self,
        *,
        job_id: str,
        seed: int,
        chosen_steps: list[PipelineStep],
        items: list[dict[str, Any]],
        assignments: dict[str, str],
        study: dict[str, Any],
        metrics: list[str],
        weights: dict[str, float],
        eval_config: EvaluationConfig,
        pipeline_engine: PipelineEngine,
        started: float,
        worker_id: str,
        lease_token: str,
        lease_lost: threading.Event,
        lease_lost_reason: list[str],
    ) -> list[dict[str, Any]]:
        raw_records: list[dict[str, Any]] = []
        for item in items:
            split = assignments.get(str(item["id"]), "unknown")
            if split not in {"validation", "test", "search"}:
                continue
            stop = self._check_control(
                job_id,
                worker_id,
                lease_token,
                lease_lost=lease_lost,
                lease_lost_reason=lease_lost_reason,
            )
            if stop:
                raise RuntimeError(stop)
            trial_key = f"eval|seed={seed}|split={split}|image={item['id']}"
            cached = self.jobs.load_checkpoint(job_id, trial_key)
            if cached and cached.get("status") == "completed" and cached.get("record"):
                raw_records.append(cached["record"])
                self._bump_progress(
                    job_id,
                    started,
                    phase="test" if split == "test" else "eval",
                    seed=seed,
                    image=item["id"],
                    split=split,
                    worker_id=worker_id,
                    lease_token=lease_token,
                    lease_lost=lease_lost,
                    lease_lost_reason=lease_lost_reason,
                )
                continue
            record = self._score(
                item=item,
                steps=chosen_steps,
                study=study,
                metrics=metrics,
                weights=weights,
                eval_config=eval_config,
                pipeline_engine=pipeline_engine,
            )
            record["split"] = split
            record["selected"] = True
            self._raise_if_lease_lost(lease_lost, lease_lost_reason)
            self.jobs.commit_trial_fenced(
                job_id,
                worker_id,
                lease_token,
                trial_key,
                {"status": "completed", "record": record, "phase": "eval", "split": split},
            )
            raw_records.append(record)
            self._bump_progress(
                job_id,
                started,
                phase="test" if split == "test" else "eval",
                seed=seed,
                image=item["id"],
                split=split,
                worker_id=worker_id,
                lease_token=lease_token,
                lease_lost=lease_lost,
                lease_lost_reason=lease_lost_reason,
            )
        return raw_records

    def _score(
        self,
        *,
        item: dict[str, Any],
        steps: list[PipelineStep],
        study: dict[str, Any],
        metrics: list[str],
        weights: dict[str, float],
        eval_config: EvaluationConfig,
        pipeline_engine: PipelineEngine,
    ) -> dict[str, Any]:
        import hashlib

        import numpy as np

        goal = get_goal(study["goal_id"])
        image = base64_to_image(self.assets.get_base64(item["image_hash"]))
        gt_mask = (
            base64_to_image(self.assets.get_base64(item["ground_truth_mask_hash"]))
            if item.get("ground_truth_mask_hash")
            else None
        )
        result = pipeline_engine.execute(image, steps, keep_intermediates=False)
        evaluation = self.evaluation_engine.evaluate_context(
            EvaluationContext(
                source_image=image,
                processed_image=result.output_preview
                if result.output_preview is not None
                else result.output_image,
                clean_reference=None,
                mask_ground_truth=gt_mask,
                bbox_ground_truth=item.get("ground_truth_boxes") or None,
                goal_id=goal.id,
                processing_time_ms=result.total_elapsed_ms,
                evaluation_config=eval_config,
                processed_artifact=result.output_artifact,
            ),
            metrics=[*metrics, "processing_time_ms"],
        )
        bundle = build_score_bundle(
            evaluation=evaluation,
            goal=goal,
            weights=weights,
            has_clean_reference=False,
            has_supervised_gt=gt_mask is not None or bool(item.get("ground_truth_boxes")),
        )
        evaluation.scoring = bundle.to_dict()
        h = hashlib.sha256()
        art = result.output_artifact
        h.update(str(art.kind).encode())
        if art.data is not None:
            arr = np.ascontiguousarray(art.data)
            h.update(arr.tobytes())
        processed = (
            result.output_preview if result.output_preview is not None else result.output_image
        )
        record = {
            "image_id": item["id"],
            "weighted_score": bundle.final_score,
            "total_elapsed_ms": result.total_elapsed_ms,
            "evaluation": evaluation.to_dict(),
            "scoring": bundle.to_dict(),
            "artifact": art.to_metadata_dict(),
            "artifact_content_hash": h.hexdigest(),
            "raw_metrics": dict(evaluation.metrics),
            "normalized_metrics": (bundle.to_dict().get("normalized") or {}),
            "final_score": bundle.final_score,
            "step_artifact_manifest": result.step_artifact_manifest,
            "candidate_label": bundle.candidate_label,
        }
        evaluation_domain = resolve_evaluation_domain(study, study.get("goal_id") or goal.id)
        detection_eval = build_detection_eval_payload(
            image_id=str(item["id"]),
            image=image,
            gt_boxes_raw=item.get("ground_truth_boxes") or [],
            artifact=result.output_artifact,
            processed_image=processed,
            evaluation_domain=evaluation_domain,
        )
        if detection_eval is not None:
            record["detection_eval"] = detection_eval
            annotate_per_image_detection_diagnostic(record)
        return record

    def _bump_progress(
        self,
        job_id: str,
        started: float,
        *,
        phase: str,
        seed: int,
        image: str,
        split: str,
        worker_id: str,
        lease_token: str,
        lease_lost: threading.Event,
        lease_lost_reason: list[str],
        candidate: str | None = None,
    ) -> None:
        self._raise_if_lease_lost(lease_lost, lease_lost_reason)
        job = self.jobs.get(job_id)
        prog = dict(job.get("progress") or {})
        prog["completed"] = int(prog.get("completed") or 0) + 1
        prog["elapsed_ms"] = float((time.perf_counter() - started) * 1000.0)
        prog["phase"] = phase
        prog["current_seed"] = seed
        prog["current_image"] = image
        prog["current_split"] = split
        prog["current_candidate"] = candidate
        self.jobs.update_fenced(
            job_id,
            worker_id,
            lease_token,
            {"progress": prog, "state": "RUNNING"},
        )

    @staticmethod
    def _step_to_dict(step: PipelineStep) -> dict[str, Any]:
        return {
            "step_id": step.step_id,
            "algorithm_id": step.algorithm_id,
            "parameters": dict(step.parameters),
            "enabled": step.enabled,
        }

