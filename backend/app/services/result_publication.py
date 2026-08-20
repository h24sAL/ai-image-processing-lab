"""Fenced PREPARED → PUBLISHED result publication protocol."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.services.atomic_io import sha256_bytes, write_content_addressed_json
from app.services.failpoints import check_failpoint
from app.services.lease_errors import LeaseLostError
from app.services.run_identity import deterministic_run_id, make_run_key
from app.services.run_store import RunStore
from app.services.study_job_store import StudyJobStore, sha256_json
from app.services.study_store import StudyStore


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResultPublicationService:
    def __init__(
        self,
        jobs: StudyJobStore,
        runs: RunStore,
        studies: StudyStore,
    ) -> None:
        self.jobs = jobs
        self.runs = runs
        self.studies = studies

    def publish_primary_run(
        self,
        *,
        job_id: str,
        worker_id: str,
        lease_token: str,
        study_id: str,
        study_version: int,
        seed: int,
        run_kind: str,
        manifest: dict[str, Any] | None,
        manifest_sha256: str | None,
        run_payload: dict[str, Any],
        seal_study: bool = True,
        all_run_ids_for_seal: list[str] | None = None,
        evaluation_domain: str | None = None,
        failpoint: str | None = None,
        complete_job: bool = False,
    ) -> dict[str, Any]:
        """Idempotent fenced publication: PREPARED → Run/Study → PUBLISHED."""
        if failpoint:
            from app.services.failpoints import set_failpoint

            set_failpoint(failpoint)
        try:
            return self._publish_primary_run_body(
                job_id=job_id,
                worker_id=worker_id,
                lease_token=lease_token,
                study_id=study_id,
                study_version=study_version,
                seed=seed,
                run_kind=run_kind,
                manifest=manifest,
                manifest_sha256=manifest_sha256,
                run_payload=run_payload,
                seal_study=seal_study,
                all_run_ids_for_seal=all_run_ids_for_seal,
                evaluation_domain=evaluation_domain,
                complete_job=complete_job,
            )
        finally:
            if failpoint:
                from app.services.failpoints import set_failpoint

                set_failpoint(None)

    def _publish_primary_run_body(
        self,
        *,
        job_id: str,
        worker_id: str,
        lease_token: str,
        study_id: str,
        study_version: int,
        seed: int,
        run_kind: str,
        manifest: dict[str, Any] | None,
        manifest_sha256: str | None,
        run_payload: dict[str, Any],
        seal_study: bool = True,
        all_run_ids_for_seal: list[str] | None = None,
        evaluation_domain: str | None = None,
        complete_job: bool = False,
    ) -> dict[str, Any]:
        self._assert_lease(job_id, worker_id, lease_token)

        m_sha = manifest_sha256
        if m_sha is None:
            if not isinstance(manifest, dict):
                raise ValueError("manifest or manifest_sha256 is required")
            m_sha = sha256_json(manifest)

        run_key = make_run_key(
            study_id=study_id,
            study_version=study_version,
            job_id=job_id,
            seed=seed,
            run_kind=run_kind,
            manifest_sha256=m_sha,
        )
        run_id = deterministic_run_id(run_key)

        existing_pub = self.jobs.get_publication_by_run_key(run_key)
        if existing_pub is not None and existing_pub["state"] == "PUBLISHED":
            return self.runs.get(existing_pub["run_id"] or run_id)

        payload = dict(run_payload)
        payload["id"] = run_id
        payload["run_key"] = run_key
        payload["study_id"] = study_id
        payload["study_version"] = study_version
        payload["job_id"] = job_id
        payload["seed"] = seed
        payload["run_kind"] = run_kind
        payload["manifest_sha256"] = m_sha
        if manifest is not None and "manifest" not in payload:
            payload["manifest"] = manifest
        payload.setdefault("created_at", _utc_now_iso())
        payload.setdefault("status", "completed")

        if existing_pub is not None and existing_pub["state"] == "PREPARED":
            payload_path = Path(existing_pub["payload_path"])
            payload_sha = existing_pub["payload_sha256"]
            if not payload_path.exists():
                path, digest = write_content_addressed_json(
                    self.runs.artifacts_dir, payload
                )
                payload_path, payload_sha = path, digest
                self.jobs.upsert_publication_prepared(
                    publication_id=existing_pub["publication_id"],
                    job_id=job_id,
                    run_key=run_key,
                    run_id=run_id,
                    study_id=study_id,
                    study_version=study_version,
                    seed=seed,
                    run_kind=run_kind,
                    manifest_sha256=m_sha,
                    payload_path=str(payload_path),
                    payload_sha256=payload_sha,
                    lease_token=lease_token,
                )
        else:
            path, digest = write_content_addressed_json(
                self.runs.artifacts_dir, payload
            )
            check_failpoint("after_artifact")
            pub_id = str(uuid.uuid4())
            self.jobs.upsert_publication_prepared(
                publication_id=pub_id,
                job_id=job_id,
                run_key=run_key,
                run_id=run_id,
                study_id=study_id,
                study_version=study_version,
                seed=seed,
                run_kind=run_kind,
                manifest_sha256=m_sha,
                payload_path=str(path),
                payload_sha256=digest,
                lease_token=lease_token,
            )
            check_failpoint("after_prepared")

        # Critical fence: stale token must not mutate Run/Study.
        self._assert_lease(job_id, worker_id, lease_token)

        record, _created = self.runs.create_if_absent(run_key, payload)
        check_failpoint("after_run")

        self._assert_lease(job_id, worker_id, lease_token)

        published_run_id = str(record["id"])
        if seal_study:
            seal_ids = list(all_run_ids_for_seal or [])
            if published_run_id not in seal_ids:
                seal_ids.append(published_run_id)
            self.studies.seal_after_primary_publication(
                study_id,
                run_ids=seal_ids,
                evaluation_domain=evaluation_domain,
            )
        elif str(run_kind) == "reproducibility_verification":
            self.studies.append_verification_run(study_id, published_run_id)
        else:
            self.studies.append_run_id(study_id, published_run_id)

        check_failpoint("after_seal")

        self.jobs.mark_publication_published(
            run_key,
            worker_id=worker_id,
            lease_token=lease_token,
            job_id=job_id,
            run_id=published_run_id,
        )

        if complete_job:
            check_failpoint("before_completed")
            self.jobs.update_fenced(
                job_id,
                worker_id,
                lease_token,
                {"state": "COMPLETED"},
            )

        return record

    def resume_pending_publications(
        self,
        job_id: str,
        worker_id: str,
        lease_token: str,
        *,
        seal_study_for_primary: bool = True,
        evaluation_domain: str | None = None,
        all_run_ids_for_seal: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Resume PREPARED publications for crash recovery before job completion."""
        self._assert_lease(job_id, worker_id, lease_token)
        pending = self.jobs.list_publications_for_job(job_id, state="PREPARED")
        resumed: list[dict[str, Any]] = []
        for pub in pending:
            payload_path = Path(pub["payload_path"])
            if not payload_path.exists():
                raise FileNotFoundError(
                    f"PREPARED publication artifact missing: {payload_path}"
                )
            raw = payload_path.read_bytes()
            if sha256_bytes(raw) != pub["payload_sha256"]:
                raise ValueError(
                    f"PREPARED publication sha256 mismatch: {pub['run_key']}"
                )
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError(f"Corrupt PREPARED payload: {pub['run_key']}")

            is_verification = pub["run_kind"] == "reproducibility_verification"
            record = self.publish_primary_run(
                job_id=job_id,
                worker_id=worker_id,
                lease_token=lease_token,
                study_id=pub["study_id"],
                study_version=int(pub["study_version"]),
                seed=int(pub["seed"]),
                run_kind=pub["run_kind"],
                manifest=payload.get("manifest") if isinstance(payload.get("manifest"), dict) else None,
                manifest_sha256=pub["manifest_sha256"],
                run_payload=payload,
                seal_study=bool(seal_study_for_primary) and not is_verification,
                all_run_ids_for_seal=all_run_ids_for_seal,
                evaluation_domain=evaluation_domain,
            )
            resumed.append(record)
        return resumed

    def _assert_lease(self, job_id: str, worker_id: str, lease_token: str) -> None:
        try:
            self.jobs.assert_lease(job_id, worker_id, lease_token)
        except LeaseLostError:
            raise
        except KeyError:
            raise
