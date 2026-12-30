"""Hyperparameter tuning service — grid search and random search.

Trials execute SEQUENTIALLY in a background thread to avoid thread pool
exhaustion.  Grid search is capped at ``MAX_GRID_COMBINATIONS`` to prevent
combinatorial explosion.  Each trial has a hard wall-clock limit enforced by
``threading.Timer`` that marks the job CANCELLED in the DB so the existing
``CancellationCheckCallback`` stops the Keras loop.

Progress is emitted via Socket.IO to a ``tuning:{session_id}`` room.
"""

import asyncio
import itertools
import math
import os
import threading
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import func, update
from sqlmodel import Session, select

from app.database import engine
from app.exceptions import AppException
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.training_metric import TrainingMetric
from app.models.tuning_session import TuningSession, TuningStatus, TuningStrategy
from app.shared.constants import SOCKETIO_DL_NAMESPACE
from app.shared.logging_config import get_logger
from app.socketio_instance import sio

logger = get_logger(__name__)

MAX_GRID_COMBINATIONS = int(os.getenv("MAX_GRID_COMBINATIONS", "50"))
TRIAL_TIMEOUT_SECONDS = int(os.getenv("TRIAL_TIMEOUT_SECONDS", "600"))
DEFAULT_TRIAL_ESTIMATE_SECONDS = int(os.getenv("DEFAULT_TRIAL_ESTIMATE_SECONDS", "120"))
MAX_CONCURRENT_TUNING_SESSIONS = int(os.getenv("MAX_CONCURRENT_TUNING_SESSIONS", "2"))

# Strong references to in-flight tuning tasks so asyncio doesn't GC them.
_tuning_tasks: set[asyncio.Task] = set()

# Serializes concurrency-limit check + PENDING TuningSession insertion so
# concurrent requests cannot both pass check_tuning_concurrency_limit before
# either commits its PENDING row.
tuning_admission_lock = threading.Lock()


def _utcnow() -> datetime:
    return datetime.now(UTC)


def make_session() -> Session:
    """Create a new DB session bound to the app engine.

    Used by the tuning loop running in a background thread.
    """
    return Session(engine)


def check_tuning_concurrency_limit(session: Session) -> None:
    """Raise HTTP 429 if the active tuning session limit is already reached.

    Counted across PENDING and RUNNING to guard against race windows where
    bursts of requests arrive before background loops flip the status to RUNNING.
    Uses func.count() on the database rather than loading rows into memory.
    """
    active_count = session.exec(
        select(func.count())
        .select_from(TuningSession)
        .where(TuningSession.status.in_((TuningStatus.PENDING, TuningStatus.RUNNING)))
    ).one()
    if active_count >= MAX_CONCURRENT_TUNING_SESSIONS:
        raise AppException(
            429,
            f"Max concurrent tuning sessions reached ({MAX_CONCURRENT_TUNING_SESSIONS}). Try again shortly.",
        )


def admit_tuning_session(
    session: Session,
    *,
    model_id: int,
    strategy: TuningStrategy,
    search_space: dict,
    max_trials: int,
    metric: str,
    direction: str,
    early_stop_threshold: float | None,
    total_trials: int,
) -> TuningSession:
    """Atomically verify the tuning concurrency limit and persist a PENDING session."""
    session_obj = TuningSession(
        model_id=model_id,
        strategy=strategy,
        search_space=search_space,
        max_trials=max_trials,
        metric=metric,
        direction=direction,
        early_stop_threshold=early_stop_threshold,
        total_trials=total_trials,
    )
    with tuning_admission_lock:
        check_tuning_concurrency_limit(session)
        session.add(session_obj)
        session.commit()
    session.refresh(session_obj)
    return session_obj


def resolve_trial_metric(session: Session, job_id: str, metric_name: str) -> float | None:
    """Read the final finite value of ``metric_name`` for a trial job.

    Falls back to the corresponding ``val_``-prefixed or unprefixed variant only
    when no row exists for ``metric_name``. Ignores non-finite values (NaN/Inf)
    so diverged metrics never poison tuning selection or JSON serialization.
    """
    alt_name = metric_name.removeprefix("val_") if metric_name.startswith("val_") else f"val_{metric_name}"
    for candidate_name in (metric_name, alt_name):
        row = session.exec(
            select(TrainingMetric)
            .where(TrainingMetric.job_id == job_id, TrainingMetric.metric_name == candidate_name)
            .order_by(TrainingMetric.epoch.desc())
            .limit(1)
        ).first()
        if row is not None:
            if row.metric_value is None or not math.isfinite(row.metric_value):
                return None
            return float(row.metric_value)
    return None


def _contains_non_finite_value(value: object) -> bool:
    """Return True if *value* is or contains a non-finite numeric value."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, int):
        try:
            return not math.isfinite(float(value))
        except OverflowError:
            return True
    if isinstance(value, str):
        try:
            return not math.isfinite(float(value.strip()))
        except (ValueError, OverflowError):
            return False
    if isinstance(value, (list, tuple)):
        return any(_contains_non_finite_value(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_non_finite_value(item) for item in value.values())
    return False


class TuningService:
    """Orchestrates hyperparameter tuning sessions with grid or random search."""

    # ------------------------------------------------------------------
    # Combination generators
    # ------------------------------------------------------------------

    def generate_grid_combinations(self, search_space: dict) -> list[dict]:
        """Generate all Cartesian-product combinations for discrete parameters.

        Raises ``AppException(400)`` if the number of combinations exceeds
        ``MAX_GRID_COMBINATIONS``.
        """
        discrete_params = {k: v for k, v in search_space.items() if isinstance(v, list)}
        if not discrete_params:
            return [{}]
        keys = list(discrete_params.keys())
        values = [discrete_params[k] for k in keys]
        combination_count = 1
        for parameter_values in values:
            combination_count *= len(parameter_values)
        if combination_count > MAX_GRID_COMBINATIONS:
            raise AppException(
                400,
                f"Grid search would produce {combination_count} combinations "
                f"(max {MAX_GRID_COMBINATIONS}). Reduce your search space.",
            )
        combinations = list(itertools.product(*values))
        return [dict(zip(keys, combo, strict=True)) for combo in combinations]

    def sample_random_combination(self, search_space: dict, rng: np.random.Generator) -> dict:
        """Sample one hyperparameter combination from the search space.

        Supports three spec types:
          - ``list``: uniform choice from the list.
          - ``{"type": "log_uniform", "min": ..., "max": ...}``: log-uniform.
          - ``{"type": "uniform", "min": ..., "max": ...}``: uniform.
        """
        params: dict = {}
        for key, spec in search_space.items():
            if isinstance(spec, list):
                chosen = rng.choice(spec)
                # Convert numpy types to native Python for JSON serialisation.
                params[key] = chosen.item() if hasattr(chosen, "item") else chosen
            elif isinstance(spec, dict) and spec.get("type") == "log_uniform":
                log_min = np.log(spec["min"])
                log_max = np.log(spec["max"])
                params[key] = float(np.exp(rng.uniform(log_min, log_max)))
            elif isinstance(spec, dict) and spec.get("type") == "uniform":
                params[key] = float(rng.uniform(spec["min"], spec["max"]))
        return params

    def validate_search_space(self, search_space: dict, strategy: str) -> None:
        """Validate a search space and raise ``AppException(400)`` if it is invalid.

        Guards against silent failures:
          - an empty search space or empty list values would otherwise produce a
            zero-trial session that completes without doing any work;
          - malformed dict specs (missing/invalid min/max) would otherwise crash
            the background tuning thread, leaving the session stuck in ``RUNNING``;
          - grid search only supports discrete (list) parameters, so a search space
            with no list parameter would yield a single useless ``{}`` trial.
        """
        if not isinstance(search_space, dict) or not search_space:
            raise AppException(400, "search_space must be a non-empty object")

        has_discrete = False

        for key, spec in search_space.items():
            if isinstance(spec, list):
                if not spec:
                    raise AppException(
                        400,
                        f"search_space['{key}'] must be a non-empty list",
                    )
                if _contains_non_finite_value(spec):
                    raise AppException(
                        400,
                        f"search_space['{key}'] cannot contain non-finite numeric values",
                    )
                has_discrete = True
            elif isinstance(spec, dict) and spec.get("type") in ("uniform", "log_uniform"):
                raw_min = spec.get("min")
                raw_max = spec.get("max")
                if (
                    isinstance(raw_min, bool)
                    or isinstance(raw_max, bool)
                    or not isinstance(raw_min, (int, float))
                    or not isinstance(raw_max, (int, float))
                ):
                    raise AppException(
                        400,
                        f"search_space['{key}'] must define numeric 'min' and 'max'",
                    )
                try:
                    min_val = float(raw_min)
                    max_val = float(raw_max)
                except (TypeError, ValueError, OverflowError):
                    raise AppException(
                        400,
                        f"search_space['{key}'] bounds 'min' and 'max' must be finite numbers",
                    ) from None
                if not (math.isfinite(min_val) and math.isfinite(max_val)):
                    raise AppException(
                        400,
                        f"search_space['{key}'] bounds 'min' and 'max' must be finite numbers",
                    )
                if min_val >= max_val:
                    raise AppException(
                        400,
                        f"search_space['{key}'] must have 'min' < 'max'",
                    )
                if spec.get("type") == "log_uniform" and min_val <= 0:
                    raise AppException(
                        400,
                        f"search_space['{key}'] must have 'min' > 0 for log_uniform",
                    )
                if spec.get("type") == "uniform" and not math.isfinite(max_val - min_val):
                    raise AppException(
                        400,
                        f"search_space['{key}'] range exceeds finite float bounds",
                    )
            else:
                raise AppException(
                    400,
                    f"search_space['{key}'] must be a non-empty list or a 'uniform'/'log_uniform' spec dict",
                )

        if strategy == TuningStrategy.GRID and not has_discrete:
            raise AppException(
                400,
                "Grid search requires at least one discrete (list) parameter",
            )

    # ------------------------------------------------------------------
    # Trial execution
    # ------------------------------------------------------------------

    def _run_single_trial(
        self,
        session_id: str,
        model_name: str,
        hyperparams: dict,
        trial_num: int,
        loop: asyncio.AbstractEventLoop,
    ) -> str:
        """Create a training-job row, run training with a timeout, return job_id.

        Runs synchronously in the tuning background thread.
        """
        from app.services.model_run import model_run
        from app.services.training_service import create_training_job

        with make_session() as session:
            model = session.exec(select(ModelBasic).where(ModelBasic.model_name == model_name)).first()
            if model is None:
                raise AppException(404, f"Model '{model_name}' not found")

            job = create_training_job(
                model_id=model.id,
                project_id=model.project_id,
                hyperparams=hyperparams,
                session=session,
            )
            job_id = job.id

            # Link job to tuning session.
            job.tuning_session_id = session_id
            session.add(job)
            session.commit()

        timer = threading.Timer(TRIAL_TIMEOUT_SECONDS, self._timeout_trial, args=[job_id])
        timer.start()
        try:
            with make_session() as session:
                model_run(model_name, session, loop=loop, job_id=job_id)
        except Exception as e:
            logger.error("Trial %d failed for tuning session %s: %s", trial_num, session_id, e)
            with make_session() as session:
                session.exec(
                    update(TrainingJob)
                    .where(
                        TrainingJob.id == job_id,
                        TrainingJob.status.in_((TrainingStatus.PENDING, TrainingStatus.RUNNING)),
                    )
                    .values(
                        status=TrainingStatus.FAILED,
                        completed_at=_utcnow(),
                        error_message=str(e)[:2000],
                    )
                )
                session.commit()
                session.expire_all()
        finally:
            timer.cancel()

        return job_id

    def _apply_hyperparams_to_model(self, model_name: str, hyperparams: dict) -> None:
        """Temporarily apply hyperparams to the model's DB config for a trial run."""
        with make_session() as session:
            model = session.exec(select(ModelBasic).where(ModelBasic.model_name == model_name)).first()
            if model is None:
                return
            # Store original values for restoration.
            if not hasattr(self, "_original_configs"):
                self._original_configs = {}
            self._original_configs[model_name] = {
                "optimizer": model.optimizer,
                "epochs": model.epochs,
                "batch_size": model.batch_size,
            }
            # Apply trial hyperparams.
            if "optimizer" in hyperparams:
                model.optimizer = hyperparams["optimizer"]
            if "epochs" in hyperparams:
                model.epochs = int(hyperparams["epochs"])
            if "batch_size" in hyperparams:
                model.batch_size = int(hyperparams["batch_size"])
            session.add(model)
            session.commit()

    def _restore_model_config(self, model_name: str) -> None:
        """Restore model config to pre-trial values."""
        originals = getattr(self, "_original_configs", {}).get(model_name)
        if originals is None:
            return
        with make_session() as session:
            model = session.exec(select(ModelBasic).where(ModelBasic.model_name == model_name)).first()
            if model is None:
                return
            model.optimizer = originals["optimizer"]
            model.epochs = originals["epochs"]
            model.batch_size = originals["batch_size"]
            session.add(model)
            session.commit()

    def _timeout_trial(self, job_id: str) -> None:
        """Called by ``threading.Timer`` if a trial exceeds the timeout.

        Atomically transitions only active (PENDING/RUNNING) jobs to CANCELLED
        so a late timeout never overwrites COMPLETED, FAILED, or already
        CANCELLED trial states or their completion metadata.
        """
        with make_session() as session:
            res = session.exec(
                update(TrainingJob)
                .where(
                    TrainingJob.id == job_id,
                    TrainingJob.status.in_((TrainingStatus.PENDING, TrainingStatus.RUNNING)),
                )
                .values(
                    status=TrainingStatus.CANCELLED,
                    completed_at=_utcnow(),
                    error_message="Trial timeout exceeded",
                )
            )
            session.commit()
            session.expire_all()
        if res.rowcount == 1:
            logger.warning("Trial timeout exceeded for job %s", job_id)

    def _get_trial_metric(self, job_id: str, metric_name: str) -> float | None:
        """Read the final finite value of ``metric_name`` for a job."""
        with make_session() as session:
            return resolve_trial_metric(session, job_id, metric_name)

    # ------------------------------------------------------------------
    # Main tuning loop
    # ------------------------------------------------------------------

    def _emit_progress(
        self,
        loop: asyncio.AbstractEventLoop,
        session_id: str,
        data: dict,
    ) -> None:
        """Thread-safely emit a tuning progress event to the session's room."""
        if loop is None or not loop.is_running():
            logger.warning("No running event loop for tuning emit (session %s)", session_id)
            return
        future = asyncio.run_coroutine_threadsafe(
            sio.emit(
                "tuning_progress",
                data,
                room=f"tuning:{session_id}",
                namespace=SOCKETIO_DL_NAMESPACE,
            ),
            loop,
        )
        try:
            future.result(timeout=5)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to emit tuning progress for session %s", session_id)

    def _is_session_running(self, session_id: str) -> bool:
        """Return True while the tuning session exists and remains in RUNNING."""
        with make_session() as session:
            ts = session.get(TuningSession, session_id)
            return ts is not None and ts.status == TuningStatus.RUNNING

    def _fail_tuning_session(
        self, session_id: str, loop: asyncio.AbstractEventLoop, message: str | None = None
    ) -> None:
        """Mark an active tuning session as FAILED and emit a completion event.

        Uses a conditional transition from PENDING/RUNNING so CANCELLED or
        COMPLETED sessions (and their completion timestamps) are never
        overwritten and never emit duplicate terminal events.
        """
        with make_session() as session:
            res = session.exec(
                update(TuningSession)
                .where(
                    TuningSession.id == session_id,
                    TuningSession.status.in_((TuningStatus.PENDING, TuningStatus.RUNNING)),
                )
                .values(status=TuningStatus.FAILED, completed_at=_utcnow())
            )
            session.commit()
            session.expire_all()
            if res.rowcount == 0:
                return
        self._emit_progress(
            loop,
            session_id,
            {
                "type": "tuning_complete",
                "status": TuningStatus.FAILED.value,
                "best_job_id": None,
                "best_metric": None,
                "error": message,
            },
        )

    def run_tuning_loop(
        self,
        session_id: str,
        model_name: str,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Main tuning loop.  Runs sequentially in a background thread.

        Generates trial combinations, executes each one, emits progress,
        and handles early stopping and cancellation.
        """
        # Atomically claim PENDING -> RUNNING so a session cancelled before the
        # worker starts is never revived into RUNNING.
        with make_session() as session:
            claim = session.exec(
                update(TuningSession)
                .where(TuningSession.id == session_id, TuningSession.status == TuningStatus.PENDING)
                .values(status=TuningStatus.RUNNING)
            )
            session.commit()
            session.expire_all()
            tuning_session = session.get(TuningSession, session_id)
            if tuning_session is None:
                logger.error("Tuning session %s not found", session_id)
                return
            if claim.rowcount == 0:
                logger.info(
                    "Tuning session %s is already %s; skipping tuning loop",
                    session_id,
                    tuning_session.status.value,
                )
                return

            strategy = tuning_session.strategy
            search_space = tuning_session.search_space
            max_trials = tuning_session.max_trials
            metric = tuning_session.metric
            direction = tuning_session.direction
            early_stop_threshold = tuning_session.early_stop_threshold

        try:
            # Validate the search space defensively so a malformed row can never
            # crash the loop below and leave the session stuck in RUNNING.
            try:
                self.validate_search_space(search_space, strategy)
            except AppException as e:
                logger.error("Tuning session %s has an invalid search space: %s", session_id, e.detail)
                self._fail_tuning_session(session_id, loop, str(e.detail))
                return

            # Generate trial combinations.
            if strategy == TuningStrategy.GRID:
                trials = self.generate_grid_combinations(search_space)
            else:
                rng = np.random.default_rng(seed=42)
                trials = [self.sample_random_combination(search_space, rng) for _ in range(max_trials)]

            # Update total trials unless cancelled meanwhile.
            with make_session() as session:
                ts = session.get(TuningSession, session_id)
                if ts is None or ts.status != TuningStatus.RUNNING:
                    logger.info("Tuning session %s no longer running before loop start; exiting", session_id)
                    return
                ts.total_trials = len(trials)
                session.add(ts)
                session.commit()

            best_metric: float | None = None
            best_job_id: str | None = None

            for trial_num, hyperparams in enumerate(trials):
                if not self._is_session_running(session_id):
                    logger.info("Tuning session %s was cancelled, stopping", session_id)
                    break

                # Run the trial.
                try:
                    job_id = self._run_single_trial(session_id, model_name, hyperparams, trial_num, loop)
                except Exception as e:
                    logger.error("Trial %d failed: %s", trial_num, e)
                    if not self._is_session_running(session_id):
                        logger.info("Tuning session %s was cancelled during failed trial, stopping", session_id)
                        break
                    # Update completed count even on failure.
                    with make_session() as session:
                        ts = session.get(TuningSession, session_id)
                        if ts is None or ts.status != TuningStatus.RUNNING:
                            break
                        ts.completed_trials += 1
                        session.add(ts)
                        session.commit()
                    continue

                # Recheck cancellation immediately after each trial before scoring or emitting progress.
                if not self._is_session_running(session_id):
                    logger.info("Tuning session %s was cancelled during trial %d, stopping", session_id, trial_num)
                    break

                with make_session() as session:
                    job = session.get(TrainingJob, job_id)
                    trial_completed = job is not None and job.status == TrainingStatus.COMPLETED

                # Only COMPLETED trials with finite metrics can become best_job_id or trigger early stopping.
                final_metric = self._get_trial_metric(job_id, metric) if trial_completed else None
                if final_metric is not None and not math.isfinite(final_metric):
                    final_metric = None

                # Update best.
                if final_metric is not None and (
                    best_metric is None
                    or (direction == "maximize" and final_metric > best_metric)
                    or (direction == "minimize" and final_metric < best_metric)
                ):
                    best_metric = final_metric
                    best_job_id = job_id

                # Update session progress.
                with make_session() as session:
                    ts = session.get(TuningSession, session_id)
                    if ts is None or ts.status != TuningStatus.RUNNING:
                        logger.info("Tuning session %s no longer running during progress update, stopping", session_id)
                        break
                    ts.completed_trials += 1
                    if best_job_id is not None:
                        ts.best_job_id = best_job_id
                    session.add(ts)
                    session.commit()

                # Emit progress.
                self._emit_progress(
                    loop,
                    session_id,
                    {
                        "type": "tuning_progress",
                        "trial": trial_num + 1,
                        "total": len(trials),
                        "job_id": job_id,
                        "hyperparams": hyperparams,
                        "metric": final_metric,
                        "best_metric": best_metric,
                        "best_job_id": best_job_id,
                    },
                )

                # Early stopping check.
                if early_stop_threshold is not None and final_metric is not None:
                    should_stop = (direction == "maximize" and final_metric >= early_stop_threshold) or (
                        direction == "minimize" and final_metric <= early_stop_threshold
                    )
                    if should_stop:
                        logger.info(
                            "Early stopping triggered for session %s: metric=%s threshold=%s",
                            session_id,
                            final_metric,
                            early_stop_threshold,
                        )
                        with make_session() as session:
                            ts = session.get(TuningSession, session_id)
                            if ts is None or ts.status != TuningStatus.RUNNING:
                                break
                            ts.early_stopped = True
                            session.add(ts)
                            session.commit()
                        break

            # Transition only RUNNING -> COMPLETED so concurrent cancel_tuning stays
            # CANCELLED and retains sole ownership of the cancellation terminal emit.
            completion_values: dict = {
                "status": TuningStatus.COMPLETED,
                "completed_at": _utcnow(),
            }
            if best_job_id is not None:
                completion_values["best_job_id"] = best_job_id

            with make_session() as session:
                res = session.exec(
                    update(TuningSession)
                    .where(TuningSession.id == session_id, TuningSession.status == TuningStatus.RUNNING)
                    .values(**completion_values)
                )
                session.commit()
                session.expire_all()
                transitioned_to_completed = res.rowcount == 1

            if transitioned_to_completed:
                self._emit_progress(
                    loop,
                    session_id,
                    {
                        "type": "tuning_complete",
                        "status": TuningStatus.COMPLETED.value,
                        "best_job_id": best_job_id,
                        "best_metric": best_metric,
                    },
                )
        except Exception as e:  # noqa: BLE001
            logger.exception("Tuning session %s failed unexpectedly: %s", session_id, e)
            try:
                self._fail_tuning_session(session_id, loop, str(e))
            except Exception:  # noqa: BLE001
                logger.exception("Failed to transition tuning session %s to FAILED after error", session_id)

    # ------------------------------------------------------------------
    # Duration estimation
    # ------------------------------------------------------------------

    def estimate_session_duration(self, model_id: int, n_trials: int) -> int:
        """Return estimated total duration in seconds.

        Uses the most recent completed job's wall-clock time for the same model.
        Falls back to ``DEFAULT_TRIAL_ESTIMATE_SECONDS`` if no history exists.
        """
        with make_session() as session:
            last_job = session.exec(
                select(TrainingJob)
                .where(TrainingJob.model_id == model_id, TrainingJob.status == TrainingStatus.COMPLETED)
                .order_by(TrainingJob.started_at.desc())
                .limit(1)
            ).first()
            if last_job and last_job.started_at and last_job.completed_at:
                per_trial = max(1.0, (last_job.completed_at - last_job.started_at).total_seconds())
            else:
                per_trial = DEFAULT_TRIAL_ESTIMATE_SECONDS
        return max(1, int(per_trial * n_trials))

    # ------------------------------------------------------------------
    # Apply best
    # ------------------------------------------------------------------

    def apply_best_params(self, session_id: str) -> dict:
        """Copy the best trial's hyperparams to the model's training config.

        Returns the applied hyperparams dict.
        Raises ``AppException`` if the session or best job is not found.
        """
        with make_session() as session:
            ts = session.get(TuningSession, session_id)
            if ts is None:
                raise AppException(404, "Tuning session not found")
            if ts.status != TuningStatus.COMPLETED:
                raise AppException(400, "Tuning session is not completed yet")
            if ts.best_job_id is None:
                raise AppException(400, "No best trial found for this tuning session")

            best_job = session.get(TrainingJob, ts.best_job_id)
            if best_job is None:
                raise AppException(400, "Best trial job not found")
            if best_job.status != TrainingStatus.COMPLETED:
                raise AppException(400, "Best trial is not completed")
            if best_job.hyperparams is None:
                raise AppException(400, "Best trial has no hyperparams")

            model = session.get(ModelBasic, ts.model_id)
            if model is None:
                raise AppException(404, "Model not found")

            hp = best_job.hyperparams
            if "optimizer" in hp:
                model.optimizer = hp["optimizer"]
            if "epochs" in hp:
                model.epochs = int(hp["epochs"])
            if "batch_size" in hp:
                model.batch_size = int(hp["batch_size"])

            session.add(model)
            session.commit()
            return hp


# Module-level singleton.
tuning_service = TuningService()


def launch_tuning_session(session_id: str, model_name: str, loop: asyncio.AbstractEventLoop) -> None:
    """Schedule a tuning session to run in the background.

    Uses ``asyncio.to_thread`` wrapped in a tracked task so the event loop
    keeps a strong reference until it finishes.
    """
    task = asyncio.create_task(asyncio.to_thread(tuning_service.run_tuning_loop, session_id, model_name, loop))
    _tuning_tasks.add(task)
    task.add_done_callback(_tuning_tasks.discard)


def orphan_recovery_tuning(session: Session | None = None) -> int:
    """Mark tuning sessions left PENDING/RUNNING by a crash as FAILED.

    Called on startup: any session still active in the DB cannot actually be
    running (the process that owned it is gone), so it is failed with a clear
    status and completed_at timestamp. Returns the number of sessions recovered.
    """
    own_session = session is None
    session = session or make_session()
    try:
        orphans = session.exec(
            select(TuningSession).where(TuningSession.status.in_((TuningStatus.PENDING, TuningStatus.RUNNING)))
        ).all()
        now = _utcnow()
        for ts in orphans:
            ts.status = TuningStatus.FAILED
            ts.completed_at = now
            session.add(ts)
        if orphans:
            session.commit()
            logger.info("Tuning orphan recovery: marked %d stale session(s) as failed", len(orphans))
        return len(orphans)
    finally:
        if own_session:
            session.close()
