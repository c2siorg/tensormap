"""Shared Socket.IO server instance used for real-time training progress.

Progress is isolated per training job via Socket.IO rooms: a client subscribes
to ``job_id`` and only receives that job's metrics (no global broadcast). Late
or reconnecting subscribers get a one-shot catch-up of the persisted history.
"""

import asyncio

import socketio

from app.auth import api_key_valid, socket_api_key
from app.config import get_settings
from app.shared.constants import SOCKETIO_DL_NAMESPACE, SOCKETIO_LISTENER
from app.shared.datetimes import isoformat_utc
from app.shared.logging_config import get_logger
from app.shared.training_events import training_event

logger = get_logger(__name__)

_settings = get_settings()

sio = socketio.AsyncServer(
    async_mode="asgi",
    cors_allowed_origins=_settings.cors_allowed_origins_list,
    cors_credentials=_settings.cors_allow_credentials,
)


@sio.on("connect", namespace=SOCKETIO_DL_NAMESPACE)
async def dl_connect(sid, environ, auth=None):
    """Accept and log client connections to the training progress namespace."""
    if not api_key_valid(socket_api_key(auth, environ), get_settings().api_key):
        raise ConnectionRefusedError("Invalid API key")
    client_ip = environ.get("REMOTE_ADDR", "unknown")
    logger.info("Client connected to training namespace: sid=%s, ip=%s", sid, client_ip)


def _load_catchup(job_id: str) -> dict | None:
    """Read a job's current status and full metric history (sync DB access).

    Returns None if the job does not exist. Runs in a worker thread because the
    DB layer is synchronous.
    """
    from app.models.training_job import TrainingJob
    from app.services.training_service import get_job_metrics_grouped, make_session

    with make_session() as session:
        job = session.get(TrainingJob, job_id)
        if job is None:
            return None
        return training_event(
            job_id,
            "catchup",
            status=job.status.value,
            started_at=isoformat_utc(job.started_at),
            metrics=get_job_metrics_grouped(job_id, session),
            best_checkpoint=(job.analysis_cache or {}).get("best_checkpoint"),
        )


@sio.on("subscribe_job", namespace=SOCKETIO_DL_NAMESPACE)
async def subscribe_job(sid, data):
    """Join the room for a job and replay its persisted metrics to this client."""
    job_id = (data or {}).get("job_id")
    if not job_id:
        return

    await sio.enter_room(sid, job_id, namespace=SOCKETIO_DL_NAMESPACE)

    # Catch-up: send everything persisted so far to this late/reconnecting client.
    catchup = await asyncio.to_thread(_load_catchup, job_id)
    if catchup is not None:
        await sio.emit(SOCKETIO_LISTENER, catchup, to=sid, namespace=SOCKETIO_DL_NAMESPACE)


@sio.on("unsubscribe_job", namespace=SOCKETIO_DL_NAMESPACE)
async def unsubscribe_job(sid, data):
    """Leave the room for a job so this client stops receiving its metrics."""
    job_id = (data or {}).get("job_id")
    if job_id:
        await sio.leave_room(sid, job_id, namespace=SOCKETIO_DL_NAMESPACE)


# ---------------------------------------------------------------------------
# Tuning-session rooms
# ---------------------------------------------------------------------------


def _load_tuning_catchup(tuning_id: str) -> dict | None:
    """Read a tuning session's current state for catch-up (sync DB access).

    Returns None if the session does not exist.  Runs in a worker thread
    because the DB layer is synchronous.
    """
    from sqlmodel import select

    from app.models.training_job import TrainingJob, TrainingStatus
    from app.models.tuning_session import TuningSession
    from app.services.training_service import make_session
    from app.services.tuning_service import resolve_trial_metric

    with make_session() as session:
        ts = session.get(TuningSession, tuning_id)
        if ts is None:
            return None

        # Gather trial summaries using consistent metric resolution.
        jobs = session.exec(
            select(TrainingJob).where(TrainingJob.tuning_session_id == tuning_id).order_by(TrainingJob.started_at)
        ).all()

        trials = []
        for job in jobs:
            metric_val = (
                resolve_trial_metric(session, job.id, ts.metric) if job.status == TrainingStatus.COMPLETED else None
            )
            trials.append(
                {
                    "job_id": job.id,
                    "status": job.status.value,
                    "hyperparams": job.hyperparams,
                    "metric_value": metric_val,
                }
            )

        return {
            "type": "tuning_catchup",
            "status": ts.status.value,
            "total_trials": ts.total_trials,
            "completed_trials": ts.completed_trials,
            "best_job_id": ts.best_job_id,
            "early_stopped": ts.early_stopped,
            "trials": trials,
        }


@sio.on("subscribe_tuning", namespace=SOCKETIO_DL_NAMESPACE)
async def subscribe_tuning(sid, data):
    """Join the room for a tuning session and replay its current state."""
    tuning_id = (data or {}).get("tuning_id")
    if not tuning_id:
        return

    await sio.enter_room(sid, f"tuning:{tuning_id}", namespace=SOCKETIO_DL_NAMESPACE)

    # Catch-up: send current session state to this late/reconnecting client.
    catchup = await asyncio.to_thread(_load_tuning_catchup, tuning_id)
    if catchup is not None:
        await sio.emit("tuning_progress", catchup, to=sid, namespace=SOCKETIO_DL_NAMESPACE)


@sio.on("unsubscribe_tuning", namespace=SOCKETIO_DL_NAMESPACE)
async def unsubscribe_tuning(sid, data):
    """Leave the room for a tuning session."""
    tuning_id = (data or {}).get("tuning_id")
    if tuning_id:
        await sio.leave_room(sid, f"tuning:{tuning_id}", namespace=SOCKETIO_DL_NAMESPACE)
