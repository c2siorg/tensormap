"""Tests for metric compatibility validation on /api/v1/model/run."""

import uuid

from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine, select
from sqlmodel.pool import StaticPool

from app.database import get_db
from app.main import app
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob
from app.shared.enums import ProblemType


def test_start_training_rejects_persisted_incompatible_metric():
    """POST /api/v1/model/run rejects a persisted model with an incompatible metric before creating a job."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        model = ModelBasic(
            model_name="legacy_reg_model",
            model_type=ProblemType.REGRESSION,
            file_id=uuid.uuid4(),
            epochs=5,
            training_split=0.8,
            batch_size=32,
            optimizer="adam",
            metric="accuracy",  # Incompatible with regression
            loss="mse",
        )
        session.add(model)
        session.commit()

    def override_get_db():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        resp = client.post("/api/v1/model/run", json={"model_name": "legacy_reg_model"})
        assert resp.status_code == 400
        assert "cannot be used for regression" in resp.json()["message"]

        with Session(engine) as session:
            jobs = session.exec(select(TrainingJob)).all()
            assert jobs == []
    finally:
        app.dependency_overrides.clear()
