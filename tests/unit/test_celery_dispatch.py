"""Celery retry scheduling leaves terminal state ownership to PostgreSQL."""
import uuid
from unittest.mock import Mock

import pytest
from celery.exceptions import Retry

from app.workers import ingestion_worker as worker


@pytest.mark.parametrize(
    "state,attempt,request_retries,delay",
    [("failed", 1, 0, 11), ("failed", 3, 0, 41), ("unavailable", 1, 2, 11),
     ("failed", 3, 3, None), ("exhausted", 4, 0, None)],
)
def test_worker_respects_celery_and_database_attempt_budgets(
    monkeypatch, state, attempt, request_retries, delay,
):
    def finish(work):
        work.close()
        return state, attempt, {}

    monkeypatch.setattr(worker, "run_in_worker_loop", finish)
    task = worker.process_durable_event_task
    retry = Mock(side_effect=Retry)
    monkeypatch.setattr(task, "retry", retry)
    task.push_request(retries=request_retries)
    try:
        with pytest.raises(Retry if delay else RuntimeError):
            task.run(str(uuid.uuid4()))
    finally:
        task.pop_request()
    if delay:
        retry.assert_called_once_with(countdown=delay)
    else:
        retry.assert_not_called()


def test_publication_contains_only_the_job_id(monkeypatch):
    publish = Mock(side_effect=ConnectionError)
    monkeypatch.setattr(worker.process_durable_event_task, "apply_async", publish)
    event_id = uuid.uuid4()
    assert not worker.publish_inbound(event_id)
    publish.assert_called_once_with(args=[str(event_id)], retry=False)
