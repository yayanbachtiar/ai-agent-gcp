"""Offline tests for RQ job queue payloads and producer."""

from agent.queue import OpsJobPayload, enqueue_ops_job
from agent.redis_store import RedisStateStore
from config import Settings


class _FakeRedis:
    def __init__(self):
        self.kv = {}

    def set(self, k, v, nx=False, ex=None):
        if nx and k in self.kv:
            return False
        self.kv[k] = v
        return True

    def get(self, k):
        return self.kv.get(k)


class _FakeQueue:
    def __init__(self):
        self.enqueued = []

    def enqueue(self, func_path, arg, **kwargs):
        self.enqueued.append((func_path, arg, kwargs))


def test_ops_job_payload_round_trip():
    payload = OpsJobPayload(
        job_id="job-123",
        event_id="slack:Ev1",
        platform="slack",
        channel_id="C1",
        thread_ts="1700.1",
        user_id="U1",
        text="Cek juga user ID 42",
        intent="incident_investigation",
        lang="id",
        service_hint="pos-api",
        order_id="ORD-7",
        session_id="slack:C1:1700.1",
        is_followup=True,
        prior_context="Turn 1 summary",
    )
    restored = OpsJobPayload.from_dict(payload.to_dict())
    assert restored.job_id == "job-123"
    assert restored.session_id == "slack:C1:1700.1"
    assert restored.is_followup is True
    assert restored.prior_context == "Turn 1 summary"
    assert restored.service_hint == "pos-api"
    assert restored.order_id == "ORD-7"


def test_enqueue_ops_job_records_status_and_enqueues():
    fake_redis = _FakeRedis()
    state = RedisStateStore(client=fake_redis)
    queue = _FakeQueue()
    settings = Settings(redis_queue_name="ops_crew", crew_job_timeout_seconds=180)
    payload = OpsJobPayload(
        job_id="job-abc",
        event_id="tg:55",
        platform="telegram",
        channel_id="999",
        thread_ts="10",
        user_id="999",
        text="/investigate 500 error",
        intent="incident_investigation",
        session_id="telegram:999:10",
    )

    res = enqueue_ops_job(payload, settings, queue=queue, state_store=state)
    assert res["status"] == "queued"
    assert res["queue"] == "ops_crew"
    assert len(queue.enqueued) == 1
    func_path, job_dict, kwargs = queue.enqueued[0]
    assert func_path == "worker.process_ops_job"
    assert job_dict["job_id"] == "job-abc"
    assert kwargs["job_timeout"] == 180
    assert state.get_job_status("job-abc")["status"] == "queued"
