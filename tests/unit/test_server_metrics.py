"""The metrics of a server, and who reads them."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from schedocr.core.events import Ev, Event
from schedocr.core.units import NS_PER_S
from schedocr.server import app
from schedocr.server.app import Answered
from schedocr.server.metrics import PrometheusSink, _DeviceMemory

ROOT = Path(__file__).parents[2]
WEB = Path(app.__file__).parent / "web"
GPU = ("memory_used_bytes", "memory_total_bytes", "utilization_ratio")


def test_prometheus_counts_what_the_events_say() -> None:
    fresh = PrometheusSink(
        workers=1, budget_bytes=1, device_index=99, models=["layout/m"], worker_ids=["w0"],
        run={"run": "P_4g_r1", "workers": "1"},
    )  # fmt: skip
    text = fresh.scrape()[0].decode()
    for line in [  # there before anything happened
        'schedocr_run_info{run="P_4g_r1",workers="1"} 1.0',
        'schedocr_jobs_finished_total{outcome="done"} 0.0',
        'schedocr_ooms_total{model="layout/m",stage="run"} 0.0',
        'schedocr_ooms_total{model="layout/m",stage="load"} 0.0',
        'schedocr_model_loads_total{model="layout/m"} 0.0',
        'schedocr_worker_busy_seconds_total{activity="batch",worker="w0"} 0.0',
    ]:
        assert line in text, line

    sink = PrometheusSink(workers=2, budget_bytes=4 << 30, device_index=99)  # no such GPU
    events: list[tuple[Ev, dict[str, object]]] = [
        (Ev.JOB_ARRIVED, {"job": "a", "pages": 1, "arrival_ns": 0, "deadline_ns": 15 * NS_PER_S}),
        (Ev.JOB_ARRIVED, {"job": "b", "pages": 30, "arrival_ns": 0, "deadline_ns": NS_PER_S}),
        (Ev.LOAD, {"worker": "w0", "model": "layout/m", "time_ns": 2 * NS_PER_S}),
        (Ev.ASSEMBLY, {"page": "a-p0", "attempt": 1, "time_ns": NS_PER_S // 10}),
        (Ev.QUEUES, {"tasks": {"layout": 4, "text_rec": 0}, "assembling": 1, "to_assemble": 2}),
        (Ev.WORKER_RESTARTED, {"worker": "w0"}),
        (
            Ev.BATCH_DONE,
            {
                "worker": "w0",
                "model": "layout/m",
                "size": 3,
                "wall_ns": NS_PER_S,
                "reserved_peak_bytes": 5,
            },
        ),
        (Ev.OOM, {"worker": "w0", "model": "layout/m", "size": 3}),
        (Ev.OOM, {"worker": "w0", "model": "layout/m", "size": 0}),
        (Ev.OOM, {"worker": "w0", "model": "layout/m", "size": 0}),
        (Ev.JOB_DONE, {"job": "a", "latency_ns": 3 * NS_PER_S, "on_time": True}),
        (Ev.JOB_FAILED, {"job": "b", "latency_ns": NS_PER_S, "reason": "x"}),
    ]
    for ev, fields in events:
        sink.on_event(Event(ev, 0, fields))
    text = sink.scrape()[0].decode()
    for line in [
        'schedocr_jobs_finished_total{outcome="done"} 1.0',
        'schedocr_jobs_finished_total{outcome="failed"} 1.0',
        "schedocr_jobs_on_time_total 1.0",
        "schedocr_jobs_in_flight 0.0",
        'schedocr_job_latency_seconds_count{size="short"} 1.0',
        'schedocr_batch_items_total{model="layout/m"} 3.0',
        'schedocr_ooms_total{model="layout/m",stage="run"} 1.0',
        'schedocr_ooms_total{model="layout/m",stage="load"} 2.0',
        'schedocr_worker_allocator_peak_bytes{worker="w0"} 5.0',
        "schedocr_workers 2.0",
        'schedocr_worker_busy_seconds_total{activity="batch",worker="w0"} 1.0',
        'schedocr_worker_busy_seconds_total{activity="load",worker="w0"} 2.0',
        'schedocr_job_slack_seconds_bucket{le="10.0",size="short"} 0.0',  # 15 - 3 = 12 s
        'schedocr_job_slack_seconds_bucket{le="30.0",size="short"} 1.0',
        'schedocr_queued_tasks{kind="layout"} 4.0',
        "schedocr_pages_assembling 1.0",
        "schedocr_pages_to_assemble 2.0",
        "schedocr_assembly_seconds_count 1.0",
        "schedocr_worker_restarts_total 1.0",
        'schedocr_job_latency_seconds_count{size="long"} 0.0',  # there before any long job
    ]:
        assert line in text, line


def test_prometheus_tells_which_models_a_worker_holds() -> None:
    sink = PrometheusSink(2, 1, device_index=99, models=iter(["a", "b"]), worker_ids=["w0", "w1"])

    def held() -> list[str]:
        return re.findall(r"schedocr_model_loaded(\{.*\}) 1\.0", sink.scrape()[0].decode())

    assert len(re.findall(r"schedocr_model_loaded\{", sink.scrape()[0].decode())) == 4
    for worker, model in (("w0", "a"), ("w0", "b"), ("w1", "a")):
        sink.on_event(Event(Ev.LOAD, 0, {"worker": worker, "model": model, "time_ns": 1}))
    sink.on_event(Event(Ev.EVICT, 0, {"worker": "w0", "model": "a", "time_ns": 1}))
    assert held() == ['{model="b",worker="w0"}', '{model="a",worker="w1"}']
    sink.on_event(Event(Ev.WORKER_DIED, 0, {"worker": "w0", "reason": "x"}))
    assert held() == ['{model="a",worker="w1"}']


def test_requests_are_counted_by_route_method_and_status() -> None:
    metrics = PrometheusSink(workers=1, budget_bytes=1, device_index=99)
    metrics.on_request(Answered("/metrics", "GET", "/metrics", 200, 0.002))
    metrics.on_request(Answered("/jobs", "BREW", "/jobs", 405, 0.001))
    text = metrics.scrape()[0].decode()
    assert 'schedocr_http_requests_total{method="GET",route="/metrics",status="200"} 1.0' in text
    assert 'schedocr_http_requests_total{method="other",route="/jobs",status="405"} 1.0' in text
    assert "_created" not in text  # no series beside each counter that nothing reads


def test_device_memory_and_utilisation_come_from_nvml_when_scraped() -> None:
    nvml = SimpleNamespace(
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=3, total=16),
        nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=37),
    )
    device = _DeviceMemory(99)  # no such GPU: then given a fake one
    device._nvml, device._handle = nvml, object()
    got = {f.name: f.samples[0].value for f in device.collect()}
    assert got == {
        "schedocr_gpu_memory_used_bytes": 3,
        "schedocr_gpu_memory_total_bytes": 16,
        "schedocr_gpu_utilization_ratio": 0.37,
    }


def test_a_gpu_without_utilisation_still_gives_its_memory() -> None:
    def unsupported(handle: object) -> object:
        raise RuntimeError("not supported")

    nvml = SimpleNamespace(
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=3, total=16),
        nvmlDeviceGetUtilizationRates=unsupported,
    )
    device = _DeviceMemory(99)
    device._nvml, device._handle = nvml, object()
    names = [f.name for f in device.collect()]
    assert names == ["schedocr_gpu_memory_used_bytes", "schedocr_gpu_memory_total_bytes"]


def test_the_page_and_the_dashboards_ask_for_metrics_that_exist() -> None:
    sink = PrometheusSink(1, 1, device_index=99, run={"run": "r"})
    suffixes = {
        "counter": ["_total"],
        "histogram": ["_bucket", "_count", "_sum"],
        "info": ["_info"],
    }
    exist = {
        f"{family.name}{suffix}"
        for family in sink.registry.collect()
        for suffix in suffixes.get(family.type, [""])
    } | {f"schedocr_gpu_{what}" for what in GPU}  # from NVML, where there is a GPU
    asked: dict[str, set[str]] = {}
    for path in [WEB / "engine.js", *(ROOT / "deploy").rglob("*.*")]:
        if path.suffix in (".js", ".json", ".yml", ".yaml"):
            for name in re.findall(r"\bschedocr_[a-z_]+", path.read_text()):
                asked.setdefault(name, set()).add(path.name)
    assert len({file for files in asked.values() for file in files}) >= 3  # page, board, alerts
    assert {name: files for name, files in asked.items() if name not in exist} == {}
