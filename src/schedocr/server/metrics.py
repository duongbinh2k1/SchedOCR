"""Prometheus metrics of a serving node: a node sink that counts what its events say, the
HTTP requests the server answered, and device memory and utilisation read from NVML when
Prometheus scrapes (``GET /metrics``).

Device memory is device-wide: WSL2 gives no per-process figure (07-environment §7.2).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Iterator, Mapping

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Info,
    disable_created_metrics,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from schedocr.core.events import Ev, Event
from schedocr.core.jobs import SHORT_JOB_PAGES
from schedocr.core.units import NS_PER_S
from schedocr.server.app import Answered
from schedocr.workflow.base import PageDocument, PageOutputs

# a `_created` series beside every counter and histogram: nothing here reads them
disable_created_metrics()  # type: ignore[no-untyped-call]

LATENCY_BUCKETS_S = (1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600)
BATCH_BUCKETS_S = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60)
ASSEMBLY_BUCKETS_S = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5)
# how long before its deadline a job ended (below 0: late by that much)
SLACK_BUCKETS_S = (-300, -120, -60, -30, -10, 0, 10, 30, 60, 120, 300)
HTTP_BUCKETS_S = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)


# HTTP methods kept as a label; any other is "other" (a label value per method sent would
# let a client add series at will)
HTTP_METHODS = frozenset({"GET", "POST", "DELETE", "HEAD", "PUT", "PATCH", "OPTIONS"})


class PrometheusSink:
    def __init__(
        self,
        workers: int,
        budget_bytes: int,
        device_index: int = 0,
        *,
        models: Iterable[str] = (),
        worker_ids: Iterable[str] = (),
        assembly_processes: int = 0,
        run: Mapping[str, str] | None = None,
    ) -> None:
        """``models`` and ``worker_ids``: the labels known up front, made at 0 (a series that
        appears with its first increment hides that increment from rate() and increase()).
        ``run``: what this server runs (run id, switches, budget), as ``schedocr_run_info``,
        so stored history tells runs apart."""
        self.registry = CollectorRegistry()
        r = self.registry
        if run:
            Info("schedocr_run", "What this server runs", registry=r).info(dict(run))
        self._lock = threading.Lock()
        self._jobs: dict[str, tuple[int, int]] = {}  # in flight -> pages, deadline - arrival
        self._held: dict[str, int] = {}  # worker -> allocator high-water mark
        self._loaded: dict[str, set[str]] = {}  # worker -> models it holds
        self.jobs = Counter("schedocr_jobs_finished", "Jobs ended", ["outcome"], registry=r)
        self.on_time = Counter("schedocr_jobs_on_time", "Jobs done by their deadline", registry=r)
        self.pages = Counter("schedocr_pages_done", "Pages done", registry=r)
        self.in_flight = Gauge(
            "schedocr_jobs_in_flight", "Jobs the node has taken (arrived), not ended", registry=r
        )
        self.latency = Histogram(
            "schedocr_job_latency_seconds", "Job latency from acceptance",
            ["size"], buckets=LATENCY_BUCKETS_S, registry=r,
        )  # fmt: skip
        self.batches = Counter("schedocr_batches", "Batches run", ["model"], registry=r)
        self.batch_items = Counter("schedocr_batch_items", "Inputs run", ["model"], registry=r)
        self.batch_time = Histogram(
            "schedocr_batch_seconds", "Batch wall time on its worker",
            ["model"], buckets=BATCH_BUCKETS_S, registry=r,
        )  # fmt: skip
        self.ooms = Counter(
            "schedocr_ooms",
            "Out of memory: batches (stage run) and model loads (stage load)",
            ["model", "stage"],
            registry=r,
        )
        self.loads = Counter("schedocr_model_loads", "Model loads", ["model"], registry=r)
        self.evictions = Counter(
            "schedocr_model_evictions", "Model evictions", ["model"], registry=r
        )
        self.loaded = Gauge(
            "schedocr_model_loaded", "1 while the worker holds the model", ["worker", "model"],
            registry=r,
        )  # fmt: skip
        self.deaths = Counter("schedocr_worker_deaths", "Worker processes lost", registry=r)
        self.restarts = Counter(
            "schedocr_worker_restarts", "Worker processes started again", registry=r
        )
        self.busy = Counter(
            "schedocr_worker_busy_seconds", "Time a worker spent running batches or loading",
            ["worker", "activity"], registry=r,
        )  # fmt: skip
        self.slack = Histogram(
            "schedocr_job_slack_seconds", "Deadline minus end of a done job (< 0: late)",
            ["size"], buckets=SLACK_BUCKETS_S, registry=r,
        )  # fmt: skip
        self.queued = Gauge(
            "schedocr_queued_tasks", "Tasks waiting for a worker", ["kind"], registry=r
        )
        self.assembling = Gauge(
            "schedocr_pages_assembling",
            "Pages handed to assembly: being assembled, or queued for a free process",
            registry=r,
        )
        self.to_assemble = Gauge(
            "schedocr_pages_to_assemble",
            "Pages held back from assembly (one assembled alone after its process died)",
            registry=r,
        )
        self.assembly_time = Histogram(
            "schedocr_assembly_seconds", "Assembly time of a page (one attempt)",
            buckets=ASSEMBLY_BUCKETS_S, registry=r,
        )  # fmt: skip
        self.requests = Counter(
            "schedocr_http_requests", "HTTP requests answered",
            ["route", "method", "status"], registry=r,
        )  # fmt: skip
        self.request_time = Histogram(
            "schedocr_http_request_seconds", "HTTP request time, to the last byte sent",
            ["route", "method"], buckets=HTTP_BUCKETS_S, registry=r,
        )  # fmt: skip
        self.held = Gauge(
            "schedocr_worker_allocator_peak_bytes", "A worker allocator's high-water mark",
            ["worker"], registry=r,
        )  # fmt: skip
        for outcome in ("done", "failed"):
            self.jobs.labels(outcome)
        for size in ("short", "long"):
            self.latency.labels(size)
            self.slack.labels(size)
        models = tuple(models)
        for model in models:
            for per_model in (self.batches, self.batch_items, self.batch_time):
                per_model.labels(model)
            for stage in ("run", "load"):
                self.ooms.labels(model, stage)
            self.loads.labels(model)
            self.evictions.labels(model)
        for worker in worker_ids:
            for activity in ("batch", "load"):
                self.busy.labels(worker, activity)
            for model in models:
                self.loaded.labels(worker, model)
        Gauge("schedocr_assembly_processes", "Processes assembling pages (CPU)", registry=r).set(
            assembly_processes
        )
        Gauge("schedocr_workers", "Worker processes", registry=r).set(workers)
        Gauge("schedocr_worker_budget_bytes", "VRAM budget per worker", registry=r).set(
            budget_bytes
        )
        r.register(_DeviceMemory(device_index))

    def scrape(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST

    # --- node sink -----------------------------------------------------------------------

    def on_event(self, event: Event) -> None:
        f = event.fields
        match event.ev:
            case Ev.JOB_ARRIVED:
                with self._lock:
                    self._jobs[f["job"]] = (f["pages"], f["deadline_ns"] - f["arrival_ns"])
                self.in_flight.inc()
            case Ev.JOB_DONE | Ev.JOB_FAILED:
                with self._lock:
                    pages, allowed_ns = self._jobs.pop(f["job"], (0, 0))
                self.in_flight.dec()
                done = event.ev is Ev.JOB_DONE
                self.jobs.labels("done" if done else "failed").inc()
                if done and f["on_time"]:
                    self.on_time.inc()
                if done:
                    size = "short" if pages <= SHORT_JOB_PAGES else "long"
                    self.latency.labels(size).observe(f["latency_ns"] / NS_PER_S)
                    self.slack.labels(size).observe((allowed_ns - f["latency_ns"]) / NS_PER_S)
            case Ev.PAGE_DONE:
                self.pages.inc()
            case Ev.BATCH_DONE:
                self.batches.labels(f["model"]).inc()
                self.batch_items.labels(f["model"]).inc(f["size"])
                self.batch_time.labels(f["model"]).observe(f["wall_ns"] / NS_PER_S)
                worker = f["worker"]
                self.busy.labels(worker, "batch").inc(f["wall_ns"] / NS_PER_S)
                with self._lock:
                    held = max(self._held.get(worker, 0), f.get("reserved_peak_bytes", 0))
                    self._held[worker] = held
                self.held.labels(worker).set(held)
            case Ev.OOM:
                self.ooms.labels(f["model"], "load" if f["size"] == 0 else "run").inc()
            case Ev.LOAD:
                self.loads.labels(f["model"]).inc()
                self.loaded.labels(f["worker"], f["model"]).set(1)
                self._loaded.setdefault(f["worker"], set()).add(f["model"])
                self.busy.labels(f["worker"], "load").inc(f["time_ns"] / NS_PER_S)
            case Ev.EVICT:
                self.evictions.labels(f["model"]).inc()
                self.loaded.labels(f["worker"], f["model"]).set(0)
                self._loaded.get(f["worker"], set()).discard(f["model"])
            case Ev.WORKER_DIED:
                self.deaths.inc()
                for model in self._loaded.pop(f["worker"], ()):
                    self.loaded.labels(f["worker"], model).set(0)
            case Ev.WORKER_RESTARTED:
                self.restarts.inc()
            case Ev.ASSEMBLY:
                self.assembly_time.observe(f["time_ns"] / NS_PER_S)
            case Ev.QUEUES:
                for kind, n in f["tasks"].items():
                    self.queued.labels(kind).set(n)
                self.assembling.set(f["assembling"])
                self.to_assemble.set(f["to_assemble"])
            case _:
                pass

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        pass

    # --- HTTP -----------------------------------------------------------------------------

    def on_request(self, answered: Answered) -> None:
        a = answered
        method = a.method if a.method in HTTP_METHODS else "other"
        self.requests.labels(a.route, method, str(a.status)).inc()
        self.request_time.labels(a.route, method).observe(a.seconds)


class _DeviceMemory(Collector):
    """Device-wide used and total memory and utilisation, read when scraped; nothing if NVML
    is missing."""

    def __init__(self, device_index: int) -> None:
        self._handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except Exception:
            self._handle = None

    def collect(self) -> Iterator[GaugeMetricFamily]:
        if self._handle is None:
            return
        info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
        yield GaugeMetricFamily(
            "schedocr_gpu_memory_used_bytes", "Device memory in use (whole GPU)", info.used
        )
        yield GaugeMetricFamily("schedocr_gpu_memory_total_bytes", "Device memory", info.total)
        try:  # not every driver reports it: then the scrape goes on without it
            rates = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
        except Exception:
            return
        yield GaugeMetricFamily(
            "schedocr_gpu_utilization_ratio",
            "Share of the last sample period a kernel ran on the GPU (whole GPU)",
            rates.gpu / 100,
        )
