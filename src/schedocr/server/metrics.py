"""Prometheus metrics of a serving node: a node sink that counts what its events say, and
device memory read from NVML when Prometheus scrapes (``GET /metrics``).

Device memory is device-wide: WSL2 gives no per-process figure (07-environment §7.2).
"""

from __future__ import annotations

import threading
from collections.abc import Iterator

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from schedocr.core.events import Ev, Event
from schedocr.core.units import NS_PER_S
from schedocr.workflow.base import PageDocument, PageOutputs

# As the bench reports them (04-experiments §4.5): a job of at most this many pages is short.
SHORT_JOB_PAGES = 2
LATENCY_BUCKETS_S = (1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600)
BATCH_BUCKETS_S = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60)


class PrometheusSink:
    def __init__(self, workers: int, budget_bytes: int, device_index: int = 0) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self._lock = threading.Lock()
        self._pages: dict[str, int] = {}  # jobs in flight -> pages
        self._held: dict[str, int] = {}  # worker -> allocator high-water mark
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
        self.ooms = Counter("schedocr_ooms", "Batches out of memory", ["model"], registry=r)
        self.loads = Counter("schedocr_model_loads", "Model loads", ["model"], registry=r)
        self.evictions = Counter(
            "schedocr_model_evictions", "Model evictions", ["model"], registry=r
        )
        self.deaths = Counter("schedocr_worker_deaths", "Worker processes lost", registry=r)
        self.held = Gauge(
            "schedocr_worker_allocator_peak_bytes", "A worker allocator's high-water mark",
            ["worker"], registry=r,
        )  # fmt: skip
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
                    self._pages[f["job"]] = f["pages"]
                self.in_flight.inc()
            case Ev.JOB_DONE | Ev.JOB_FAILED:
                with self._lock:
                    pages = self._pages.pop(f["job"], 0)
                self.in_flight.dec()
                done = event.ev is Ev.JOB_DONE
                self.jobs.labels("done" if done else "failed").inc()
                if done and f["on_time"]:
                    self.on_time.inc()
                if done:
                    size = "short" if pages <= SHORT_JOB_PAGES else "long"
                    self.latency.labels(size).observe(f["latency_ns"] / NS_PER_S)
            case Ev.PAGE_DONE:
                self.pages.inc()
            case Ev.BATCH_DONE:
                self.batches.labels(f["model"]).inc()
                self.batch_items.labels(f["model"]).inc(f["size"])
                self.batch_time.labels(f["model"]).observe(f["wall_ns"] / NS_PER_S)
                worker = f["worker"]
                with self._lock:
                    held = max(self._held.get(worker, 0), f.get("reserved_peak_bytes", 0))
                    self._held[worker] = held
                self.held.labels(worker).set(held)
            case Ev.OOM:
                self.ooms.labels(f["model"]).inc()
            case Ev.LOAD:
                self.loads.labels(f["model"]).inc()
            case Ev.EVICT:
                self.evictions.labels(f["model"]).inc()
            case Ev.WORKER_DIED:
                self.deaths.inc()
            case _:
                pass

    def on_page(self, page: PageOutputs, doc: PageDocument) -> None:
        pass


class _DeviceMemory(Collector):
    """Device-wide used and total memory, read when scraped; nothing if NVML is missing."""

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
