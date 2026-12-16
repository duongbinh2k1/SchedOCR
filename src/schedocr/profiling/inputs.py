"""Profiling inputs: real pages, and the regions and lines the pipeline finds on them, so
every model is measured on the inputs it gets in production."""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np

from schedocr.core.commands import Evict, Load, Run, RunDone
from schedocr.core.contracts import Image
from schedocr.core.ids import JobId, PageId, TaskId
from schedocr.core.jobs import Job, Page, Task
from schedocr.core.kinds import ModelKey, TaskKind
from schedocr.worker.worker import Worker
from schedocr.workflow.base import NewTaskId, Workflow

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def page_paths(directory: Path, seed: int) -> list[Path]:
    """Every page image in ``directory``, in a random order fixed by ``seed``."""
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"no page images in {directory}")
    random.Random(seed).shuffle(paths)
    return paths


def read_page(path: Path, index: int) -> tuple[Page, Image]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read {path}")
    h, w = image.shape[:2]
    page = Page(PageId(f"p{index}"), JobId(f"j{index}"), 0, w, h)
    return page, np.asarray(image, dtype=np.uint8)


def collect_tasks(
    worker: Worker,
    workflow: Workflow,
    use: Mapping[TaskKind, ModelKey],
    paths: Sequence[Path],
    *,
    min_pages: int,
    min_per_kind: int,
    chunk: int = 10,
) -> tuple[dict[TaskKind, list[Task]], int]:
    """Every task the pages produce: the roots, and the children the root models' outputs
    create. Pages are taken ``chunk`` at a time until at least ``min_pages`` are read and
    every kind has ``min_per_kind`` tasks (rare kinds such as tables need many pages), or
    the pages run out. Returns the tasks and the number of pages read."""
    ids = itertools.count(1)

    def new_id() -> TaskId:
        return TaskId(next(ids))

    tasks: dict[TaskKind, list[Task]] = {k: [] for k in workflow.kinds}
    read = 0
    while read < len(paths) and (
        read < min_pages or min(len(v) for v in tasks.values()) < min_per_kind
    ):
        pages = [read_page(path, read + i) for i, path in enumerate(paths[read : read + chunk])]
        read += len(pages)
        _expand(worker, workflow, use, pages, tasks, new_id)
    return tasks, read


# Tasks of a kind run to find children until this many in a row give none (a leaf kind).
LEAF_AFTER = 3


def _expand(
    worker: Worker,
    workflow: Workflow,
    use: Mapping[TaskKind, ModelKey],
    pages: Sequence[tuple[Page, Image]],
    tasks: dict[TaskKind, list[Task]],
    new_id: NewTaskId,
) -> None:
    """Collect the pages' tasks level by level: run each kind's tasks to get their children,
    except kinds whose first tasks give none (leaves: running them all would only cost)."""
    frontier: list[Task] = []
    for page, image in pages:
        worker.put_page(page.page_id, image)
        frontier += workflow.start(Job.arrive(page.job_id, (page,), 0), page, new_id)
    while frontier:
        children: list[Task] = []
        for kind in sorted({t.kind for t in frontier}):
            same = [t for t in frontier if t.kind is kind]
            tasks[kind] += same
            children += _run_for_children(worker, workflow, use[kind], same, new_id)
        frontier = children


def _run_for_children(
    worker: Worker, workflow: Workflow, model: ModelKey, tasks: Sequence[Task], new_id: NewTaskId
) -> list[Task]:
    worker.handle(Load(worker.worker_id, model))
    children: list[Task] = []
    childless = 0
    for task in tasks:
        done = worker.handle(Run(worker.worker_id, model, (task,)))
        if not isinstance(done, RunDone):
            continue  # an input too large for the budget yields no children
        new = workflow.children(task, done.outputs[task.task_id], new_id)
        children += new
        childless = 0 if new else childless + 1
        if childless >= LEAF_AFTER and not children:
            break
    worker.handle(Evict(worker.worker_id, model))
    return children


def batches(tasks: Sequence[Task], sizes: Sequence[int], total: int) -> list[tuple[Task, ...]]:
    """About ``total`` batches spread over the batch sizes; for each size, batches of inputs
    of similar size taken across the size range (small to large), so the fit sees how cost
    grows with pixels as well as with the batch size."""
    per_size = max(1, total // max(1, len(sizes)))
    ordered = sorted(tasks, key=lambda t: (t.width * t.height, t.task_id))
    out: list[tuple[Task, ...]] = []
    for n in sizes:
        if n > len(ordered):
            break
        starts = {round(q * (len(ordered) - n)) for q in _quantiles(per_size)}
        out += [tuple(ordered[s : s + n]) for s in sorted(starts)]
    return out


def _quantiles(k: int) -> list[float]:
    return [0.5] if k == 1 else [i / (k - 1) for i in range(k)]
