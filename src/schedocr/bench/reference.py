"""The quality reference: PaddleOCR's own PP-StructureV3 pipeline, page by page, with the
model set of the catalog.

It runs the same pages as a replay and writes Markdown under the same names, so both are
scored the same way. Options that select models come from the catalog (model names and the
text-detection input limit); the pipeline's extra stages that SchedOCR does not schedule are
switched off. It keeps the pipeline's own precision (FP32 everywhere).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from schedocr.bench.trace import Trace
from schedocr.config.loader import Catalog
from schedocr.core.kinds import TaskKind
from schedocr.node.output import markdown_name
from schedocr.node.render import PageRef
from schedocr.runtime.paddle import paddle_env

# Stages of the full pipeline that the catalog's workflow does not have.
OFF: dict[str, Any] = {
    "use_doc_orientation_classify": False,
    "use_doc_unwarping": False,
    "use_seal_recognition": False,
    "use_chart_recognition": False,
    "use_region_detection": False,
    "use_textline_orientation": False,
}
# Every table goes through the end-to-end structure model, without cell detection.
PREDICT: dict[str, Any] = {
    "use_e2e_wired_table_rec_model": True,
    "use_e2e_wireless_table_rec_model": True,
    "use_table_orientation_classify": False,
    "use_ocr_results_with_table_cells": False,
}


@dataclass(frozen=True, slots=True)
class ReferenceOptions:
    init: dict[str, Any]
    predict: dict[str, Any]


def reference_options(catalog: Catalog, device_index: int = 0) -> ReferenceOptions:
    def option(kind: TaskKind, name: str) -> Any:
        return catalog.models[catalog.use[kind]].options.get(name)

    det = option(TaskKind.TEXT_DET, "predictor") or {}
    table = option(TaskKind.TABLE, "model_name")
    init = {
        "device": f"gpu:{device_index}",
        **OFF,
        "layout_detection_model_name": option(TaskKind.LAYOUT, "model_name"),
        "text_detection_model_name": option(TaskKind.TEXT_DET, "model_name"),
        "text_recognition_model_name": option(TaskKind.TEXT_REC, "model_name"),
        "formula_recognition_model_name": option(TaskKind.FORMULA, "model_name"),
        "wired_table_structure_recognition_model_name": table,
        "wireless_table_structure_recognition_model_name": table,
    }
    if "limit_type" in det:
        init["text_det_limit_type"] = det["limit_type"]
    if "limit_side_len" in det:
        init["text_det_limit_side_len"] = det["limit_side_len"]
    return ReferenceOptions(init, dict(PREDICT))


def run_reference(
    trace: Trace,
    pages_root: Path,
    catalog: Catalog,
    out: Path,
    model_dir: Path = Path("models"),
    device_index: int = 0,
) -> None:
    """Every distinct page of ``trace`` once, into ``out/pages/*.md`` and ``out/timing.json``."""
    pages = (p for job in trace.jobs for p in job.pages)
    refs = list(dict.fromkeys(PageRef(pages_root / p.path, p.index) for p in pages))
    if any(ref.path.suffix.lower() == ".pdf" for ref in refs):
        raise ValueError("the reference runs on page images only")
    options = reference_options(catalog, device_index)
    os.environ.update(paddle_env(None, model_dir.resolve()))
    from paddleocr import PPStructureV3

    (out / "pages").mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    pipeline = PPStructureV3(**options.init)
    init_s = time.perf_counter() - start
    timing = []
    for ref in refs:
        start = time.perf_counter()
        [result] = pipeline.predict(str(ref.path), **options.predict)
        name = markdown_name(ref)
        (out / "pages" / name).write_text(result.markdown["markdown_texts"], encoding="utf-8")
        timing.append({"page": name, "s": time.perf_counter() - start})
    record = {
        "options": {"init": options.init, "predict": options.predict},
        "init_s": init_s,
        "pages": timing,
    }
    (out / "timing.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
