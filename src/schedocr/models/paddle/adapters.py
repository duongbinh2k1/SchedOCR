"""PaddleOCR single-model adapters, one per task kind.

Pre- and post-processing are PaddleOCR's own, so outputs match the reference pipeline; the
adapter only converts a prediction to the kind's contract. Catalog options::

    model_name: PP-OCRv5_server_rec     # PaddleOCR model name (weights in the runtime's cache)
    max_batch: 32
    predictor: {...}                    # passed to the PaddleOCR model constructor
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import yaml

from schedocr.core.contracts import (
    Box,
    FormulaOutput,
    LayoutOutput,
    Polygon,
    Region,
    TableOutput,
    TaskInput,
    TaskOutput,
    TextDetOutput,
    TextLine,
    TextRecOutput,
)
from schedocr.core.errors import OutOfMemory
from schedocr.core.kinds import TaskKind
from schedocr.core.spec import AdapterSpec, InputResize
from schedocr.models.base import adapters
from schedocr.runtime.base import Runtime
from schedocr.runtime.paddle import PaddleRuntime

Prediction = Mapping[str, Any]

# PaddleX 3.7.2 ``OCRReisizeNormImg.max_imgW``: recognition never widens a line past this.
REC_MAX_WIDTH = 3200
# Text detection's default cap on the longer side when it only enlarges small pages.
DET_MAX_SIDE = 4000


class PaddleOcrAdapter:
    """Shared behaviour; subclasses name the PaddleOCR class and convert predictions."""

    kind: TaskKind
    model_class: ClassVar[str]
    autoregressive: ClassVar[bool] = False
    # False when pre-processing keeps each input's aspect ratio and then stacks the batch,
    # so inputs of different sizes cannot share one forward pass
    batchable: ClassVar[bool] = True
    warmup_hw: ClassVar[tuple[int, int]]
    runtime: str = "paddle"

    def __init__(self, options: Mapping[str, Any]) -> None:
        self.model_name = str(options["model_name"])
        self._max_batch = int(options.get("max_batch", 1))
        self._predictor_options = dict(options.get("predictor", {}))
        self._model: Any = None
        self._spec: AdapterSpec | None = None

    @property
    def spec(self) -> AdapterSpec:
        if self._spec is None:
            raise RuntimeError(f"{self.model_name}: the spec is known once the model is loaded")
        return self._spec

    def load(self, runtime: Runtime) -> None:
        if not isinstance(runtime, PaddleRuntime):
            raise TypeError(f"{type(self).__name__} needs the paddle runtime")
        if self._model is not None:
            raise RuntimeError(f"{self.model_name} is already loaded")
        import paddleocr  # only after the runtime applied the budget

        cls = getattr(paddleocr, self.model_class)
        try:
            self._model = cls(
                model_name=self.model_name, device=runtime.device, **self._predictor_options
            )
            config = _inference_config(runtime.model_dir / "official_models" / self.model_name)
            self._spec = AdapterSpec(self._max_batch, self.resize(config), self.autoregressive)
            h, w = self.warmup_hw
            self._predict([np.full((h, w, 3), 255, dtype=np.uint8)])
        except (MemoryError, OutOfMemory) as e:  # the contract: nothing stays loaded
            self.unload()
            if isinstance(e, OutOfMemory):
                raise
            raise OutOfMemory(f"{self.model_name}: loading") from e

    def unload(self) -> None:
        if self._model is not None:
            self._model.close()
            self._model = None  # the runtime's release() must see it gone

    def run(self, inputs: Sequence[TaskInput]) -> list[TaskOutput]:
        images = [i.image for i in inputs]
        if not self.batchable:
            return [out for image in images for out in self._predict([image])]
        return self._predict(images)

    def resize(self, config: Mapping[str, Any]) -> InputResize:
        """How the model resizes inputs, from the options and its ``inference.yml``."""
        return InputResize()

    def convert(self, pred: Prediction) -> TaskOutput:
        raise NotImplementedError

    def _predict(self, images: list[Any]) -> list[TaskOutput]:
        if self._model is None:
            raise RuntimeError(f"{self.model_name} is not loaded")
        if not images:
            return []
        try:
            predictions = self._model.predict(images, batch_size=len(images))
            return [self.convert(p) for p in predictions]
        except MemoryError as e:  # what Paddle's allocator limit raises
            raise OutOfMemory(f"{self.model_name}: batch of {len(images)}") from e


@adapters.register("paddle-layout")
class LayoutAdapter(PaddleOcrAdapter):
    kind = TaskKind.LAYOUT
    model_class = "LayoutDetection"
    warmup_hw = (1024, 768)

    def convert(self, pred: Prediction) -> LayoutOutput:
        return LayoutOutput(
            tuple(
                Region(_box(b["coordinate"]), str(b["label"]), float(b["score"]))
                for b in pred["boxes"]
            )
        )


@adapters.register("paddle-text-det")
class TextDetAdapter(PaddleOcrAdapter):
    kind = TaskKind.TEXT_DET
    model_class = "TextDetection"
    batchable = False
    warmup_hw = (1024, 768)

    def resize(self, config: Mapping[str, Any]) -> InputResize:
        # limit_type "max" scales the longer side down to limit_side_len; "min" only enlarges
        # small pages and caps the longer side at max_side_limit
        opts = self._predictor_options
        if opts.get("limit_type") == "max":
            return InputResize(max_side=int(opts["limit_side_len"]))
        return InputResize(max_side=int(opts.get("max_side_limit", DET_MAX_SIDE)))

    def convert(self, pred: Prediction) -> TextDetOutput:
        return TextDetOutput(
            tuple(
                TextLine(polygon(poly), float(score))
                for poly, score in zip(pred["dt_polys"], pred["dt_scores"], strict=True)
            )
        )


@adapters.register("paddle-text-rec")
class TextRecAdapter(PaddleOcrAdapter):
    kind = TaskKind.TEXT_REC
    model_class = "TextRecognition"
    warmup_hw = (48, 320)

    def resize(self, config: Mapping[str, Any]) -> InputResize:
        ops = config["PreProcess"]["transform_ops"]
        [shape] = [op["RecResizeImg"]["image_shape"] for op in ops if "RecResizeImg" in op]
        _, height, width = (int(v) for v in shape)
        return InputResize(height=height, min_width=width, max_width=REC_MAX_WIDTH)

    def convert(self, pred: Prediction) -> TextRecOutput:
        return TextRecOutput(str(pred["rec_text"]), float(pred["rec_score"]))


@adapters.register("paddle-table")
class TableAdapter(PaddleOcrAdapter):
    kind = TaskKind.TABLE
    model_class = "TableStructureRecognition"
    autoregressive = True
    warmup_hw = (512, 512)

    def convert(self, pred: Prediction) -> TableOutput:
        structure = tuple(str(t) for t in pred["structure"])
        cells = tuple(polygon(c) for c in pred["bbox"])
        return TableOutput(structure, cells, output_tokens=len(structure))


@adapters.register("paddle-formula")
class FormulaAdapter(PaddleOcrAdapter):
    kind = TaskKind.FORMULA
    model_class = "FormulaRecognition"
    autoregressive = True
    warmup_hw = (128, 512)

    def convert(self, pred: Prediction) -> FormulaOutput:
        latex = str(pred["rec_formula"])
        return FormulaOutput(latex, output_tokens=len(latex))  # decoding steps ~ characters


def polygon(values: Any) -> Polygon:
    """Integer points from 4 points, 8 flat coordinates or an axis-aligned box (4 values)."""
    flat = [round(float(v)) for v in np.asarray(values, dtype=np.float64).ravel()]
    if len(flat) == 4:
        x0, y0, x1, y1 = flat
        return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    if len(flat) % 2 or len(flat) < 6:
        raise ValueError(f"expected a polygon, got {len(flat)} coordinates")
    return tuple(zip(flat[0::2], flat[1::2], strict=True))


def _box(values: Any) -> Box:
    """Truncated, not rounded: PaddleX crops regions at ``int(coordinate)``, and a table's
    structure can change with a one-pixel shift of its crop."""
    x0, y0, x1, y1 = (int(float(v)) for v in values)
    return x0, y0, x1, y1


def _inference_config(model_dir: Path) -> Mapping[str, Any]:
    path = model_dir / "inference.yml"
    if not path.exists():
        return {}
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return config if isinstance(config, Mapping) else {}
