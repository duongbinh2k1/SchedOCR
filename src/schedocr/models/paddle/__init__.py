"""PaddleOCR single-model adapters. Importing this package registers them; it does not
import Paddle (that happens in ``load``, after the runtime applied the budget)."""

from schedocr.models.paddle import adapters as adapters
