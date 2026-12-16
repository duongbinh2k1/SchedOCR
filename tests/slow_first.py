"""Test plugin: the first process to import it starts 3 s late (a slow assembly process)."""

import os
import time
from pathlib import Path

_flag = Path(os.environ["SCHEDOCR_TEST_SLOW_FLAG"])
try:
    _flag.touch(exist_ok=False)
except FileExistsError:
    pass
else:
    time.sleep(3)
