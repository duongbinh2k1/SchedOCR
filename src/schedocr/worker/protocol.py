"""Messages between the node and a worker process.

Strict request/reply: the node sends one :class:`Request` and waits for one reply (a
:class:`~schedocr.core.commands.Result`) before sending the next. Page images travel inside
the request that first needs them, and page releases ride on the next request, so a worker
holds each page image once and the channel never carries anything else.

Encoding is pickle (protocol 5, which ships numpy arrays without copying through Python
objects). Both ends are this package's own processes on one machine; never expose the
socket beyond it.
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import get_args

from schedocr.core.commands import Command, Result
from schedocr.core.contracts import Image
from schedocr.core.ids import PageId


@dataclass(frozen=True, slots=True)
class Request:
    command: Command
    put: Mapping[PageId, Image] = field(default_factory=dict)
    drop: tuple[PageId, ...] = ()


@dataclass(frozen=True, slots=True)
class Stop:
    """Unload everything and exit; the reply is ``Stopped``."""


@dataclass(frozen=True, slots=True)
class Stopped:
    pass


Message = Request | Stop
Reply = Result | Stopped


def encode(message: Message | Reply) -> bytes:
    return pickle.dumps(message, protocol=5)


_MESSAGE_TYPES = (Request, Stop)
_REPLY_TYPES = (*get_args(Result), Stopped)


def decode_message(data: bytes) -> Message:
    message = pickle.loads(data)
    if not isinstance(message, _MESSAGE_TYPES):
        raise TypeError(f"not a worker message: {type(message).__name__}")
    return message


def decode_reply(data: bytes) -> Reply:
    reply = pickle.loads(data)
    if not isinstance(reply, _REPLY_TYPES):
        raise TypeError(f"not a worker reply: {type(reply).__name__}")
    return reply  # type: ignore[no-any-return]
