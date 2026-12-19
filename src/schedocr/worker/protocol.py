"""Messages between the node and a worker process.

Strict request/reply: the node sends one :class:`Request` and waits for one reply (a
:class:`~schedocr.core.commands.Result`) before sending the next. Page images travel inside
the request that first needs them, and page releases ride on the next request, so a worker
holds each page image once and the channel never carries anything else.

Encoding is pickle (protocol 5; page images are copied into the message, which costs
little next to running a model on them). Both ends are this package's own processes on one
machine; never expose the socket beyond it.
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
class Ping:
    """Answered with ``Ready`` once the worker's runtime is configured: the node starts a
    run only when every worker is ready, so start-up is not charged to the first jobs."""


@dataclass(frozen=True, slots=True)
class Ready:
    pass


@dataclass(frozen=True, slots=True)
class Stop:
    """Exit; the reply is ``Stopped``. The process frees its device memory as it ends."""


@dataclass(frozen=True, slots=True)
class Stopped:
    pass


Message = Request | Ping | Stop
Reply = Result | Ready | Stopped


def encode(message: Message | Reply) -> bytes:
    return pickle.dumps(message, protocol=5)


_MESSAGE_TYPES = (Request, Ping, Stop)
_REPLY_TYPES = (*get_args(Result), Ready, Stopped)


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
