"""Messages between the node and a worker process, in strict request/reply order. They are
pickled: never expose the socket beyond this machine."""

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
    put: Mapping[PageId, Image] = field(default_factory=dict)  # pages the worker does not hold
    drop: tuple[PageId, ...] = ()  # pages it can release


@dataclass(frozen=True, slots=True)
class Ping:
    """Answered with ``Ready`` once the worker has started and warmed up."""


@dataclass(frozen=True, slots=True)
class Ready:
    pass


@dataclass(frozen=True, slots=True)
class Stop:
    """Exit, without a reply."""


Message = Request | Ping | Stop
Reply = Result | Ready


def encode(message: Message | Reply) -> bytes:
    return pickle.dumps(message, protocol=5)


_MESSAGE_TYPES = (Request, Ping, Stop)
_REPLY_TYPES = (*get_args(Result), Ready)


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
