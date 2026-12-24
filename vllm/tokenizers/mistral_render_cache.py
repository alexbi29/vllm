# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse a chat prompt's repeated work across requests in mistral-common.

Agents resend the whole conversation every turn, and mistral-common encodes each
message's text with its own `Tekkenizer.encode` call and each image with its own
`ImageEncoder` call. Both are pure functions of their input, so remembering their
results changes no token.

While `token_ids_only()` is active, the caller reads nothing but the token ids:
images then come back without pixels, and the prompt is not decoded to text.
"""

import hashlib
import os
import threading
from array import array
from collections import OrderedDict
from collections.abc import Generator, Hashable
from contextlib import contextmanager
from typing import Any

import numpy as np
from mistral_common.protocol.instruct.chunk import ImageURLChunk
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.image import ImageEncoder, ImageEncoding
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

# Shared with the HF renderers' token chunk cache; 0 turns this off as well.
_MAX_CHARS = int(os.getenv("VLLM_TOKEN_CHUNK_CACHE_MAX_CHARS", str(32 * 2**20)))
# Shorter texts cost less to encode than to look up.
_MIN_CHARS = 256
_MAX_IMAGES = 4096

_state = threading.local()


@contextmanager
def token_ids_only() -> Generator[None]:
    """The code inside, on this thread, uses only the token ids of the prompt."""
    previous = getattr(_state, "active", False)
    _state.active = True
    try:
        yield
    finally:
        _state.active = previous


def _active() -> bool:
    return getattr(_state, "active", False)


class _TokenLRU:
    """Token ids by key, least recently used first out, bounded by total cost."""

    def __init__(self, max_cost: int) -> None:
        self.max_cost = max_cost
        self.cost = 0
        self._entries: OrderedDict[Hashable, tuple[array, int]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> list[int] | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
        # A new list every time: mistral-common extends some of them in place.
        return entry[0].tolist()

    def put(self, key: Hashable, tokens: list[int], cost: int) -> None:
        if cost > self.max_cost:
            return
        value = array("i", tokens)
        with self._lock:
            if key in self._entries:
                return
            self._entries[key] = (value, cost)
            self.cost += cost
            while self.cost > self.max_cost:
                _, (_, dropped) = self._entries.popitem(last=False)
                self.cost -= dropped

    # Tokenizers are copied for thread pools and pickled to other processes: a
    # copy shares the cache, and an unpickled one starts empty.
    def __deepcopy__(self, memo: dict[int, Any]) -> "_TokenLRU":
        return self

    def __reduce__(self) -> tuple[type["_TokenLRU"], tuple[int]]:
        return _TokenLRU, (self.max_cost,)


class CachingTekkenizer(Tekkenizer):
    _token_lru: _TokenLRU

    def encode(self, s: str, bos: bool, eos: bool) -> list[int]:
        if len(s) < _MIN_CHARS:
            return super().encode(s, bos=bos, eos=eos)
        key = (s, bos, eos)
        tokens = self._token_lru.get(key)
        if tokens is None:
            tokens = super().encode(s, bos=bos, eos=eos)
            self._token_lru.put(key, tokens, len(s))
        return tokens

    def decode(
        self,
        tokens: list[int],
        special_token_policy: SpecialTokenPolicy = SpecialTokenPolicy.IGNORE,
    ) -> str:
        if _active():
            return ""
        return super().decode(tokens, special_token_policy=special_token_policy)


class CachingImageEncoder(ImageEncoder):
    _token_lru: _TokenLRU

    def __call__(self, content: Any) -> ImageEncoding:
        # Only data URLs name their own content; a remote image can change.
        if not (
            _active()
            and isinstance(content, ImageURLChunk)
            and (url := content.get_url()).startswith("data:")
        ):
            return super().__call__(content)
        key = hashlib.sha256(url.encode()).digest()
        tokens = self._token_lru.get(key)
        if tokens is None:
            tokens = super().__call__(content).tokens
            self._token_lru.put(key, tokens, 1)
        return ImageEncoding(tokens=tokens, image=np.empty((3, 0, 0), np.float32))


def install_render_cache(tokenizer: Any, image_encoder: Any) -> None:
    """Make mistral-common's `tokenizer` and `image_encoder` cache in place.

    Subclasses, SentencePiece tokenizers and already caching ones are left alone.
    """
    if _MAX_CHARS <= 0 or type(tokenizer) is not Tekkenizer:
        return
    tokenizer._token_lru = _TokenLRU(_MAX_CHARS)
    tokenizer.__class__ = CachingTekkenizer
    if type(image_encoder) is ImageEncoder:
        image_encoder._token_lru = _TokenLRU(_MAX_IMAGES)
        image_encoder.__class__ = CachingImageEncoder
