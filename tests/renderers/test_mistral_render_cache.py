# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mistral render cache returns the tokens of an uncached mistral-common."""

import copy
import io
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mistral_common
import pybase64 as base64
import pytest
from mistral_common.protocol.instruct.chunk import ImageURLChunk
from mistral_common.tokens.tokenizers.image import (
    ImageConfig,
    ImageEncoder,
    SpecialImageIDs,
)
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from PIL import Image

from vllm.tokenizers import mistral_render_cache as mrc

TEKKEN = Path(mistral_common.__file__).parent / "data" / "tekken_240911.json"
WORDS = ["alpha", "naïve", "漢字", "[INST]", "</s>", "{json}", "\t", "\n\n", "  ", "é"]


def _texts(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choices(WORDS, k=rng.randint(1, 400))) for _ in range(n)]


def _tekken() -> tuple[Tekkenizer, Tekkenizer]:
    plain, cached = Tekkenizer.from_file(TEKKEN), Tekkenizer.from_file(TEKKEN)
    mrc.install_render_cache(cached, None)
    return plain, cached


def _image_encoder() -> ImageEncoder:
    return ImageEncoder(
        ImageConfig(image_patch_size=14, max_image_size=1540, spatial_merge_size=2),
        SpecialImageIDs(img=10, img_break=12, img_end=13),
    )


def _png(size: tuple[int, int]) -> ImageURLChunk:
    out = io.BytesIO()
    Image.new("RGB", size, (9, 8, 7)).save(out, "PNG")
    data = base64.b64encode(out.getvalue()).decode()
    return ImageURLChunk(image_url=f"data:image/png;base64,{data}")


def test_text_tokens_match_and_are_reused(monkeypatch):
    plain, cached = _tekken()
    texts = _texts(0, 60)
    for bos, eos in ((False, False), (True, False), (False, True)):
        want = [plain.encode(t, bos=bos, eos=eos) for t in texts]
        assert [cached.encode(t, bos=bos, eos=eos) for t in texts] == want
        assert [cached.encode(t, bos=bos, eos=eos) for t in texts] == want
    long = next(t for t in texts if len(t) >= mrc._MIN_CHARS)
    monkeypatch.setattr(Tekkenizer, "encode", None)
    assert cached.encode(long, bos=False, eos=False)


def test_callers_may_modify_the_result():
    plain, cached = _tekken()
    text = "word " * 200
    cached.encode(text, bos=False, eos=False).append(-1)
    cached.encode(text, bos=False, eos=False).append(-1)
    assert cached.encode(text, bos=False, eos=False) == plain.encode(
        text, bos=False, eos=False
    )


def test_size_stays_bounded():
    lru = mrc._TokenLRU(100)
    for i in range(50):
        lru.put(i, [i], 30)
        assert lru.cost <= 100
    assert lru.get(49) == [49] and lru.get(0) is None
    lru.put("too big", [1], 101)
    assert lru.get("too big") is None and lru.get(49) == [49]


def test_text_is_decoded_unless_only_ids_are_used():
    plain, cached = _tekken()
    tokens = plain.encode("hello there", bos=False, eos=False)
    with mrc.token_ids_only():
        assert cached.decode(tokens) == ""
        with ThreadPoolExecutor(1) as pool:  # another thread is not affected
            assert pool.submit(cached.decode, tokens).result() == "hello there"
    assert cached.decode(tokens) == "hello there"


@pytest.mark.parametrize("size", [(640, 400), (3000, 500), (1, 1)])
def test_image_tokens_match_and_pixels_stay_available(size):
    plain, cached = _image_encoder(), _image_encoder()
    mrc.install_render_cache(_tekken()[0], cached)
    chunk, want = _png(size), plain(_png(size))
    for _ in range(2):
        with mrc.token_ids_only():
            assert cached(chunk).tokens == want.tokens
    outside = cached(chunk)
    assert outside.tokens == want.tokens
    assert (outside.image == want.image).all()


def test_remote_images_are_not_cached(monkeypatch):
    cached = _image_encoder()
    mrc.install_render_cache(_tekken()[0], cached)
    calls = []
    monkeypatch.setattr(ImageEncoder, "__call__", lambda _, chunk: calls.append(chunk))
    with mrc.token_ids_only():
        for _ in range(2):
            cached(ImageURLChunk(image_url="https://example.com/a.png"))
    assert len(calls) == 2


def test_deep_copies_share_the_cache_and_serialized_ones_start_empty():
    plain, cached = _tekken()
    text = "word " * 200
    want = plain.encode(text, bos=False, eos=False)
    assert copy.deepcopy(cached._token_lru) is cached._token_lru
    rebuild, args = cached._token_lru.__reduce__()
    assert rebuild(*args).max_cost == cached._token_lru.max_cost
    assert rebuild(*args).cost == 0
    with ThreadPoolExecutor(8) as pool:
        jobs = [
            pool.submit(cached.encode, text, bos=False, eos=False) for _ in range(64)
        ]
        assert all(job.result() == want for job in jobs)
