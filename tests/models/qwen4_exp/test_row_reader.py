# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The native reader behind Qwen4Exp's disk-offloaded PLE tables."""

import errno
import os
import time

import numpy as np
import pytest

fs_io_C = pytest.importorskip("vllm.fs_io_C")
if not hasattr(fs_io_C, "row_reader_create"):
    pytest.skip("fs_io_C was built without the row reader", allow_module_level=True)

ROW_BYTES = 128
SHARD_ROWS = 5000
NUM_ROWS = 3 * SHARD_ROWS - 777


@pytest.fixture
def table(tmp_path):
    """A table split over three files, each starting at an odd offset."""
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 256, (NUM_ROWS, ROW_BYTES), dtype=np.uint8)
    fds, bases = [], []
    for i in range(3):
        base = 13 + i
        path = tmp_path / str(i)
        shard = rows[i * SHARD_ROWS : (i + 1) * SHARD_ROWS]
        path.write_bytes(b"x" * base + shard.tobytes())
        fds.append(os.open(path, os.O_RDONLY))
        bases.append(base)
    yield rows, fds, bases
    for fd in fds:
        os.close(fd)


def _create(table, out, *, threads=0, flags=0):
    _, fds, bases = table
    planes = [(fds, bases, ROW_BYTES, out.ctypes.data)]
    return fs_io_C.row_reader_create(planes, SHARD_ROWS, NUM_ROWS, threads, flags)


@pytest.mark.parametrize("threads", [0, 3])
def test_gathers_rows_in_id_order(table, threads):
    rows = table[0]
    out = np.zeros((9000, ROW_BYTES), np.uint8)
    reader = _create(table, out, threads=threads)
    rng = np.random.default_rng(1)
    # The second pass reads through the mapping instead of pread.
    for n in (1, 64, 9000, 9000):
        ids = rng.integers(0, NUM_ROWS, n)
        out[:] = 0
        fs_io_C.row_reader_run(reader, ids.ctypes.data, n)
        assert np.array_equal(out[:n], rows[ids])
        assert not out[n:].any()
    assert fs_io_C.row_reader_take_error(reader) == 0


def test_submitted_rows_wait_for_their_ids(table):
    rows = table[0]
    out = np.zeros((2000, ROW_BYTES), np.uint8)
    flags = np.zeros(2, np.int64)
    ids = np.full(2000, -1, np.int64)
    reader = _create(table, out, threads=3, flags=flags.ctypes.data)
    rng = np.random.default_rng(2)
    for seq in range(1, 50):
        n = 2000 if seq % 4 == 0 else 64
        fs_io_C.row_reader_submit(reader, ids.ctypes.data, n, seq)
        time.sleep(0.001)
        assert flags[1] == seq - 1
        ids[:n] = rng.integers(0, NUM_ROWS, n)
        flags[0] = seq
        deadline = time.monotonic() + 10
        while flags[1] != seq:
            assert time.monotonic() < deadline
        assert np.array_equal(out[:n], rows[ids[:n]])
    assert fs_io_C.row_reader_take_error(reader) == 0
    # A step that never runs must not leave a stream waiting at teardown.
    fs_io_C.row_reader_submit(reader, ids.ctypes.data, 64, 1000)
    del reader
    assert flags[1] == np.iinfo(np.int64).max


def test_reports_bad_ids_and_truncated_files_once(table, tmp_path):
    rows = table[0]
    out = np.ones((4, ROW_BYTES), np.uint8)
    reader = _create(table, out)
    ids = np.array([5, NUM_ROWS, -1, 7])
    fs_io_C.row_reader_run(reader, ids.ctypes.data, 4)
    assert fs_io_C.row_reader_take_error(reader) == errno.ERANGE
    assert fs_io_C.row_reader_take_error(reader) == 0
    assert np.array_equal(out[[0, 3]], rows[[5, 7]])
    assert not out[1:3].any()

    os.truncate(tmp_path / "0", 1000)
    reader = _create(table, out)
    ids = np.array([SHARD_ROWS - 1])
    fs_io_C.row_reader_run(reader, ids.ctypes.data, 1)
    assert fs_io_C.row_reader_take_error(reader) == errno.ENODATA


def test_rejects_shards_that_do_not_cover_the_table(table):
    _, fds, bases = table
    with pytest.raises(ValueError, match="do not cover"):
        fs_io_C.row_reader_create(
            [(fds[:2], bases[:2], ROW_BYTES, 0)], SHARD_ROWS, NUM_ROWS, 0, 0
        )
