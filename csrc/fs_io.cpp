// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <Python.h>

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
  #include <sys/prctl.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(O_DIRECT)
constexpr int kODirectFlag = O_DIRECT;
#else
constexpr int kODirectFlag = 0;
#endif

extern "C" {

namespace {

// Returns 0 on success, or the std::error_code's POSIX-compatible value on
// failure, mirroring the errno convention used by the syscalls below.
inline int ensure_parent_dirs(const std::string& path) {
  const auto parent = std::filesystem::path(path).parent_path();
  if (parent.empty()) {
    return 0;
  }
  std::error_code ec;
  std::filesystem::create_directories(parent, ec);
  return ec ? ec.value() : 0;
}

// Returned by _store_block when dest_path already exists and nothing is
// written.
constexpr int kAlreadyPresent = -1;

// Returned by _store_block when write(2) stored only part of a block. It is
// not an errno: a short write sets none, so there is no real one to report.
constexpr int kShortWrite = -2;

// Core single-block store: src/size are raw pointer + byte count. Returns 0
// on success, kAlreadyPresent if dest_path exists, kShortWrite on a short
// write, or the errno of the failing step on failure -- captured before any
// subsequent cleanup call can overwrite it. On failure, the temp file is
// removed.
inline int _store_block(const char* tmp_path, const char* dest_path,
                        const char* src, size_t size, bool use_o_direct) {
  if (access(dest_path, F_OK) == 0) {
    return kAlreadyPresent;
  }

  if (const int err = ensure_parent_dirs(dest_path); err != 0) {
    return err;
  }

  const int o_direct_flag = use_o_direct ? kODirectFlag : 0;
  const int fd = open(
      tmp_path, O_CREAT | O_EXCL | O_WRONLY | O_TRUNC | o_direct_flag, 0644);
  if (fd < 0) {
    return errno;
  }

  const ssize_t written = write(fd, src, size);
  if (written < 0 || static_cast<size_t>(written) != size) {
    const int err = written < 0 ? errno : kShortWrite;
    close(fd);  // Best-effort cleanup; the real error is already captured.
    unlink(tmp_path);
    return err;
  }

  if (close(fd) != 0) {
    const int err = errno;
    unlink(tmp_path);
    return err;
  }

  if (rename(tmp_path, dest_path) != 0) {
    const int err = errno;
    unlink(tmp_path);
    // Another writer published this block after the access() above; some
    // shared filesystems fail rename(2) with EEXIST instead of replacing.
    // File names are content hashes, so the file already in place holds this
    // block and the store is done. The bytes were written, so for bandwidth
    // accounting the block still counts as transferred.
    return err == EEXIST ? 0 : err;
  }

  return 0;
}

// Core single-block load: dst/size are raw pointer + byte count. Returns 0
// on success, or the errno of the failing step on failure. Removes the source
// file ONLY on a provable short read (the read completed but returned fewer
// bytes than requested): stores are atomic, so a too-short file is genuine
// corruption. Open failures and read errors (bytes_read < 0) are
// transient/ambiguous and leave the file untouched; a close failure after a
// full read is harmless and does not fail the load.
inline int _load_block(const char* source_path, char* dst, size_t size,
                       bool use_o_direct) {
  const int o_direct_flag = use_o_direct ? kODirectFlag : 0;
  const int fd = open(source_path, O_RDONLY | o_direct_flag, 0);
  if (fd < 0) {
    return errno;
  }

  const ssize_t bytes_read = read(fd, dst, size);
  if (bytes_read < 0) {
    // Transient read error: leave the file untouched.
    const int err = errno;
    close(fd);
    return err;
  }
  if (static_cast<size_t>(bytes_read) < size) {
    // Provable short read: the block is genuinely corrupt, so remove it.
    close(fd);
    unlink(source_path);
    return EIO;
  }

  // A close error after a successful full read is harmless: the data is
  // already in the destination buffer, so the load succeeds.
  close(fd);
  return 0;
}

inline void _batch_lookup(const std::vector<const char*>& paths,
                          std::vector<int>& exists_flags) {
  for (size_t i = 0; i < paths.size(); i++) {
    exists_flags[i] = (access(paths[i], F_OK) == 0) ? 1 : 0;
  }
}

// Helper: extract a list[str] of length n into a vector<const char*>.
// Returns false and sets a Python exception on error.
inline bool extract_str_list(PyObject* list, Py_ssize_t n,
                             std::vector<const char*>& out) {
  for (Py_ssize_t i = 0; i < n; i++) {
    out[i] = PyUnicode_AsUTF8AndSize(PyList_GetItem(list, i), nullptr);
    if (out[i] == nullptr) {
      return false;
    }
  }
  return true;
}

// Helper: extract a Py_buffer per element of a list[bytes-like] of length n.
// On success, `out` holds n acquired buffers (caller must PyBuffer_Release
// each). On failure, any buffers already acquired are released before
// returning false, and a Python exception is set.
inline bool extract_buffer_list(PyObject* list, Py_ssize_t n, int flags,
                                std::vector<Py_buffer>& out) {
  for (Py_ssize_t i = 0; i < n; i++) {
    if (PyObject_GetBuffer(PyList_GetItem(list, i), &out[i], flags) != 0) {
      for (Py_ssize_t j = 0; j < i; j++) {
        PyBuffer_Release(&out[j]);
      }
      return false;
    }
  }
  return true;
}

inline void release_buffer_list(std::vector<Py_buffer>& buffers) {
  for (auto& buf : buffers) {
    PyBuffer_Release(&buf);
  }
}

}  // namespace

/// @brief Check file existence for a batch of paths.
/// @param paths list[str] – absolute paths to check.
/// @return list[bool] – True if the corresponding path exists, False otherwise.
/// @note Releases the GIL for the entire batch. File existence via access(2).
static PyObject* batch_lookup(PyObject* /*self*/, PyObject* args) {
  PyObject* path_list;
  if (!PyArg_ParseTuple(args, "O!", &PyList_Type, &path_list)) {
    return nullptr;
  }

  const Py_ssize_t n = PyList_Size(path_list);
  std::vector<const char*> paths(n);
  for (Py_ssize_t i = 0; i < n; i++) {
    paths[i] = PyUnicode_AsUTF8AndSize(PyList_GetItem(path_list, i), nullptr);
    if (paths[i] == nullptr) {
      return nullptr;
    }
  }

  std::vector<int> exists_flags(n);
  {
    Py_BEGIN_ALLOW_THREADS _batch_lookup(paths, exists_flags);
    Py_END_ALLOW_THREADS
  }

  PyObject* result = PyList_New(n);
  if (result == nullptr) {
    return nullptr;
  }
  for (Py_ssize_t i = 0; i < n; i++) {
    PyList_SetItem(result, i, PyBool_FromLong(exists_flags[i]));
  }
  return result;
}

/// @brief Store a batch of blocks, each from its own buffer, to disk.
/// @param tmp_paths    list[str] – one temp path per block.
/// @param dest_paths   list[str] – one destination path per block.
/// @param buffers      list[bytes-like] – one source buffer per block.
/// @param use_o_direct bool – whether to open files with O_DIRECT
///                     (default True). Ignored where O_DIRECT is unsupported
///                     by the platform.
/// @return int – number of blocks transferred; blocks already on disk at the
///                pre-check are skipped.
/// @note Releases the GIL for the entire batch. Raises on first error.
static PyObject* batch_store_block(PyObject* /*self*/, PyObject* args) {
  PyObject* tmp_paths_obj = nullptr;
  PyObject* dest_paths_obj = nullptr;
  PyObject* buffers_obj = nullptr;
  int use_o_direct = 1;

  if (!PyArg_ParseTuple(args, "O!O!O!|p", &PyList_Type, &tmp_paths_obj,
                        &PyList_Type, &dest_paths_obj, &PyList_Type,
                        &buffers_obj, &use_o_direct)) {
    return nullptr;
  }

  const Py_ssize_t n = PyList_Size(tmp_paths_obj);
  if (PyList_Size(dest_paths_obj) != n || PyList_Size(buffers_obj) != n) {
    PyErr_SetString(
        PyExc_ValueError,
        "tmp_paths, dest_paths and buffers must have the same length");
    return nullptr;
  }

  std::vector<const char*> tmp_paths(n);
  std::vector<const char*> dest_paths(n);

  if (!extract_str_list(tmp_paths_obj, n, tmp_paths)) return nullptr;
  if (!extract_str_list(dest_paths_obj, n, dest_paths)) return nullptr;

  std::vector<Py_buffer> buffers(n);
  if (!extract_buffer_list(buffers_obj, n, PyBUF_SIMPLE, buffers)) {
    return nullptr;
  }

  Py_ssize_t failed_index = -1;
  int failure_errno = 0;
  Py_ssize_t num_written = 0;

  {
    Py_BEGIN_ALLOW_THREADS for (Py_ssize_t i = 0; i < n; i++) {
      const char* buf = static_cast<const char*>(buffers[i].buf);
      const int err =
          _store_block(tmp_paths[i], dest_paths[i], buf,
                       static_cast<size_t>(buffers[i].len), use_o_direct);
      if (err == kAlreadyPresent) {
        continue;
      }
      if (err != 0) {
        failed_index = i;
        failure_errno = err;
        break;
      }
      num_written++;
    }
    Py_END_ALLOW_THREADS
  }

  release_buffer_list(buffers);

  if (failure_errno == kShortWrite) {
    // Keep in sync with the message in fs/io.py.
    return PyErr_Format(PyExc_OSError,
                        "Encountered short-write error when writing %s. This "
                        "could be a hardware error or the filesystem may be "
                        "full (ENOSPC)",
                        dest_paths[failed_index]);
  }
  if (failed_index >= 0) {
    // PyErr_SetFromErrnoWithFilename() reads the errno to format exception.
    errno = failure_errno;
    return PyErr_SetFromErrnoWithFilename(PyExc_OSError,
                                          dest_paths[failed_index]);
  }

  return PyLong_FromSsize_t(num_written);
}

/// @brief Load a batch of blocks from disk, each into its own buffer.
/// @param source_paths list[str] – one source path per block.
/// @param buffers      list[writable bytes-like] – one destination buffer
///                     per block.
/// @param use_o_direct bool – whether to open files with O_DIRECT
///                     (default True). Ignored where O_DIRECT is unsupported
///                     by the platform.
/// @note Releases the GIL for the entire batch. Raises on first error.
static PyObject* batch_load_block(PyObject* /*self*/, PyObject* args) {
  PyObject* source_paths_obj = nullptr;
  PyObject* buffers_obj = nullptr;
  int use_o_direct = 1;

  if (!PyArg_ParseTuple(args, "O!O!|p", &PyList_Type, &source_paths_obj,
                        &PyList_Type, &buffers_obj, &use_o_direct)) {
    return nullptr;
  }

  const Py_ssize_t n = PyList_Size(source_paths_obj);
  if (PyList_Size(buffers_obj) != n) {
    PyErr_SetString(PyExc_ValueError,
                    "source_paths and buffers must have the same length");
    return nullptr;
  }

  std::vector<const char*> source_paths(n);
  if (!extract_str_list(source_paths_obj, n, source_paths)) return nullptr;

  std::vector<Py_buffer> buffers(n);
  if (!extract_buffer_list(buffers_obj, n, PyBUF_WRITABLE, buffers)) {
    return nullptr;
  }

  Py_ssize_t failed_index = -1;
  int failure_errno = 0;

  {
    Py_BEGIN_ALLOW_THREADS for (Py_ssize_t i = 0; i < n; i++) {
      char* buf = static_cast<char*>(buffers[i].buf);
      const int err =
          _load_block(source_paths[i], buf, static_cast<size_t>(buffers[i].len),
                      use_o_direct);
      if (err != 0) {
        failed_index = i;
        failure_errno = err;
        break;
      }
    }
    Py_END_ALLOW_THREADS
  }

  release_buffer_list(buffers);

  if (failed_index >= 0) {
    // PyErr_SetFromErrnoWithFilename() reads the errno to format exception.
    errno = failure_errno;
    PyErr_SetFromErrnoWithFilename(PyExc_OSError, source_paths[failed_index]);
    // Attach the number of blocks that loaded before the failure so the tier
    // can keep them (partial success). failed_index == count of blocks read OK.
    PyObject *etype, *evalue, *etb;
    PyErr_Fetch(&etype, &evalue, &etb);
    PyErr_NormalizeException(&etype, &evalue, &etb);
    if (evalue != nullptr) {
      PyObject* num = PyLong_FromSsize_t(failed_index);
      if (num != nullptr) {
        PyObject_SetAttrString(evalue, "num_succeeded", num);
        Py_DECREF(num);
      }
    }
    PyErr_Restore(etype, evalue, etb);
    return nullptr;
  }

  Py_RETURN_NONE;
}

namespace {

// ---------------------------------------------------------------------------
// RowReader: fixed-size table rows gathered from files into a host buffer.
//
// A GPU stream uses it without the serving thread waiting for the row ids: the
// stream copies the ids out, writes `seq` to the `requested` flag and waits for
// the `completed` flag to reach `seq`. The reader's own thread polls the first
// flag, gathers, and writes the second. (A driver host callback would do the
// same in one call, but its thread takes hundreds of microseconds to wake.)
// ---------------------------------------------------------------------------

constexpr int64_t kPage = 4096;

// One shard of a table: `size` bytes of a file, from the byte at `base`.
struct RowShard {
  int fd = -1;
  int64_t base = 0;
  void* map = MAP_FAILED;  // Starts at the page holding `base`.
  size_t map_size = 0;
  const char* data = nullptr;  // The byte at `base`, or null if not mapped.
  // Bit per page of the mapping: read before, so most likely still cached.
  std::unique_ptr<std::atomic<uint64_t>[]> seen;
  size_t seen_words = 0;
};

struct RowPlane {
  std::vector<RowShard> shards;
  int64_t row_bytes = 0;
  char* out = nullptr;  // Row i of a gather lands at out + i * row_bytes.
};

inline void cpu_relax() {
#if defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield");
#endif
}

class RowReader {
 public:
  RowReader(std::vector<RowPlane> planes, int64_t shard_rows, int64_t num_rows,
            int num_threads, int64_t* flags)
      : planes_(std::move(planes)),
        shard_rows_(shard_rows),
        num_rows_(num_rows),
        requested_(reinterpret_cast<std::atomic<int64_t>*>(flags)),
        completed_(reinterpret_cast<std::atomic<int64_t>*>(flags + 1)) {
    for (RowPlane& plane : planes_) {
      for (RowShard& shard : plane.shards) map_shard(shard, plane.row_bytes);
    }
    for (int i = 0; i < num_threads; ++i) {
      workers_.emplace_back([this] { work(); });
    }
    if (flags != nullptr) {
      server_ = std::thread([this] { serve(); });
      mapper_ = std::thread([this] { map_cached_pages(); });
    }
  }

  ~RowReader() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    submitted_.notify_all();
    if (server_.joinable()) {
      server_.join();
      // Release a stream still waiting for rows of a step that is abandoned.
      completed_->store(INT64_MAX, std::memory_order_release);
    }
    if (mapper_.joinable()) mapper_.join();
    for (auto& worker : workers_) worker.join();
    for (RowPlane& plane : planes_) {
      for (RowShard& shard : plane.shards) {
        if (shard.map != MAP_FAILED) munmap(shard.map, shard.map_size);
      }
    }
  }

  // Gather `ids` once the stream has written `seq` to the `requested` flag.
  void submit(const int64_t* ids, int64_t n, int64_t seq) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      jobs_.push_back({ids, n, seq});
    }
    submitted_.notify_one();
  }

  // Gather rows ids[0..n) in order. Rows that fail to read are zeroed and the
  // first errno is kept for take_error().
  void gather(const int64_t* ids, int64_t n) {
    // A cached row takes a fraction of a microsecond, so a decode step's rows
    // are done before a worker would have woken up.
    constexpr int64_t kMinSlice = 1024;
    const int64_t slices =
        std::min<int64_t>(static_cast<int64_t>(workers_.size()) + 1,
                          (n + kMinSlice - 1) / kMinSlice);
    if (slices <= 1) {
      gather_slice(ids, 0, n);
      return;
    }
    int64_t left = slices - 1;  // Guarded by mutex_.
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (int64_t i = 1; i < slices; ++i) {
        tasks_.emplace_back(
            [this, ids, lo = n * i / slices, hi = n * (i + 1) / slices, &left] {
              gather_slice(ids, lo, hi);
              std::lock_guard<std::mutex> done_lock(mutex_);
              if (--left == 0) done_.notify_all();
            });
      }
    }
    wake_.notify_all();
    gather_slice(ids, 0, n / slices);
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [&left] { return left == 0; });
  }

  int take_error() { return error_.exchange(0); }

 private:
  struct Job {
    const int64_t* ids;
    int64_t n;
    int64_t seq;
  };

  static void map_shard(RowShard& shard, int64_t row_bytes) {
    struct stat info;
    if (fstat(shard.fd, &info) != 0) return;
    const int64_t start = shard.base / kPage * kPage;
    // Leave files shorter than the shard to pread, which reports it.
    const int64_t end = shard.base + shard.map_size;
    if (info.st_size < end) return;
    shard.map_size = static_cast<size_t>(end - start);
    shard.map =
        mmap(nullptr, shard.map_size, PROT_READ, MAP_SHARED, shard.fd, start);
    if (shard.map == MAP_FAILED) return;
    madvise(shard.map, shard.map_size, MADV_RANDOM);
    shard.data = static_cast<const char*>(shard.map) + (shard.base - start);
    shard.seen_words = shard.map_size / kPage / 64 + 1;
    shard.seen = std::make_unique<std::atomic<uint64_t>[]>(shard.seen_words);
  }

  // Map the table pages that are already cached, so their first use costs no
  // system call or page fault. Reads nothing from storage.
  void map_cached_pages() {
#if defined(MADV_POPULATE_READ)
    constexpr size_t kChunk = 4096;  // Pages.
    std::vector<unsigned char> resident(kChunk);
    for (RowPlane& plane : planes_) {
      for (RowShard& shard : plane.shards) {
        if (shard.data == nullptr) continue;
        char* const map = static_cast<char*>(shard.map);
        const size_t pages = (shard.map_size + kPage - 1) / kPage;
        for (size_t at = 0; at < pages && !stop_; at += kChunk) {
          const size_t n = std::min(kChunk, pages - at);
          if (mincore(map + at * kPage, n * kPage, resident.data()) != 0) break;
          for (size_t i = 0; i < n;) {
            size_t end = i;
            while (end < n && (resident[end] & 1)) ++end;
            if (end > i) {
              if (madvise(map + (at + i) * kPage, (end - i) * kPage,
                          MADV_POPULATE_READ) != 0) {
                return;  // Older kernel.
              }
              for (size_t page = i; page < end; ++page) {
                mark_seen(shard, at + page);
              }
            }
            i = end + 1;
          }
        }
      }
    }
#endif
  }

  void serve() {
#if defined(__linux__)
    prctl(PR_SET_TIMERSLACK, 1000UL);  // Nanoseconds; the default is 50 us.
#endif
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      submitted_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
      if (stop_) return;
      const Job job = jobs_.front();
      jobs_.pop_front();
      lock.unlock();
      // The previous GPU step usually still runs for milliseconds: poll often
      // enough not to delay the next one, without occupying the core.
      int spins = 0;
      while (requested_->load(std::memory_order_acquire) < job.seq) {
        if (++spins < 64) {
          cpu_relax();
          continue;
        }
        if (stop_) return;
        const timespec pause{0, 5000};
        nanosleep(&pause, nullptr);
      }
      gather(job.ids, job.n);
      completed_->store(job.seq, std::memory_order_release);
      lock.lock();
    }
  }

  void work() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      wake_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
      if (tasks_.empty()) return;
      auto task = std::move(tasks_.front());
      tasks_.pop_front();
      lock.unlock();
      task();
      lock.lock();
    }
  }

  void fail(char* dst, int64_t bytes, int err) {
    std::memset(dst, 0, bytes);
    int expected = 0;
    error_.compare_exchange_strong(expected, err);
  }

  void gather_slice(const int64_t* ids, int64_t lo, int64_t hi) {
    std::vector<int64_t> rest, misses;
    for (RowPlane& plane : planes_) {
      const int64_t bytes = plane.row_bytes;
      rest.clear();
      misses.clear();
      copy_seen_rows(plane, ids, lo, hi, &rest);
      // Copy the rows that are cached after all, and queue read-ahead for the
      // others before blocking on any of them.
      for (const int64_t i : rest) {
        const RowShard& shard = plane.shards[ids[i] / shard_rows_];
        const off_t offset = shard.base + ids[i] % shard_rows_ * bytes;
#if defined(RWF_NOWAIT)
        iovec iov{plane.out + i * bytes, static_cast<size_t>(bytes)};
        if (preadv2(shard.fd, &iov, 1, offset, RWF_NOWAIT) == bytes) continue;
#endif
#if defined(POSIX_FADV_WILLNEED)
        posix_fadvise(shard.fd, offset, bytes, POSIX_FADV_WILLNEED);
#endif
        misses.push_back(i);
      }
      for (const int64_t i : misses) {
        const RowShard& shard = plane.shards[ids[i] / shard_rows_];
        const off_t offset = shard.base + ids[i] % shard_rows_ * bytes;
        char* dst = plane.out + i * bytes;
        for (int64_t done = 0; done < bytes;) {
          const ssize_t got =
              pread(shard.fd, dst + done, bytes - done, offset + done);
          if (got < 0 && errno == EINTR) continue;
          if (got <= 0) {
            // The table never ends inside a row, so 0 means a truncated file.
            fail(dst, bytes, got < 0 ? errno : ENODATA);
            break;
          }
          done += got;
        }
      }
    }
  }

  // Copy rows whose pages were read before through the mapping, and list the
  // others in `rest`.
  void copy_seen_rows(RowPlane& plane, const int64_t* ids, int64_t lo,
                      int64_t hi, std::vector<int64_t>* rest) {
    const int64_t bytes = plane.row_bytes;
    constexpr int64_t kAhead = 16;
    const auto start = std::chrono::steady_clock::now();
    int64_t copied = 0;
    for (int64_t i = lo; i < hi; ++i) {
      if (i + kAhead < hi) {
        const int64_t next = ids[i + kAhead];
        if (next >= 0 && next < num_rows_) {
          const RowShard& shard = plane.shards[next / shard_rows_];
          // Prefetching an unmapped or absent page is a no-op.
          if (shard.data != nullptr) {
            __builtin_prefetch(shard.data + next % shard_rows_ * bytes);
          }
        }
      }
      const int64_t id = ids[i];
      if (id < 0 || id >= num_rows_) {
        fail(plane.out + i * bytes, bytes, ERANGE);
        continue;
      }
      RowShard& shard = plane.shards[id / shard_rows_];
      if (shard.data == nullptr) {
        rest->push_back(i);
        continue;
      }
      const char* src = shard.data + id % shard_rows_ * bytes;
      const size_t offset = src - static_cast<const char*>(shard.map);
      if (mark_seen(shard, offset / kPage) &
          mark_seen(shard, (offset + bytes - 1) / kPage)) {
        std::memcpy(plane.out + i * bytes, src, bytes);
        ++copied;
      } else {
        rest->push_back(i);
      }
    }
    // Far slower than memory: the kernel dropped pages we had seen, and the
    // mapping reads them back one at a time. Start over with pread.
    const auto took = std::chrono::steady_clock::now() - start;
    if (took >
        std::chrono::milliseconds(1) + copied * std::chrono::microseconds(4)) {
      for (RowShard& shard : plane.shards) {
        for (size_t w = 0; w < shard.seen_words; ++w) {
          shard.seen[w].store(0, std::memory_order_relaxed);
        }
      }
    }
  }

  // Record that a page is being read; returns whether it had been before.
  static bool mark_seen(RowShard& shard, size_t page) {
    std::atomic<uint64_t>& word = shard.seen[page / 64];
    const uint64_t bit = uint64_t{1} << (page % 64);
    if (word.load(std::memory_order_relaxed) & bit) return true;
    word.fetch_or(bit, std::memory_order_relaxed);
    return false;
  }

  std::vector<RowPlane> planes_;
  const int64_t shard_rows_;
  const int64_t num_rows_;
  std::atomic<int64_t>* const requested_;
  std::atomic<int64_t>* const completed_;
  std::atomic<int> error_{0};
  std::mutex mutex_;
  std::condition_variable wake_, done_, submitted_;
  std::deque<std::function<void()>> tasks_;
  std::deque<Job> jobs_;
  std::vector<std::thread> workers_;
  std::thread server_, mapper_;
  std::atomic<bool> stop_{false};
};

constexpr const char* kRowReaderCapsule = "vllm.fs_io_C.RowReader";

void destroy_row_reader(PyObject* capsule) {
  auto* reader =
      static_cast<RowReader*>(PyCapsule_GetPointer(capsule, kRowReaderCapsule));
  Py_BEGIN_ALLOW_THREADS delete reader;
  Py_END_ALLOW_THREADS
}

RowReader* get_row_reader(PyObject* capsule) {
  return static_cast<RowReader*>(
      PyCapsule_GetPointer(capsule, kRowReaderCapsule));
}

// Parse a sequence of ints; returns false with an exception set on failure.
bool parse_ints(PyObject* obj, std::vector<int64_t>* out) {
  const Py_ssize_t n = PySequence_Size(obj);
  if (n < 0) return false;
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* item = PySequence_GetItem(obj, i);
    if (item == nullptr) return false;
    const long long value = PyLong_AsLongLong(item);
    Py_DECREF(item);
    if (value == -1 && PyErr_Occurred()) return false;
    out->push_back(value);
  }
  return true;
}

}  // namespace

static PyObject* row_reader_create(PyObject* self, PyObject* args) {
  PyObject* planes_obj = nullptr;
  long long shard_rows = 0, num_rows = 0, flags = 0;
  int num_threads = 0;
  if (!PyArg_ParseTuple(args,
                        "O"
                        "LL"
                        "iL",
                        &planes_obj, &shard_rows, &num_rows, &num_threads,
                        &flags)) {
    return nullptr;
  }
  std::vector<RowPlane> planes;
  const Py_ssize_t n = PySequence_Size(planes_obj);
  if (n < 0) return nullptr;
  for (Py_ssize_t i = 0; i < n; ++i) {
    PyObject* item = PySequence_GetItem(planes_obj, i);
    if (item == nullptr) return nullptr;
    PyObject *fds_obj = nullptr, *bases_obj = nullptr;
    long long row_bytes = 0, out = 0;
    std::vector<int64_t> fds, bases;
    const bool ok = PyArg_ParseTuple(item,
                                     "OO"
                                     "LL",
                                     &fds_obj, &bases_obj, &row_bytes, &out) &&
                    parse_ints(fds_obj, &fds) && parse_ints(bases_obj, &bases);
    Py_DECREF(item);
    if (!ok) return nullptr;
    if (shard_rows <= 0 || row_bytes <= 0 || num_threads < 0 ||
        fds.size() != bases.size() ||
        static_cast<int64_t>(fds.size()) * shard_rows < num_rows) {
      PyErr_SetString(PyExc_ValueError, "RowReader: shards do not cover rows");
      return nullptr;
    }
    RowPlane plane;
    plane.row_bytes = row_bytes;
    plane.out = reinterpret_cast<char*>(out);
    for (size_t k = 0; k < fds.size(); ++k) {
      RowShard shard;
      shard.fd = static_cast<int>(fds[k]);
      shard.base = bases[k];
      const int64_t rows = std::min<int64_t>(
          shard_rows, num_rows - static_cast<int64_t>(k) * shard_rows);
      shard.map_size =
          static_cast<size_t>(std::max<int64_t>(rows, 0) * row_bytes);
      plane.shards.push_back(std::move(shard));
    }
    planes.push_back(std::move(plane));
  }
  auto* reader = new RowReader(std::move(planes), shard_rows, num_rows,
                               num_threads, reinterpret_cast<int64_t*>(flags));
  return PyCapsule_New(reader, kRowReaderCapsule, destroy_row_reader);
}

static PyObject* row_reader_submit(PyObject* self, PyObject* args) {
  PyObject* capsule = nullptr;
  long long ids = 0, n = 0, seq = 0;
  if (!PyArg_ParseTuple(args,
                        "O"
                        "LL"
                        "L",
                        &capsule, &ids, &n, &seq))
    return nullptr;
  RowReader* reader = get_row_reader(capsule);
  if (reader == nullptr) return nullptr;
  reader->submit(reinterpret_cast<const int64_t*>(ids), n, seq);
  Py_RETURN_NONE;
}

static PyObject* row_reader_run(PyObject* self, PyObject* args) {
  PyObject* capsule = nullptr;
  long long ids = 0, n = 0;
  if (!PyArg_ParseTuple(args,
                        "O"
                        "LL",
                        &capsule, &ids, &n))
    return nullptr;
  RowReader* reader = get_row_reader(capsule);
  if (reader == nullptr) return nullptr;
  Py_BEGIN_ALLOW_THREADS reader->gather(reinterpret_cast<const int64_t*>(ids),
                                        n);
  Py_END_ALLOW_THREADS Py_RETURN_NONE;
}

static PyObject* row_reader_take_error(PyObject* self, PyObject* capsule) {
  RowReader* reader = get_row_reader(capsule);
  if (reader == nullptr) return nullptr;
  return PyLong_FromLong(reader->take_error());
}

static PyMethodDef fs_io_C_methods[] = {
    {"batch_lookup", batch_lookup, METH_VARARGS,
     "batch_lookup(paths: list[str]) -> list[bool]\n"
     "\n"
     "Check file existence for a batch of paths."},
    {"batch_store_block", batch_store_block, METH_VARARGS,
     "batch_store_block(tmp_paths: list[str], dest_paths: list[str],\n"
     "                  buffers: list[bytes-like],\n"
     "                  use_o_direct: bool = True) -> int\n"
     "\n"
     "Store a batch of blocks, each from its own buffer, to disk. Returns the "
     "number transferred; blocks already on disk are skipped. Raises on first "
     "error."},
    {"batch_load_block", batch_load_block, METH_VARARGS,
     "batch_load_block(source_paths: list[str],\n"
     "                 buffers: list[writable bytes-like],\n"
     "                 use_o_direct: bool = True) -> None\n"
     "\n"
     "Load a batch of blocks from disk into corresponding buffers. "
     "Raises on first error."},
    {"row_reader_create", row_reader_create, METH_VARARGS,
     "row_reader_create(planes, shard_rows, num_rows, num_threads, flags)\n"
     "    -> capsule\n"
     "\n"
     "Reader for fixed-size table rows. Each plane is (fds, bases, row_bytes,\n"
     "out): one file descriptor and row-0 offset per shard, and the address\n"
     "rows are written to, in id order. `flags` is the address of two int64\n"
     "(requested, completed) for row_reader_submit, or 0."},
    {"row_reader_submit", row_reader_submit, METH_VARARGS,
     "row_reader_submit(reader, ids, n, seq) -> None\n"
     "\n"
     "Once the `requested` flag reaches seq, gather the n int64 row ids at\n"
     "address `ids` on the reader's thread, then set `completed` to seq."},
    {"row_reader_run", row_reader_run, METH_VARARGS,
     "row_reader_run(reader, ids, n) -> None\n"
     "\n"
     "Gather in the calling thread."},
    {"row_reader_take_error", row_reader_take_error, METH_O,
     "row_reader_take_error(reader) -> int\n"
     "\n"
     "Return and clear the first errno of the gathers so far, or 0."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef fs_io_C_module = {
    PyModuleDef_HEAD_INIT, "fs_io_C", "Filesystem helpers for KV offload", -1,
    fs_io_C_methods,
};

PyMODINIT_FUNC PyInit_fs_io_C(void) { return PyModule_Create(&fs_io_C_module); }

}  // extern "C"
