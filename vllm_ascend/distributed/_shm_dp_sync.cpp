// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// CPython buffer protocol only. No libtorch, Python ABI wrappers or device code.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <initializer_list>
#include <new>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

namespace {
constexpr uint32_t SHM_MAGIC = 0x56414450u;  // VADP
constexpr uint32_t SHM_VERSION = 1;
constexpr int MAX_LOCAL_RANKS = 64;
constexpr int MAX_ELEMS = 1024;
constexpr int NUM_SLOTS = 2;

struct alignas(64) RankCtrl {
    std::atomic<uint64_t> arrive_epoch;
    std::atomic<uint32_t> leader_waiters;
    std::atomic<uint32_t> attached;
    uint32_t signature;
};

struct alignas(64) GlobalCtrl {
    uint32_t magic, version, local_world_size, max_elems;
    std::atomic<uint32_t> attached, failed;
    uint32_t broadcast_width[NUM_SLOTS];
    alignas(64) std::atomic<uint64_t> release_epoch;
    std::atomic<uint32_t> release_futex_word;
    std::atomic<uint32_t> follower_waiters;
    alignas(64) std::atomic<uint32_t> leader_futex_word;
    std::atomic<uint32_t> leader_sleeping;
};

struct alignas(64) PhaseSlot {
    int64_t in_buf[MAX_LOCAL_RANKS][MAX_ELEMS];
    int64_t out_buf[MAX_ELEMS];
};

struct ShmRegion {
    GlobalCtrl ctrl;
    RankCtrl ranks[MAX_LOCAL_RANKS];
    PhaseSlot slots[NUM_SLOTS];
};

static_assert(sizeof(RankCtrl) == 64 && sizeof(GlobalCtrl) == 192);
static_assert(offsetof(GlobalCtrl, release_epoch) == 64 && offsetof(GlobalCtrl, leader_futex_word) == 128);
static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free);
static_assert(sizeof(std::atomic<uint32_t>) == 4 && sizeof(float) == 4);

using Clock = std::chrono::steady_clock;
using Millis = std::chrono::milliseconds;
enum class Phase { Reduce, Gather, ReduceToLeader, GatherToLeader, Broadcast };

// One handle per local rank. Mutable state is only entered under the GIL;
// busy also excludes close/reentry during the GIL-free part of a collective.
struct Collective {
    PyObject_HEAD
    ShmRegion* shm;
    PyObject* path;
    dev_t device;
    ino_t inode;
    uint64_t epoch;
    int rank, size, spins, timeout_ms;
    bool owner, busy;
    int pending_width;
    int pending_type;
};

inline void relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

void wake(std::atomic<uint32_t>& word, int count) {
#ifdef __linux__
    syscall(SYS_futex, &word, FUTEX_WAKE, count, nullptr, nullptr, 0);
#else
    (void)word;
    (void)count;
#endif
}

void park(std::atomic<uint32_t>& word, uint32_t expected) {
#ifdef __linux__
    constexpr timespec interval{0, 1000000};
    // Shared futex, never FUTEX_PRIVATE. EINTR, EAGAIN and timeout all
    // re-check the full 64-bit predicate, including the failure indicator.
    syscall(SYS_futex, &word, FUTEX_WAIT, expected, &interval, nullptr, 0);
#else
    (void)word;
    (void)expected;
    usleep(1000);
#endif
}

int fail(GlobalCtrl& ctrl, int error) {
    uint32_t expected = 0;
    ctrl.failed.compare_exchange_strong(expected, error);
    wake(ctrl.release_futex_word, INT_MAX);
    wake(ctrl.leader_futex_word, 1);
    return static_cast<int>(ctrl.failed.load());
}

template <bool Leader>
int wait_for(Collective* self, std::atomic<uint64_t>& epoch, uint64_t target) {
    auto& ctrl = self->shm->ctrl;
    for (int i = 0; i < self->spins; ++i) {
        if (epoch.load(std::memory_order_acquire) >= target) return 0;
        relax();
    }
    // The clock and waiter bookkeeping are off the uncontended path.
    auto& waiters = Leader ? ctrl.leader_sleeping : ctrl.follower_waiters;
    auto& word = Leader ? ctrl.leader_futex_word : ctrl.release_futex_word;
    const auto start = Clock::now();
    const auto deadline = start + Millis(self->timeout_ms);
    // Sequentially consistent registration and recheck pair with publication
    // and the waiter probe. Both sides cannot miss one another on ARM.
    waiters.fetch_add(1);
    int error = 0;
    for (;;) {
        const auto observed = word.load();
        if (epoch.load() >= target) break;
        if ((error = static_cast<int>(ctrl.failed.load()))) break;
        const auto now = Clock::now();
        if (now >= deadline) {
            error = fail(ctrl, ETIMEDOUT);
            break;
        }
#ifndef __linux__
        // POSIX sleep has no matching wake. Yield through short scheduling
        // hiccups so a sleeping peer doesn't put the entire cohort to sleep.
        if (now - start < Millis(1)) {
            sched_yield();
            continue;
        }
#endif
        park(word, observed);
    }
    waiters.fetch_sub(1);
    return error;
}

int arrive(Collective* self, uint32_t signature) {
    auto& ctrl = self->shm->ctrl;
    auto* ranks = self->shm->ranks;
    auto& mine = ranks[self->rank];
    mine.signature = signature;
    mine.arrive_epoch.store(self->epoch);
    if (self->rank != 0) {
        if (ctrl.leader_sleeping.load()) {
            ctrl.leader_futex_word.fetch_add(1);
            wake(ctrl.leader_futex_word, 1);
        }
        return 0;
    }
    for (int i = 1; i < self->size; ++i) {
        int error = wait_for<true>(self, ranks[i].arrive_epoch, self->epoch);
        if (error) return error;
        if (ranks[i].signature != signature) return fail(ctrl, EPROTO);
    }
    return 0;
}

int release(Collective* self) {
    auto& ctrl = self->shm->ctrl;
    if (self->rank != 0) return wait_for<false>(self, ctrl.release_epoch, self->epoch);
    if (auto error = ctrl.failed.load(std::memory_order_relaxed)) return static_cast<int>(error);
    ctrl.release_epoch.store(self->epoch);
    if (ctrl.follower_waiters.load()) {
        ctrl.release_futex_word.fetch_add(1);
        wake(ctrl.release_futex_word, INT_MAX);
    }
    return 0;
}

// memcpy accepts unaligned, byte-oriented Python buffers and avoids aliasing
// int32/float32 through int64_t*. Integer SUM wraps like a tensor operation.
template <typename T>
void reduce(const PhaseSlot& slot, void* dest, int size, int n, int op) {
    auto* bytes = static_cast<unsigned char*>(dest);
    std::memcpy(bytes, slot.in_buf[0], n * sizeof(T));
    for (int rank = 1; rank < size; ++rank) {
        auto* row = reinterpret_cast<const unsigned char*>(slot.in_buf[rank]);
        for (int i = 0; i < n; ++i) {
            const auto offset = i * sizeof(T);
            T a, b;
            std::memcpy(&a, bytes + offset, sizeof(T));
            std::memcpy(&b, row + offset, sizeof(T));
            if (op == 0) {
                if constexpr (std::is_integral_v<T>) {
                    using U = std::make_unsigned_t<T>;
                    U sum = static_cast<U>(a) + static_cast<U>(b);
                    std::memcpy(&a, &sum, sizeof(T));
                } else {
                    a += b;
                }
            } else if ((op == 1 ? b > a : b < a) || (std::is_floating_point_v<T> && std::isnan(b))) {
                a = b;
            }
            std::memcpy(bytes + offset, &a, sizeof(T));
        }
    }
}

void gather(const PhaseSlot& slot, void* dest, int size, size_t bytes) {
    auto* out = static_cast<unsigned char*>(dest);
    for (int rank = 0; rank < size; ++rank) std::memcpy(out + rank * bytes, slot.in_buf[rank], bytes);
}

template <typename T, Phase phase>
int run(Collective* self, void* in, void* out, int n, int op, int type) {
    auto& ctrl = self->shm->ctrl;
    if (auto error = ctrl.failed.load()) return static_cast<int>(error);
    const size_t bytes = n * sizeof(T);
    if constexpr (phase != Phase::Broadcast) ++self->epoch;
    // E+2 cannot start until E+1 releases, proving that *every* peer is
    // done reading E. In particular no additional departure barrier is needed.
    auto& slot = self->shm->slots[self->epoch & 1];
    if constexpr (phase == Phase::Broadcast) {
        if (self->rank == 0) {
            ctrl.broadcast_width[self->epoch & 1] = static_cast<uint32_t>(n);
            std::memcpy(slot.out_buf, in, bytes);
        }
    } else {
        std::memcpy(slot.in_buf[self->rank], in, bytes);
        uint32_t sig = static_cast<uint32_t>(n | (op << 12) | (type << 16) | (static_cast<int>(phase) << 20));
        if (int error = arrive(self, sig)) return error;
        if constexpr (phase == Phase::ReduceToLeader) {
            if (self->rank == 0) reduce<T>(slot, in, self->size, n, op);
            return 0;
        } else if constexpr (phase == Phase::GatherToLeader) {
            if (self->rank == 0) gather(slot, out, self->size, bytes);
            return 0;
        } else if constexpr (phase == Phase::Reduce) {
            if (self->rank == 0) reduce<T>(slot, slot.out_buf, self->size, n, op);
        } else if constexpr (phase == Phase::Gather) {
            // Pack small gathers contiguously on the leader so followers copy
            // one burst instead of hitting 8 KiB L1d set-aliasing strides.
            if (self->rank == 0 && self->size * n <= MAX_ELEMS) {
                gather(slot, slot.out_buf, self->size, bytes);
            }
        }
    }
    if (int error = release(self)) return error;
    if constexpr (phase == Phase::Broadcast) {
        if (ctrl.broadcast_width[self->epoch & 1] != static_cast<uint32_t>(n)) return fail(ctrl, EPROTO);
    }
    if constexpr (phase == Phase::Gather) {
        if (self->size * n <= MAX_ELEMS) {
            std::memcpy(out, slot.out_buf, self->size * bytes);
        } else {
            gather(slot, out, self->size, bytes);
        }
    }
    else std::memcpy(in, slot.out_buf, bytes);
    return 0;
}

struct Buffer {
    Py_buffer view{};
    ~Buffer() { if (view.obj) PyBuffer_Release(&view); }
    bool get(PyObject* obj, size_t bytes, bool writable) {
        if (PyObject_GetBuffer(obj, &view, writable ? PyBUF_WRITABLE : PyBUF_SIMPLE) < 0) return false;
        if (view.len >= static_cast<Py_ssize_t>(bytes)) return true;
        PyErr_SetString(PyExc_ValueError, "SHM buffer is too small");
        return false;
    }
};

template <typename T, Phase phase>
PyObject* collective(Collective* self, PyObject* args) {
    constexpr int type = std::is_same_v<T, int64_t> ? 1 : (std::is_same_v<T, int32_t> ? 2 : 3);
    constexpr bool is_gather = phase == Phase::Gather || phase == Phase::GatherToLeader;
    constexpr bool split = phase == Phase::GatherToLeader || phase == Phase::ReduceToLeader;
    constexpr bool broadcast = phase == Phase::Broadcast;
    PyObject *input = nullptr, *output = nullptr;
    int n = 0, op = 0;
    if constexpr (is_gather) {
        if (!PyArg_ParseTuple(args, "OOi", &input, &output, &n)) return nullptr;
    } else if constexpr (broadcast) {
        if (!PyArg_ParseTuple(args, "Oi", &input, &n)) return nullptr;
    } else if (!PyArg_ParseTuple(args, "Oii", &input, &n, &op)) return nullptr;
    if (n <= 0 || n > MAX_ELEMS || op < 0 || op > 2) {
        PyErr_SetString(PyExc_ValueError, "expected 1..1024 elements and SUM=0, MAX=1 or MIN=2");
        return nullptr;
    }
    if (!self->shm || self->busy || (self->pending_type != 0) != broadcast ||
        (broadcast && (self->pending_type != type || (self->pending_width && self->pending_width != n)))) {
        PyErr_SetString(PyExc_RuntimeError, "closed, busy or out-of-order SHM collective");
        return nullptr;
    }
    // Python buffer exporters may run arbitrary Python in get/release.
    // Exclude reentry even before dropping the GIL for the collective.
    struct Guard {
        Collective* self;
        ~Guard() { self->busy = false; }
    } guard{self};
    self->busy = true;
    Buffer in, out;
    if (!in.get(input, n * sizeof(T), !is_gather)) return nullptr;
    if (is_gather && (!split || self->rank == 0) && !out.get(output, self->size * n * sizeof(T), true)) return nullptr;
    int error;
    Py_BEGIN_ALLOW_THREADS
    error = run<T, phase>(self, in.view.buf, out.view.buf, n, op, type);
    Py_END_ALLOW_THREADS
    if (error) {
        PyErr_Format(error == ETIMEDOUT ? PyExc_TimeoutError : PyExc_RuntimeError,
                     "SHM rank %d epoch %llu: %s", self->rank,
                     static_cast<unsigned long long>(self->epoch), std::strerror(error));
        return nullptr;
    }
    self->pending_type = split ? type : 0;
    self->pending_width = phase == Phase::ReduceToLeader ? n : 0;
    if (split) return PyBool_FromLong(self->rank == 0);
    Py_RETURN_NONE;
}

// Use a regular tmpfs file on Linux so the same API accepts a temporary
// directory on other POSIX systems. Never remove a replacement at this path.
int unlink_region(Collective* self) {
    if (!self->path) return 0;
    struct stat st{};
    auto* path = PyBytes_AS_STRING(self->path);
    if (lstat(path, &st) < 0) return errno == ENOENT ? 0 : errno;
    if (self->device != st.st_dev || self->inode != st.st_ino) return 0;
    if (::unlink(path) < 0 && errno != ENOENT) return errno;
    return 0;
}

int close_region(Collective* self) {
    int error = self->owner ? unlink_region(self) : 0;
    if (self->shm && munmap(self->shm, sizeof(ShmRegion)) < 0 && !error) error = errno;
    self->shm = nullptr;
    Py_CLEAR(self->path);
    return error;
}

int open_region(Collective* self, const char* path, bool create, bool early_unlink) {
    const auto deadline = Clock::now() + Millis(self->timeout_ms);
    const int flags = O_CLOEXEC | O_RDWR | O_NOFOLLOW | (create ? O_CREAT | O_EXCL : 0);
    int fd = -1;
    while ((fd = open(path, flags, 0600)) < 0) {
        if (create || errno != ENOENT) return errno;
        if (Clock::now() >= deadline) return ETIMEDOUT;
        usleep(200);
    }
    struct File {
        int fd;
        ~File() { ::close(fd); }
    } file{fd};
    struct stat st{};
    for (;;) {
        if (fstat(fd, &st) < 0) return errno;
        if (!S_ISREG(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0077)) return EACCES;
        if (create || st.st_size == static_cast<off_t>(sizeof(ShmRegion))) break;
        if (st.st_size != 0) return EINVAL;
        if (Clock::now() >= deadline) return ETIMEDOUT;
        usleep(200);
    }
    self->device = st.st_dev;
    self->inode = st.st_ino;
    self->owner = create;
    if (create) {
#ifdef __linux__
        // Reserve the pages before a worker can fault them in (tmpfs SIGBUS).
        const int error = posix_fallocate(fd, 0, sizeof(ShmRegion));
        if (error && error != EOPNOTSUPP && error != ENOSYS) return error;
#endif
        if (ftruncate(fd, sizeof(ShmRegion)) != 0) return errno;
    }
    auto* ptr = mmap(nullptr, sizeof(ShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) return errno;
    self->shm = static_cast<ShmRegion*>(ptr);
    auto& ctrl = self->shm->ctrl;
    if (create) {
        // O_EXCL + ftruncate supplies zeroed buffers. Publish the header last.
        new (ptr) ShmRegion;
        ctrl.version = SHM_VERSION;
        ctrl.local_world_size = self->size;
        ctrl.max_elems = MAX_ELEMS;
        std::atomic_init(&ctrl.release_epoch, uint64_t{0});
        for (auto* word : {&ctrl.release_futex_word, &ctrl.follower_waiters, &ctrl.leader_futex_word,
                           &ctrl.leader_sleeping, &ctrl.attached, &ctrl.failed}) std::atomic_init(word, 0u);
        for (auto& rank : self->shm->ranks) {
            std::atomic_init(&rank.arrive_epoch, uint64_t{0});
            std::atomic_init(&rank.leader_waiters, 0u);
            std::atomic_init(&rank.attached, 0u);
        }
        __atomic_store_n(&ctrl.magic, SHM_MAGIC, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&ctrl.magic, __ATOMIC_ACQUIRE) == 0) {
            if (Clock::now() >= deadline) return ETIMEDOUT;
            usleep(200);
        }
        if (ctrl.magic != SHM_MAGIC || ctrl.version != SHM_VERSION ||
            ctrl.local_world_size != static_cast<uint32_t>(self->size) || ctrl.max_elems != MAX_ELEMS) return EINVAL;
    }
    if (self->shm->ranks[self->rank].attached.exchange(1)) return EEXIST;
    ctrl.attached.fetch_add(1);
    if (early_unlink && create) {
        while (ctrl.attached.load() != static_cast<uint32_t>(self->size)) {
            if (Clock::now() >= deadline) return fail(ctrl, ETIMEDOUT);
            usleep(200);
        }
        if (::unlink(path) != 0 && errno != ENOENT) return errno;
        self->owner = false;
    }
    return 0;
}

PyObject* os_error(int error) {
    errno = error;
    return PyErr_SetFromErrno(PyExc_OSError);
}

PyObject* create_or_attach(PyObject* cls, PyObject* args, PyObject* kwargs) {
    static const char* names[] = {"shm_path", "local_rank", "local_world_size", "create", "unlink_after_attach",
                                  "spin_iters", "timeout_ms", nullptr};
    int rank, size, create, early = 0, spins = 20000, timeout = 30000;
    PyObject* path = nullptr;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O&iip|pii", const_cast<char**>(names),
                                     PyUnicode_FSConverter, &path, &rank, &size, &create, &early, &spins, &timeout))
        return nullptr;
    if (rank < 0 || rank >= size || size > MAX_LOCAL_RANKS || spins < 0 || timeout <= 0) {
        Py_DECREF(path);
        PyErr_SetString(PyExc_ValueError, "invalid SHM rank, world size, spin_iters or timeout_ms");
        return nullptr;
    }
    auto* type = reinterpret_cast<PyTypeObject*>(cls);
    auto* self = reinterpret_cast<Collective*>(type->tp_alloc(type, 0));
    if (!self) {
        Py_DECREF(path);
        return nullptr;
    }
    self->path = path;
    self->rank = rank;
    self->size = size;
    self->spins = spins;
    self->timeout_ms = timeout;
    int error;
    const char* filename = PyBytes_AS_STRING(path);
    Py_BEGIN_ALLOW_THREADS
    error = open_region(self, filename, create, early);
    Py_END_ALLOW_THREADS
    if (error) {
        Py_DECREF(self);
        if (error == EINVAL && !create) {
            PyErr_SetString(PyExc_ValueError, "incompatible SHM header, region size or local world size");
            return nullptr;
        }
        return os_error(error);
    }
    return reinterpret_cast<PyObject*>(self);
}

PyObject* unlink_shm(Collective* self, PyObject*) {
    if (int error = unlink_region(self)) return os_error(error);
    self->owner = false;
    Py_RETURN_NONE;
}

PyObject* close_shm(Collective* self, PyObject*) {
    if (self->busy) {
        PyErr_SetString(PyExc_RuntimeError, "SHM collective is still in flight");
        return nullptr;
    }
    if (int error = close_region(self)) return os_error(error);
    Py_RETURN_NONE;
}

void dealloc(Collective* self) {
    auto* type = Py_TYPE(self);
    close_region(self);
    type->tp_free(reinterpret_cast<PyObject*>(self));
    Py_DECREF(type);
}

#define METHOD(name, type, phase) \
    {name, reinterpret_cast<PyCFunction>(collective<type, Phase::phase>), METH_VARARGS, nullptr}
PyMethodDef methods[] = {
    {"create_or_attach", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)(void)>(create_or_attach)),
     METH_VARARGS | METH_KEYWORDS | METH_CLASS, "Map a private rank in a shared POSIX file."},
    {"close", reinterpret_cast<PyCFunction>(close_shm), METH_NOARGS, nullptr},
    {"unlink", reinterpret_cast<PyCFunction>(unlink_shm), METH_NOARGS, nullptr},
    METHOD("all_reduce_i64", int64_t, Reduce),
    METHOD("all_reduce_i32", int32_t, Reduce),
    METHOD("all_reduce_f32", float, Reduce),
    METHOD("all_gather_i64", int64_t, Gather),
    METHOD("reduce_to_leader_i64", int64_t, ReduceToLeader),
    METHOD("reduce_to_leader_i32", int32_t, ReduceToLeader),
    METHOD("reduce_to_leader_f32", float, ReduceToLeader),
    METHOD("gather_to_leader_i64", int64_t, GatherToLeader),
    METHOD("broadcast_from_leader_i64", int64_t, Broadcast),
    METHOD("broadcast_from_leader_i32", int32_t, Broadcast),
    METHOD("broadcast_from_leader_f32", float, Broadcast),
    {nullptr, nullptr, 0, nullptr}
};
#undef METHOD

PyType_Slot slots[] = {
    {Py_tp_methods, methods},
    {Py_tp_dealloc, reinterpret_cast<void*>(dealloc)},
    {0, nullptr}
};
PyType_Spec spec = {"_shm_dp_sync.ShmCollective", sizeof(Collective), 0, Py_TPFLAGS_DEFAULT, slots};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_shm_dp_sync", nullptr, -1,
                      nullptr, nullptr, nullptr, nullptr, nullptr};
}  // namespace

PyMODINIT_FUNC PyInit__shm_dp_sync() {
    PyObject* mod = PyModule_Create(&module);
    if (!mod) return nullptr;
    PyObject* type = PyType_FromSpec(&spec);
    if (!type || PyModule_AddObject(mod, "ShmCollective", type) < 0) {
        Py_XDECREF(type);
        Py_DECREF(mod);
        return nullptr;
    }
    return mod;
}
