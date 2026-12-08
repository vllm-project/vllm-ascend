/* SPDX-License-Identifier: Apache-2.0 */
/* Persistent O_DIRECT readers for the packed Engram rows. Each worker has its
 * own open file description, AIO context, and aligned queue of staging buffers. */
#define _GNU_SOURCE
#include "ssd_fill.h"
#include <errno.h>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { BLOCK = 4096, BUFFER = 2 * BLOCK, CODE_BYTES = 256, SLOT_BITS = 21, MAX_LAYERS = 4 };
enum { OK, BAD_ARG, RANGE, IO_ERROR, DRAIN_ERROR, CLOSED, SETUP, POISONED };
enum { ROWS, REAPS, EVENTS, FAILS, STALE, PARTIAL, AGAIN, INTR, POISON, RESERVED, N_STATS };

typedef struct {
    int64_t value[N_STATS];
    double extract_ms, submit_ms;
} Stats;

typedef struct {
    const uint64_t *ids;
    const int32_t *slots;
    uint8_t *codes, *scales;
    int64_t n;
    int mixed;  /* Mixed split-file batch only: skip rows belonging to the other file. */
} Batch;

typedef struct Pool Pool;
typedef struct {
    Pool *pool;
    pthread_t thread;
    int index, fd;
    aio_context_t ctx;
    struct iocb *iocbs, **pending;
    struct io_event *events;
    int *available;
    int64_t *positions;
    uint8_t *buffers;
    uint64_t sequence;
    Stats stats;
} Worker;

struct Pool {
    pthread_mutex_t mutex;
    pthread_cond_t go, done;
    Worker *workers;
    int threads, started, qd, width, running, stop;
    uint64_t generation, file_base, file_end;
    Batch batch;
};

typedef struct {
    Pool pools[2];
    int files, layers, poisoned;
    uint64_t intervals[MAX_LAYERS * 2];
    pthread_mutex_t mutex;  /* Serialize batches and snapshots of their statistics. */
    Stats stats;
} Reader;

static int error(ssdf_error *err, int code, const char *format, ...) {
    if (err) {
        err->code = code;
        va_list args;
        va_start(args, format);
        vsnprintf(err->detail, sizeof(err->detail), format, args);
        va_end(args);
    }
    return code;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

static void destroy_context(Worker *w) {
    if (w->ctx) {
        /* io_destroy waits for outstanding kernel writes to the staging slab. */
        while (syscall(__NR_io_destroy, w->ctx) < 0 && errno == EINTR) {}
        w->ctx = 0;
    }
}

static void read_rows(Worker *w) {
    Pool *p = w->pool;
    const Batch *b = &p->batch;
    const int64_t chunk = b->n / p->threads + (b->n % p->threads != 0);
    int64_t next = chunk * w->index;
    const int64_t end = next + chunk < b->n ? next + chunk : b->n;
    Stats *stats = &w->stats;
    memset(stats, 0, sizeof(*stats));
    if (next >= end) return;
    int free_count = p->qd, head = 0, pending = 0, inflight = 0, failed = 0;
    for (int i = 0; i < p->qd; ++i) w->available[i] = i;
    double progress = now_ms();
    while ((!failed && (next < end || pending)) || inflight) {
        if (!pending && !failed) {
            head = 0;
            while (free_count && next < end) {
                int64_t pos = next++;
                uint64_t id = b->ids[pos];
                if (b->mixed && (id < p->file_base || id >= p->file_end)) continue;
                uint64_t offset = (id - p->file_base) * p->width;
                int slot = w->available[--free_count];
                struct iocb *io = &w->iocbs[slot];
                io->aio_offset = (int64_t)(offset & ~(uint64_t)(BLOCK - 1));
                io->aio_nbytes = offset % BLOCK + p->width > BLOCK ? BUFFER : BLOCK;
                io->aio_data = (++w->sequence << SLOT_BITS) | (unsigned)slot;
                w->positions[slot] = pos;
                w->pending[pending++] = io;
            }
        }
        if (pending && !failed) {
            double start = now_ms();
            long n = syscall(__NR_io_submit, w->ctx, pending, w->pending + head);
            int saved_errno = errno;
            stats->submit_ms += now_ms() - start;
            if (n > 0) {
                if (n < pending) ++stats->value[PARTIAL];
                head += (int)n;
                pending -= (int)n;
                inflight += (int)n;
                progress = now_ms();
            } else if (n == 0 || saved_errno == EAGAIN) {
                ++stats->value[AGAIN];
            } else if (saved_errno == EINTR) {
                ++stats->value[INTR];
            } else {
                failed = 1;
            }
        }
        if (inflight) {
            struct timespec timeout = {0, 200000000};
            long n = syscall(__NR_io_getevents, w->ctx, 1L, (long)inflight, w->events, &timeout);
            ++stats->value[REAPS];
            if (n < 0 && errno != EINTR) goto poison;
            if (n < 0) ++stats->value[INTR];
            if (n > 0) stats->value[EVENTS] += n;
            double start = now_ms();
            for (long i = 0; i < n; ++i) {
                struct io_event *event = &w->events[i];
                unsigned slot = event->data & ((1U << SLOT_BITS) - 1);
                if (slot >= (unsigned)p->qd || event->data != w->iocbs[slot].aio_data) {
                    ++stats->value[STALE];
                    continue;
                }
                struct iocb *io = &w->iocbs[slot];
                if (event->res == (int64_t)io->aio_nbytes && !event->res2) {
                    int64_t pos = w->positions[slot];
                    size_t dest = (size_t)b->slots[pos], scale_bytes = p->width - CODE_BYTES;
                    size_t offset = ((b->ids[pos] - p->file_base) * p->width) % BLOCK;
                    const uint8_t *row = w->buffers + (size_t)slot * BUFFER + offset;
                    memcpy(b->codes + dest * CODE_BYTES, row, CODE_BYTES);
                    memcpy(b->scales + dest * scale_bytes, row + CODE_BYTES, scale_bytes);
                    ++stats->value[ROWS];
                } else {
                    failed = 1;
                }
                io->aio_data = 0;
                w->available[free_count++] = (int)slot;
                --inflight;
                progress = start;
            }
            stats->extract_ms += now_ms() - start;
        } else if (pending && !failed) {
            struct timespec backoff = {0, 100000};
            nanosleep(&backoff, NULL);
        }
        if (now_ms() - progress > 120000) goto poison;
    }
    return;

poison:
    destroy_context(w);
    stats->value[POISON] = 1;
}

static void *worker_main(void *arg) {
    Worker *w = arg;
    Pool *p = w->pool;
    uint64_t seen = 0;
    pthread_mutex_lock(&p->mutex);
    while (!p->stop) {
        while (!p->stop && p->generation == seen) pthread_cond_wait(&p->go, &p->mutex);
        if (p->stop) break;
        seen = p->generation;
        pthread_mutex_unlock(&p->mutex);
        read_rows(w);
        pthread_mutex_lock(&p->mutex);
        if (!--p->running) pthread_cond_signal(&p->done);
    }
    pthread_mutex_unlock(&p->mutex);
    return NULL;
}

static void close_pool(Pool *p) {
    pthread_mutex_lock(&p->mutex);
    p->stop = 1;
    pthread_cond_broadcast(&p->go);
    pthread_mutex_unlock(&p->mutex);
    for (int i = 0; i < p->started; ++i) pthread_join(p->workers[i].thread, NULL);
    for (int i = 0; p->workers && i < p->threads; ++i) {
        Worker *w = &p->workers[i];
        destroy_context(w);
        if (w->fd >= 0) close(w->fd);
        free(w->buffers);
        free(w->iocbs);
        free(w->pending);
        free(w->events);
        free(w->available);
        free(w->positions);
    }
    free(p->workers);
    pthread_cond_destroy(&p->done);
    pthread_cond_destroy(&p->go);
    pthread_mutex_destroy(&p->mutex);
}

static int pin_worker(Worker *w, int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) return EINVAL;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return pthread_setaffinity_np(w->thread, sizeof(mask), &mask);
}

static int open_pool(Pool *p, const char *path, int threads, int qd, int io_nr, int cpu, int width) {
    pthread_mutex_init(&p->mutex, NULL);
    pthread_cond_init(&p->go, NULL);
    pthread_cond_init(&p->done, NULL);
    p->threads = threads;
    p->qd = qd;
    p->width = width;
    p->workers = calloc(threads, sizeof(Worker));
    if (!p->workers) return ENOMEM;
    for (int i = 0; i < threads; ++i) p->workers[i].fd = -1;
    char inode_path[64];
    for (int i = 0; i < threads; ++i) {
        Worker *w = &p->workers[i];
        w->pool = p;
        w->index = i;
        /* Reopen the same inode even if its packed pathname is replaced. */
        w->fd = open(i ? inode_path : path, O_DIRECT | O_RDONLY | O_CLOEXEC);
        if (w->fd < 0) return errno;
        if (!i) snprintf(inode_path, sizeof(inode_path), "/proc/self/fd/%d", w->fd);
        w->iocbs = calloc(qd, sizeof(*w->iocbs));
        w->pending = calloc(qd, sizeof(*w->pending));
        w->events = calloc(qd, sizeof(*w->events));
        w->available = calloc(qd, sizeof(*w->available));
        w->positions = calloc(qd, sizeof(*w->positions));
        if (!w->iocbs || !w->pending || !w->events || !w->available || !w->positions ||
            posix_memalign((void **)&w->buffers, BLOCK, (size_t)qd * BUFFER)) return ENOMEM;
        memset(w->buffers, 0, (size_t)qd * BUFFER);
        for (int j = 0; j < qd; ++j) {
            w->iocbs[j].aio_lio_opcode = IOCB_CMD_PREAD;
            w->iocbs[j].aio_fildes = w->fd;
            w->iocbs[j].aio_buf = (uintptr_t)(w->buffers + (size_t)j * BUFFER);
        }
        if (syscall(__NR_io_setup, (unsigned)io_nr, &w->ctx) < 0) return errno;
        int rc = pthread_create(&w->thread, NULL, worker_main, w);
        if (rc) return rc;
        ++p->started;
        if (cpu >= 0 && (rc = pin_worker(w, cpu + i))) return rc;
    }
    return 0;
}

void ssdf_close(void *handle) {
    Reader *r = handle;
    if (!r) return;
    pthread_mutex_lock(&r->mutex);
    for (int i = 0; i < r->files; ++i) close_pool(&r->pools[i]);
    pthread_mutex_unlock(&r->mutex);
    pthread_mutex_destroy(&r->mutex);
    free(r);
}

void *ssdf_open_files(const char **paths, int files, const uint64_t *iv, int layers, int threads,
                      int qd, int io_nr, const int32_t *cpu, int width, ssdf_error *err) {
    if (!paths || !cpu || !iv || layers <= 0 || layers > MAX_LAYERS ||
        (files != 1 && !(files == 2 && layers == 2)) || threads <= 0 ||
        qd <= 0 || qd >= (1 << SLOT_BITS) || io_nr <= 0 || (width != 264 && width != 288)) {
        error(err, BAD_ARG, "invalid reader layout or queue dimensions");
        return NULL;
    }
    for (int i = 0; i < layers; ++i) {
        if (iv[2*i] > iv[2*i+1] || iv[2*i+1] > INT64_MAX / (uint64_t)width ||
            (i && iv[2*i] < iv[2*i-1])) {
            error(err, BAD_ARG, "invalid packed interval %d", i);
            return NULL;
        }
    }
    Reader *r = calloc(1, sizeof(*r));
    if (!r) { error(err, SETUP, "cannot allocate reader"); return NULL; }
    pthread_mutex_init(&r->mutex, NULL);
    r->layers = layers;
    memcpy(r->intervals, iv, 2 * layers * sizeof(*iv));
    for (int f = 0; f < files; ++f) {
        Pool *p = &r->pools[f];
        p->file_base = f == 0 ? 0 : iv[2*f];  /* First file is packed, second is a layer slice. */
        p->file_end = iv[files == 1 ? 2*layers-1 : 2*f+1];
        ++r->files;
        int rc = open_pool(p, paths[f], threads, qd, io_nr, cpu[f], width);
        if (rc) {
            error(err, SETUP, "open SSD reader for %s: %s", paths[f], strerror(rc));
            ssdf_close(r);
            return NULL;
        }
    }
    return r;
}

int ssdf_bind_workers(void *handle, const int32_t *cpus, int count) {
    Reader *r = handle;
    if (!r || !cpus || count != r->files * r->pools[0].threads) return EINVAL;
    for (int f = 0; f < r->files; ++f)
        for (int i = 0; i < r->pools[f].threads; ++i) {
            int rc = pin_worker(&r->pools[f].workers[i], *cpus++);
            if (rc) return rc;
        }
    return 0;
}

static int run_batch(Reader *r, int layer, const uint64_t *ids, const int32_t *slots,
                     int64_t n, uint8_t *codes, uint8_t *scales, int64_t capacity,
                     double *wall_ms, ssdf_error *err) {
    if (r->poisoned) return error(err, POISONED, "reader poisoned after AIO drain failure");
    if (n < 0 || (n && (!ids || !slots || !codes || !scales || capacity <= 0)))
        return error(err, BAD_ARG, "invalid row batch or destination planes");
    unsigned files = 0;
    for (int64_t i = 0; i < n; ++i) {
        int k = layer < 0 ? 0 : layer;
        if (layer < 0)
            while (k < r->layers && ids[i] >= r->intervals[2*k+1]) ++k;
        if (k >= r->layers || ids[i] < r->intervals[2*k] || ids[i] >= r->intervals[2*k+1])
            return error(err, RANGE, "row[%lld]=%llu outside packed interval", (long long)i,
                         (unsigned long long)ids[i]);
        if (slots[i] < 0 || slots[i] >= capacity)
            return error(err, RANGE, "destination slot[%lld]=%d out of range", (long long)i, slots[i]);
        files |= 1U << (r->files == 1 ? 0 : k);
    }
    double start = now_ms();
    memset(&r->stats, 0, sizeof(r->stats));
    Batch batch = {ids, slots, codes, scales, n, files == 3};
    for (int f = 0; f < r->files; ++f) {
        if (!(files & (1U << f))) continue;
        Pool *p = &r->pools[f];
        pthread_mutex_lock(&p->mutex);
        p->batch = batch;
        p->running = p->threads;
        ++p->generation;
        pthread_cond_broadcast(&p->go);
        pthread_mutex_unlock(&p->mutex);
    }
    for (int f = 0; f < r->files; ++f) {
        if (!(files & (1U << f))) continue;
        Pool *p = &r->pools[f];
        pthread_mutex_lock(&p->mutex);
        while (p->running) pthread_cond_wait(&p->done, &p->mutex);
        for (int i = 0; i < p->threads; ++i) {
            const Stats *s = &p->workers[i].stats;
            for (int j = 0; j < N_STATS; ++j) r->stats.value[j] += s->value[j];
            r->stats.extract_ms += s->extract_ms;
            r->stats.submit_ms += s->submit_ms;
        }
        pthread_mutex_unlock(&p->mutex);
    }
    if (wall_ms) *wall_ms = now_ms() - start;
    r->stats.value[FAILS] = n - r->stats.value[ROWS];
    r->stats.value[ROWS] = n;
    if (r->stats.value[POISON]) {
        r->poisoned = 1;
        return error(err, DRAIN_ERROR, "unable to drain AIO queue");
    }
    if (r->stats.value[FAILS])
        return error(err, IO_ERROR, "short read or I/O failure for %lld of %lld rows",
                     (long long)r->stats.value[FAILS], (long long)n);
    return OK;
}

int ssdf_fill_layer(void *handle, int layer, const uint64_t *ids, const int32_t *slots,
                    int64_t n, uint8_t *codes, uint8_t *scales, int64_t capacity,
                    double *wall_ms, ssdf_error *err) {
    Reader *r = handle;
    if (!r || layer < 0 || layer >= r->layers) return error(err, BAD_ARG, "invalid reader layer %d", layer);
    pthread_mutex_lock(&r->mutex);
    int rc = run_batch(r, layer, ids, slots, n, codes, scales, capacity, wall_ms, err);
    pthread_mutex_unlock(&r->mutex);
    return rc;
}

int ssdf_fill(void *handle, const uint64_t *ids, const int32_t *slots, int64_t n,
              uint8_t *codes, uint8_t *scales, int64_t capacity, double *wall_ms, ssdf_error *err) {
    Reader *r = handle;
    if (!r) return error(err, BAD_ARG, "missing reader");
    pthread_mutex_lock(&r->mutex);
    int rc = run_batch(r, -1, ids, slots, n, codes, scales, capacity, wall_ms, err);
    pthread_mutex_unlock(&r->mutex);
    return rc;
}

void ssdf_stats(void *handle, int64_t *counts, int64_t n) {
    Reader *r = handle;
    if (!r) return;
    pthread_mutex_lock(&r->mutex);
    if (counts && n > 0) memcpy(counts, r->stats.value, (n > N_STATS ? N_STATS : n) * sizeof(*counts));
    pthread_mutex_unlock(&r->mutex);
}

void ssdf_stats_ms(void *handle, double *times, int64_t n) {
    Reader *r = handle;
    if (!r) return;
    pthread_mutex_lock(&r->mutex);
    if (times && n > 0) times[0] = r->stats.extract_ms;
    if (times && n > 1) times[1] = r->stats.submit_ms;
    pthread_mutex_unlock(&r->mutex);
}

/* Keep the row-only native constructors used by standalone readers. */
void *ssdf_open_layout(const char *path, int threads, int qd, int io_nr, int cpu,
                       const uint64_t *iv, int layers, int width, ssdf_error *err) {
    return ssdf_open_files(&path, 1, iv, layers, threads, qd, io_nr, &cpu, width, err);
}

void *ssdf_open(const char *path, int threads, int qd, int io_nr, int cpu,
                const uint64_t *iv, int layers, ssdf_error *err) {
    return ssdf_open_layout(path, threads, qd, io_nr, cpu, iv, layers, 288, err);
}

void *ssdf_open_dual_layout(const char *a, const char *b, uint64_t base, uint64_t rows_a, uint64_t rows_b,
                            int threads, int qd, int io_nr, int cpu_a, int cpu_b, int width, ssdf_error *err) {
    const char *paths[] = {a, b};
    const uint64_t iv[] = {0, rows_a, base, base + rows_b};
    const int32_t cpus[] = {cpu_a, cpu_b};
    return ssdf_open_files(paths, 2, iv, 2, threads, qd, io_nr, cpus, width, err);
}

void *ssdf_open_dual(const char *a, const char *b, uint64_t base, uint64_t rows_a, uint64_t rows_b,
                     int threads, int qd, int io_nr, int cpu_a, int cpu_b, ssdf_error *err) {
    return ssdf_open_dual_layout(a, b, base, rows_a, rows_b, threads, qd, io_nr, cpu_a, cpu_b, 288, err);
}

int ssdf_independent_worker_opens(void *handle) {
    return handle ? 0 : EINVAL;  /* Independent from construction. */
}

void ssdf_version(char *buf, int64_t bytes) {
    if (buf && bytes > 0) snprintf(buf, (size_t)bytes, "ssd_fill row reader v3");
}
