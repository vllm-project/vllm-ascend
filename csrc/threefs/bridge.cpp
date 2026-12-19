// SPDX-License-Identifier: Apache-2.0
// The Python owner serializes session changes and allows only disjoint reads in parallel.
#include <KvCacheLib.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

// Optional ELF symbol from deepseek-ai/3FS#498. Stock SDKs leave it unresolved.
namespace hf3fs::kvcache::lib {
std::shared_ptr<IoBufHandle> allocateLocal(KvCacheLibClient&, size_t, uint8_t**) __attribute__((weak));
}

namespace {
using namespace hf3fs::kvcache::lib;
constexpr uint64_t timeoutUs = 15000000;
struct Session {
    std::shared_ptr<KvCacheLibClient> client;
    std::shared_ptr<KvCacheLibTable> table;
    std::unique_ptr<uint8_t[]> data;
    std::shared_ptr<IoBufHandle> registration;
    uint8_t* shared = nullptr;
    size_t capacity = 0;

    ~Session() {
        registration.reset();
        table.reset();
        if (client) client->shutdown();
    }
    void reserve(size_t bytes) {
        if (capacity >= bytes) return;
        const char* path = std::getenv("HF3FS_LOCAL_SHM_FILE");
        if (shared) throw std::runtime_error("cannot resize a published 3FS mapping");
        if (!capacity && path && *path) {
            if (allocateLocal) {
                // A small first PUT can precede a full wave of 16 x 16 MiB reads.
                constexpr size_t wave = 16UL * (16UL << 20);
                const size_t size = bytes < wave ? wave : bytes;
                uint8_t* ptr = nullptr;
                auto mr = allocateLocal(*client, size, &ptr);
                if (!mr || !ptr) throw std::runtime_error("3FS local SHM allocation failed");
                registration = std::move(mr);
                shared = ptr;
                capacity = size;
                return;
            }
            std::fprintf(stderr, "ThreeFS: SDK lacks allocateLocal, using registered RDMA buffers\n");
        }
        auto next = std::make_unique<uint8_t[]>(bytes);
        auto mr = client->register_io_buf(next.get(), bytes, 0);
        if (!mr) throw std::runtime_error("3FS host registration failed");
        registration = std::move(mr);
        data = std::move(next);
        capacity = bytes;
    }
};
BlobKey blob(const char* name) {
    SmallBytesKey key(reinterpret_cast<const uint8_t*>(name), std::strlen(name));
    return {key, key, 0}; // Each whole-block object is an independent tree.
}
template<class F>
int checked(F fn) noexcept {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ThreeFS: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "ThreeFS: unknown SDK exception\n");
    }
    return -1;
}
} // namespace
extern "C" {
int three_open(const char* config, const char* table, Session** out) {
    return checked([&] {
        static std::once_flag once;
        std::call_once(once, [] { hf3fs::kvcache::lib::init(); });
        auto s = std::make_unique<Session>();
        auto c = KvCacheLibClient::createFromMgmtd(config, RuntimeConfigType::KVCACHE, std::nullopt);
        if (!c) throw std::runtime_error(c.error().describe());
        s->client = c.value();
        auto t = s->client->open_table(table);
        if (!t) throw std::runtime_error(t.error().describe());
        s->table = t.value();
        *out = s.release();
    });
}
void three_close(Session* s) { delete s; }

int three_check(Session* s, const char** names, size_t n, int* hits) {
    return checked([&] {
        std::vector<BlobKey> keys;
        for (size_t i = 0; i < n; ++i) keys.push_back(blob(names[i]));
        auto results = s->table->check(keys.data(), n, timeoutUs);
        if (results.size() != n) throw std::runtime_error("short check response");
        for (size_t i = 0; i < n; ++i) {
            if (!results[i] && describeErrorCode(results[i].error().code()).find("ChunkNotFound") == std::string::npos)
                throw std::runtime_error(results[i].error().describe());
            hits[i] = results[i] ? 1 : 0;
        }
    });
}
int three_buffer(Session* s, size_t bytes, void** ptr) {
    return checked([&] {
        s->reserve(bytes);
        *ptr = s->shared ? s->shared : s->data.get();
    });
}
int three_transfer(Session* s, const char* name, size_t offset, size_t bytes, int put) {
    return checked([&] {
        if (!bytes || offset >= s->capacity || bytes > s->capacity - offset) throw std::runtime_error("bad transfer size");
        auto buf = bytes == s->capacity ? s->registration : s->client->sub_slice(*s->registration, offset, bytes);
        if (!buf) throw std::runtime_error("invalid host buffer slice");
        if (put) {
            WriteRequest op;
            op.key = blob(name);
            op.dataLength = bytes;
            op.buf = buf;
            auto r = s->table->write(&op, 1, timeoutUs);
            if (r.size() != 1) throw std::runtime_error("short write response");
            if (!r[0].isOK()) throw std::runtime_error(r[0].describe());
        } else {
            ReadRequest op;
            op.key = blob(name);
            op.dataLength = bytes;
            op.buf = buf;
            auto r = s->table->read(&op, 1, ReadOptions::withTimeout(timeoutUs));
            if (r.size() != 1) throw std::runtime_error("short read response");
            if (!r[0]) throw std::runtime_error(r[0].error().describe());
            if (r[0]->dataLength != bytes) throw std::runtime_error("KV size mismatch");
        }
    });
}
int three_io(Session* s, const char* name, size_t bytes, int put) {
    return three_transfer(s, name, 0, bytes, put);
}
}
