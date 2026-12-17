// CPU pattern-repeat rules (frozen offline detector provenance
// c455af6c4fa15dd027b8388b70691df7c81af57e).
// Unsigned hashing deliberately wraps modulo 2^64. No fast-math: thresholds
// compare double(float(feature)) to the original JSON double constants.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;
constexpr int BLOCK = 64, H = 4096, MAX_EXACT_SPAN = 6000, RAW_KEEP = MAX_EXACT_SPAN + BLOCK;
constexpr int NGRAM_WINDOW = 1024, REPEAT_WINDOW = 2048, MARKER_WINDOW = 1024, DUP_WINDOW = 16, SEP_WINDOW = 256;
// Hard cap on exact() full-scan comparisons per call. The 6-point precheck
// and the tail-feasibility prune below keep every realistic fold far under
// this; the cap exists so a contrived near-repeat stream (periods one match
// short of ``need`` everywhere) cannot monopolize the single CPU
// action-queue worker. On exhaustion the rule reads as "not holding this
// block" and is re-evaluated on the next 64-token block.
constexpr int64_t EXACT_SCAN_BUDGET = int64_t(1) << 20;
constexpr size_t cumulative_capacity(int window) { return static_cast<size_t>(window + BLOCK + 1); }
static uint64_t mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

// Absolute-index circular storage; capacity includes the cumulative value at
// the left edge and the largest block that can arrive before a query.
struct Ring {
  std::vector<int64_t> a;
  int64_t end = 0;
  explicit Ring(size_t cap) : a(cap, 0) {}
  void push(int64_t x) { a[end++ % a.size()] = x; }
  int64_t at(int64_t i) const {
    if (i < std::max<int64_t>(0, end - static_cast<int64_t>(a.size())) || i >= end)
      throw std::out_of_range("ring history");
    return a[i % a.size()];
  }
  void add(int64_t x) { push(at(end - 1) + x); }
  double share(int64_t n, int w) const {
    return n < w ? std::numeric_limits<double>::quiet_NaN() : double(at(n) - at(n - w)) / w;
  }
};

struct Ngrams {
  int ng;
  int64_t m = 0;
  std::array<uint64_t, 8> context{};
  int cursor = 0;
  uint64_t rolling = 0, outgoing_weight = 1;
  static constexpr uint64_t HASH_BASE = 0x100000001B3ULL;
  // Keep the same high 40 bits as the reference. Each position links to the
  // previous position in its bucket, so no per-key queues or rehashes are needed.
  static constexpr int KEY_SHIFT = 24;
  static_assert((std::numeric_limits<uint64_t>::max() >> KEY_SHIFT) / H <= std::numeric_limits<uint32_t>::max());
  struct Entry {
    uint32_t tag;
    int32_t previous;
  };
  std::array<int32_t, H> heads;
  std::deque<Entry> history;
  // A3, A5, P, N. The 4-gram uses A3/A5/N and the 8-gram uses P.
  std::array<Ring, 4> counts;
  explicit Ngrams(int size)
      : ng(size),
        counts{Ring(size == 4 ? cumulative_capacity(NGRAM_WINDOW) : 0),
               Ring(size == 4 ? cumulative_capacity(NGRAM_WINDOW) : 0),
               Ring(size == 8 ? cumulative_capacity(NGRAM_WINDOW) : 0),
               Ring(size == 4 ? cumulative_capacity(NGRAM_WINDOW) : 0)} {
    for (int i = 1; i < ng; ++i) outgoing_weight *= HASH_BASE;
    heads.fill(-1);
    for (auto& r : counts)
      if (!r.a.empty()) r.push(0);
  }
  void push(int32_t id, int64_t answer) {
    if (m >= (int64_t(1) << 24)) throw std::length_error("pattern position limit 2^24");
    const uint64_t incoming = mix(uint64_t(id));
    // Keep all 64 bits between updates. Only the lookup key is truncated.
    rolling = (rolling - context[cursor] * outgoing_weight) * HASH_BASE + incoming;
    context[cursor] = incoming;
    if (++cursor == ng) cursor = 0;
    int64_t count = 0, d1 = 0, d2 = 0;
    // Allocate slots on demand, including the first ng - 1 positions for alignment.
    if (history.size() < H) history.emplace_back();
    if (m >= ng - 1) {
      const uint64_t key = rolling >> KEY_SHIFT;
      const auto tag = static_cast<uint32_t>(key / H);
      // For a given tag this is a rotation of key % H. Bucket and tag together
      // identify the full key even when different keys share a bucket.
      auto& head = heads[(key + mix(tag) % H) % H];
      int64_t floor = std::max<int64_t>(m - H, 0);
      if (m >= answer) floor = std::max(floor, answer);
      for (int32_t pos = head; pos >= floor;) {
        const auto& entry = history[pos % H];
        if (entry.tag == tag) {
          ++count;
          if (count == 1) d1 = m - pos;
          if (count == 2) d2 = m - pos;
          // A3/A5/N need at most five matches. P uses the two most recent.
          if (count == (ng == 4 ? 5 : 2)) break;
        }
        pos = entry.previous;
      }
      // Query before overwriting: m - H is still eligible at this position.
      history[m % H] = Entry{tag, head};
      head = static_cast<int32_t>(m);
    }
    if (ng == 4) {
      counts[0].add(count >= 3);
      counts[1].add(count >= 5);
      counts[3].add(count == 0);
    } else {
      counts[2].add(count >= 2 && std::abs(d2 - 2 * d1) <= (d1 >> 3));
    }
    ++m;
  }
};

static bool exact(const Ring& raw, int nnew, int pmin, int pmax, int copies) {
  const int64_t end = raw.end, base = std::max<int64_t>(0, end - static_cast<int64_t>(raw.a.size()));
  const int64_t b0 = end - nnew;
  int hi = std::min<int64_t>(pmax, (end - base) / copies);
  if (nnew <= 0 || hi < pmin) return false;
  int64_t budget = EXACT_SCAN_BUDGET;
  for (int p = pmin; p <= hi; ++p) {
    int need = (copies - 1) * p;
    if ((copies - 1) * pmin >= nnew) {
      bool candidate = true;
      for (int k = 0; k < 6; ++k) {
        int64_t x = b0 - int64_t(need - nnew) * k / 5;
        if (x - p < base || raw.at(x) != raw.at(x - p)) {
          candidate = false;
          break;
        }
      }
      if (!candidate) continue;
    }
    int64_t lo = std::max(b0 - need + 1, base + p), run = 0;
    for (int64_t q = lo; q < end; ++q) {
      // Tail feasibility: with every remaining position matching, the run
      // can reach at most run + (end - q) (the match at q itself plus one
      // per position after it), so below that no alert is possible for this
      // period in this block. Exact necessary condition: prunes adversarial
      // "survivor" scans (near-constant text with sparse breakers passes
      // the 6-point precheck for most periods while never reaching a full
      // run) without changing any outcome.
      if (run + (end - q) < need) break;
      if (--budget < 0) return false;
      run = raw.at(q) == raw.at(q - p) ? run + 1 : 0;
      if (q >= b0 && run >= need) return true;
    }
  }
  return false;
}

constexpr int MAX_ATOMS = 4, NUM_FEATURES = 9, MAX_FEATURE_RULES = 64;
constexpr int OP_GE = 0, OP_LE = 1;

struct FeatureAtom {
  int32_t f = 0;
  int32_t op = OP_GE;
  double thr = 0.0;
};

struct FeatureRule {
  int n_atoms = 0;
  std::array<FeatureAtom, MAX_ATOMS> atoms{};
};

struct Rules {
  // exact[0], exact[1]: pmin, pmax, copies
  std::array<int32_t, 3> exact0{{32, 500, 5}}, exact1{{32, 2000, 3}};
  int32_t run_max_threshold = 500;
  // Feature share windows in f[0]..f[8] order (from pattern.json).
  std::array<int32_t, NUM_FEATURES> feature_windows{{1024, 512, 512, 1024, 2048, 1024, 1024, 16, 256}};
  std::vector<FeatureRule> feature;
  std::vector<int32_t> persist;  // length = 2 exact + run_max + feature.size()
  int num_rules() const { return static_cast<int>(persist.size()); }
};

struct Tables {
  std::vector<int32_t> norm, chars, ws, run_char, marker, sentence_end;
  int64_t think_end;
  Rules rules;
  // A valid int32 norm ID can be INT32_MAX. Widen before adding one;
  // the bitmap's size is a count, not another signed token ID.
  size_t norm_id_span;
};

struct State {
  std::shared_ptr<const Tables> tables;
  std::array<int32_t, BLOCK> pending{};
  int n_pending = 0;
  int64_t t = 0, nx = 0, answer = -1, fired_at = -1;
  int64_t answer_raw = -1;
  int rule_idx = -1;
  bool done = false;
  bool failed = false;  // A partially computed block must never be reused.
  Ngrams n4{4}, n8{8};
  Ring raw{RAW_KEEP}, sep{cumulative_capacity(SEP_WINDOW)};
  Ring repeat{cumulative_capacity(REPEAT_WINDOW)}, marker{cumulative_capacity(MARKER_WINDOW)},
      duplicate{cumulative_capacity(DUP_WINDOW)};
  std::vector<uint8_t> seen;
  int32_t run_char = -1;
  int64_t run_len = 0, run_max = 0, sentences = 0;
  int sentence_len = 0;
  std::array<uint64_t, 4> signature;
  std::array<std::array<uint64_t, 4>, 512> sentence_history{};
  std::vector<int> streak;
  explicit State(std::shared_ptr<const Tables> tab)
      : tables(std::move(tab)), seen(tables->norm_id_span / 8 + 1, 0), streak(tables->rules.num_rules(), 0) {
    for (auto r : {&sep, &repeat, &marker, &duplicate}) r->push(0);
    signature.fill(UINT64_MAX);
  }
  void close_sentence() {
    if (sentence_len >= 4) {
      bool dup = false;
      for (int i = 0; i < std::min<int64_t>(sentences, 512); ++i) {
        int agree = 0;
        for (int k = 0; k < 4; ++k) agree += sentence_history[i][k] == signature[k];
        if (agree >= 3) {
          dup = true;
          break;
        }
      }
      sentence_history[sentences % 512] = signature;
      ++sentences;
      duplicate.add(dup);
    }
    sentence_len = 0;
    signature.fill(UINT64_MAX);
  }
  std::array<double, 9> features() const {
    if (failed) throw std::runtime_error("failed detector state; discard it");
    const auto& w = tables->rules.feature_windows;
    const int64_t sep_w = w[8];
    return {n4.counts[0].share(nx, w[0]),
            n4.counts[1].share(nx, w[1]),
            n4.counts[3].share(nx, w[2]),
            n8.counts[2].share(nx, w[3]),
            repeat.share(nx - std::max<int64_t>(answer, 0), w[4]),
            repeat.share(nx - std::max<int64_t>(answer, 0), w[5]),
            marker.share(t - std::max<int64_t>(answer_raw, 0), w[6]),
            duplicate.share(sentences, w[7]),
            double(sep.at(t) - sep.at(std::max<int64_t>(t - sep_w, 0))) /
                std::max<int64_t>(std::min<int64_t>(t, sep_w), 1)};
  }
  void block(int n) {
    // Find the answer boundary before feeding any normalized positions in
    // this block, matching the vectorized Python implementation.
    if (answer < 0 && tables->think_end >= 0) {
      int before = 0;
      for (int i = 0; i < n; ++i) {
        int32_t id = pending[i];
        if (id == tables->think_end) {
          answer = nx + before;
          break;
        }
        before += tables->norm[id] != -1;
      }
    }
    constexpr std::array<uint64_t, 4> seeds{0x51ED27, 0x9E3779, 0x7F4A7C, 0x2545F4};
    for (int i = 0; i < n; ++i) {
      if (answer_raw < 0 && answer >= 0 && pending[i] == tables->think_end) {
        answer_raw = t + i;
        std::fill(seen.begin(), seen.end(), 0);
        for (Ring* r : {&repeat, &marker, &duplicate}) {
          r->end = 0;
          r->push(0);
        }
        sentences = 0;
        sentence_len = 0;
        signature.fill(UINT64_MAX);
        for (size_t r = 0; r < tables->rules.feature.size(); ++r) {
          const auto& rule = tables->rules.feature[r];
          for (int a = 0; a < rule.n_atoms; ++a) {
            const int feature = rule.atoms[a].f;
            if (feature >= 4 && feature <= 7) {
              streak[3 + r] = 0;
              break;
            }
          }
        }
      }
      const int32_t id = pending[i], norm = tables->norm[id], ch = tables->chars[id], rc = tables->run_char[id];
      if (norm != -1) {
        n4.push(norm, answer);
        n8.push(norm, answer);
        uint8_t mask = uint8_t(1) << (norm & 7);
        repeat.add((seen[norm >> 3] & mask) != 0);
        seen[norm >> 3] |= mask;
        ++nx;
        ++sentence_len;
        uint64_t h = mix(uint64_t(norm));
        for (int k = 0; k < 4; ++k) signature[k] = std::min(signature[k], h * (seeds[k] | 1) + seeds[k]);
        if (sentence_len == 256) close_sentence();
      }
      if (tables->sentence_end[id]) close_sentence();
      raw.push(id);
      sep.add(norm == -1);
      marker.add(tables->marker[id]);
      if (rc < 0) {
        run_char = -1;
        run_len = 0;
      } else if (rc == run_char)
        run_len += ch;
      else {
        run_char = rc;
        run_len = ch;
      }
      run_max = std::max(run_max, run_len);
    }
    t += n;
    auto f = features();
    // Preserve NumPy float32 rounding followed by Python float comparison.
    for (auto& v : f) v = double(float(v));
    const Rules& rules = tables->rules;
    const int n_rules = rules.num_rules();
    std::vector<char> ok(static_cast<size_t>(n_rules), 0);
    // Evaluation order determines the first alert rule_idx (matches pattern.json).
    ok[0] = exact(raw, n, rules.exact0[0], rules.exact0[1], rules.exact0[2]);
    if (!ok[0]) ok[1] = exact(raw, n, rules.exact1[0], rules.exact1[1], rules.exact1[2]);
    ok[2] = run_max >= rules.run_max_threshold;
    for (size_t r = 0; r < rules.feature.size(); ++r) {
      const FeatureRule& fr = rules.feature[r];
      bool hold = fr.n_atoms > 0;
      for (int a = 0; hold && a < fr.n_atoms; ++a) {
        const FeatureAtom& atom = fr.atoms[a];
        const double v = f[atom.f];
        hold = atom.op == OP_GE ? (v >= atom.thr) : (v <= atom.thr);
      }
      ok[3 + r] = hold;
    }
    for (int i = 0; i < n_rules; ++i) {
      streak[i] = ok[i] ? streak[i] + 1 : 0;
      if (streak[i] >= rules.persist[i]) {
        rule_idx = i;
        fired_at = t;
        done = true;
        break;
      }
    }
  }
  void compute_pending() {
    // block() mutates several owning containers. Rollback is not safe after
    // allocation/capacity failure. Fail closed, including during finish().
    try {
      block(n_pending);
      n_pending = 0;
    } catch (...) {
      failed = true;
      throw;
    }
  }
  void push(int64_t token) {
    // Iterators can re-enter Python/native code between public preflight
    // and push(). Never index pending after a nested block failure.
    if (failed) throw std::runtime_error("failed detector state; discard it");
    if (done) return;
    if (token < 0 || token > std::numeric_limits<int32_t>::max() || uint64_t(token) >= tables->norm.size())
      throw std::out_of_range("token id");
    pending[n_pending++] = int32_t(token);
    if (n_pending == BLOCK) compute_pending();
  }
};

struct Detector {
  std::shared_ptr<Tables> tables = std::make_shared<Tables>();
  // The Python wrapper performs range-checked conversion. Direct native
  // callers must not silently truncate float/int64/unsigned lookup tables.
  using Array = py::array;
  Detector(Array norm, Array chars, Array ws, Array run_char, Array marker, Array sentence_end, int64_t think_end,
           Array exact_params, int64_t run_max_threshold, Array feature_windows, Array atom_meta, Array atom_thr,
           Array persist) {
    auto copy = [](const Array& x) {
      if (x.ndim() != 1) throw std::invalid_argument("lookup tables must be one-dimensional");
      if (!x.dtype().is(py::dtype::of<int32_t>()) || !(x.flags() & py::array::c_style))
        throw std::invalid_argument("lookup tables must be contiguous native int32 arrays");
      std::vector<int32_t> values(static_cast<size_t>(x.size()));
      // NumPy allows contiguous arrays with unaligned data pointers.
      // Copy bytes, not typed elements, to avoid undefined alignment reads.
      if (!values.empty()) std::memcpy(values.data(), x.data(), values.size() * sizeof(int32_t));
      return values;
    };
    auto require_i32 = [](const Array& x, const char* name, py::ssize_t expect_ndim) {
      if (x.ndim() != expect_ndim) throw std::invalid_argument(std::string(name) + " rank");
      if (!x.dtype().is(py::dtype::of<int32_t>()) || !(x.flags() & py::array::c_style))
        throw std::invalid_argument(std::string(name) + " must be contiguous int32");
    };
    auto require_f64 = [](const Array& x, const char* name, py::ssize_t expect_ndim) {
      if (x.ndim() != expect_ndim) throw std::invalid_argument(std::string(name) + " rank");
      if (!x.dtype().is(py::dtype::of<double>()) || !(x.flags() & py::array::c_style))
        throw std::invalid_argument(std::string(name) + " must be contiguous float64");
    };
    tables->norm = copy(norm);
    tables->chars = copy(chars);
    tables->ws = copy(ws);
    tables->run_char = copy(run_char);
    tables->marker = copy(marker);
    tables->sentence_end = copy(sentence_end);
    auto size = tables->norm.size();
    if (!size || tables->chars.size() != size || tables->ws.size() != size || tables->run_char.size() != size ||
        tables->marker.size() != size || tables->sentence_end.size() != size)
      throw std::invalid_argument("lookup table sizes");
    for (auto id : tables->norm)
      if (id < -1) throw std::invalid_argument("normalized id");
    tables->norm_id_span =
        static_cast<size_t>(int64_t(*std::max_element(tables->norm.begin(), tables->norm.end())) + 1);
    tables->think_end = think_end;

    require_i32(exact_params, "exact_params", 2);
    if (exact_params.shape(0) != 2 || exact_params.shape(1) != 3)
      throw std::invalid_argument("exact_params shape must be (2,3)");
    {
      const int32_t* ep = static_cast<const int32_t*>(exact_params.data());
      for (int i = 0; i < 2; ++i) {
        const auto* params = ep + 3 * i;
        const auto pmin = params[0], pmax = params[1], copies = params[2];
        if (pmin < 1 || pmin > pmax || copies < 2 || int64_t(pmax) * copies > MAX_EXACT_SPAN)
          throw std::invalid_argument("invalid exact[" + std::to_string(i) + "] period range, copies or history span");
        auto& dest = i == 0 ? tables->rules.exact0 : tables->rules.exact1;
        std::copy_n(params, 3, dest.begin());
      }
    }
    if (run_max_threshold < 1 || run_max_threshold > std::numeric_limits<int32_t>::max())
      throw std::invalid_argument("run_max_threshold must fit a positive int32");
    tables->rules.run_max_threshold = static_cast<int32_t>(run_max_threshold);

    require_i32(feature_windows, "feature_windows", 1);
    if (feature_windows.shape(0) != NUM_FEATURES) throw std::invalid_argument("feature_windows length");
    {
      const int32_t* fw = static_cast<const int32_t*>(feature_windows.data());
      constexpr std::array<int, NUM_FEATURES> limits{NGRAM_WINDOW,  NGRAM_WINDOW,  NGRAM_WINDOW,
                                                     NGRAM_WINDOW,  REPEAT_WINDOW, REPEAT_WINDOW,
                                                     MARKER_WINDOW, DUP_WINDOW,    SEP_WINDOW};
      for (int i = 0; i < NUM_FEATURES; ++i) {
        if (fw[i] < 1 || fw[i] > limits[i])
          throw std::invalid_argument("feature_windows[" + std::to_string(i) + "] outside retained history");
        tables->rules.feature_windows[i] = fw[i];
      }
    }

    require_i32(atom_meta, "atom_meta", 2);
    require_f64(atom_thr, "atom_thr", 2);
    const int n_feat = static_cast<int>(atom_meta.shape(0));
    if (n_feat < 1 || n_feat > MAX_FEATURE_RULES) throw std::invalid_argument("feature rule count");
    if (atom_meta.shape(1) != 1 + MAX_ATOMS * 2) throw std::invalid_argument("atom_meta shape");
    if (atom_thr.shape(0) != n_feat || atom_thr.shape(1) != MAX_ATOMS) throw std::invalid_argument("atom_thr shape");
    tables->rules.feature.assign(static_cast<size_t>(n_feat), FeatureRule{});
    {
      const int32_t* meta = static_cast<const int32_t*>(atom_meta.data());
      const double* thr = static_cast<const double*>(atom_thr.data());
      const int meta_stride = 1 + MAX_ATOMS * 2;
      for (int r = 0; r < n_feat; ++r) {
        FeatureRule& fr = tables->rules.feature[r];
        fr.n_atoms = meta[r * meta_stride];
        if (fr.n_atoms < 1 || fr.n_atoms > MAX_ATOMS) throw std::invalid_argument("feature n_atoms");
        for (int a = 0; a < fr.n_atoms; ++a) {
          int32_t f = meta[r * meta_stride + 1 + a * 2];
          int32_t op = meta[r * meta_stride + 1 + a * 2 + 1];
          if (f < 0 || f >= NUM_FEATURES) throw std::invalid_argument("feature index");
          if (op != OP_GE && op != OP_LE) throw std::invalid_argument("feature op");
          fr.atoms[a] = FeatureAtom{f, op, thr[r * MAX_ATOMS + a]};
        }
      }
    }
    require_i32(persist, "persist", 1);
    const int n_rules = 2 + 1 + n_feat;
    if (persist.shape(0) != n_rules) throw std::invalid_argument("persist length");
    tables->rules.persist.resize(static_cast<size_t>(n_rules));
    {
      const int32_t* pr = static_cast<const int32_t*>(persist.data());
      for (int i = 0; i < n_rules; ++i) {
        if (pr[i] < 1) throw std::invalid_argument("persist");
        tables->rules.persist[i] = pr[i];
      }
    }
  }
  std::shared_ptr<State> start() const { return std::make_shared<State>(tables); }
  void check(const State& s) const {
    if (s.tables.get() != tables.get()) throw std::invalid_argument("state belongs to another detector");
    if (s.failed) throw std::runtime_error("failed detector state; discard it");
  }
  void finish(State& s) const {
    check(s);
    if (!s.done && s.n_pending) s.compute_pending();
    s.n_pending = 0;
    s.done = true;
  }
  // P1: cross-request submission without cross-step buffering or reblocking.
  // The existing State::push is the only token-consumption implementation.
  py::list feed_events(const std::vector<std::shared_ptr<State>>& states, py::sequence tokens) const {
    if (states.size() != size_t(py::len(tokens))) throw std::invalid_argument("batch sizes");
    // Reject an invalid request set before mutating any valid state. A state
    // cannot have two distinct new-token slices in one decode step.
    std::unordered_set<const State*> unique;
    for (const auto& state : states) {
      if (!state) throw std::invalid_argument("state must not be None");
      check(*state);
      if (!unique.insert(state.get()).second) throw std::invalid_argument("duplicate state in feed_events");
    }
    // Convert each row under the GIL first (no iterator is obtained for an
    // already-done state), then fold natively with the GIL released: the
    // engine thread must keep getting interpreter slots while detection
    // hashes and scans. push() no-ops once a state is done, so converting a
    // full row whose request alerts mid-way changes no receipt; token ids are
    // still not prevalidated (push() range-checks each one).
    std::vector<std::vector<int64_t>> batch(states.size());
    for (size_t i = 0; i < states.size(); ++i) {
      if (states[i]->done) continue;
      try {
        for (auto id : py::cast<py::iterable>(tokens[i])) batch[i].push_back(py::cast<int64_t>(id));
      } catch (...) {
        // Only this slot is unusable, including conversion/iteration failures
        // before its first token. Other slots retain trustworthy receipts.
        states[i]->failed = true;
        throw;
      }
    }
    struct Fired {
      size_t slot;
      int64_t fired_at;
      int rule_idx;
    };
    std::vector<Fired> fired;
    std::exception_ptr error;
    {
      // Native folding (allocations, hashing, exact() scans) touches no
      // Python objects, so it must not hold the GIL.
      py::gil_scoped_release release;
      for (size_t i = 0; i < states.size() && !error; ++i) {
        State& s = *states[i];
        const bool was_done = s.done;
        try {
          for (int64_t id : batch[i]) {
            s.push(id);
            if (s.done) break;
          }
        } catch (...) {
          // Only this slot is unusable; mark fail-closed, keep earlier
          // slots' trustworthy receipts, and rethrow once the GIL is back
          // (pybind exception translation needs it).
          s.failed = true;
          error = std::current_exception();
          break;
        }
        // An input row can finish a state without an alert. Terminal state
        // alone must not fabricate an event with rule_idx == -1.
        if (!was_done && s.fired_at >= 0) fired.push_back(Fired{i, s.fired_at, s.rule_idx});
      }
    }
    if (error) std::rethrow_exception(error);
    py::list events;
    for (const auto& f : fired) events.append(py::make_tuple(f.slot, f.fired_at, f.rule_idx));
    return events;
  }
};

PYBIND11_MODULE(_pattern_native, m) {
  py::class_<State, std::shared_ptr<State>>(m, "State")
      .def_readonly("t", &State::t)
      .def_readonly("fired_at", &State::fired_at)
      .def_readonly("rule_idx", &State::rule_idx)
      .def_readonly("failed", &State::failed)
      .def_property_readonly("received", [](const State& s) {
        if (s.failed) throw std::runtime_error("failed detector state; accepted prefix unknown");
        return s.t + s.n_pending;
      });
  py::class_<Detector>(m, "Detector")
      .def(py::init<Detector::Array, Detector::Array, Detector::Array, Detector::Array, Detector::Array,
                    Detector::Array, int64_t, Detector::Array, int64_t, Detector::Array, Detector::Array,
                    Detector::Array, Detector::Array>(),
           py::arg("norm").noconvert(), py::arg("chars").noconvert(), py::arg("ws").noconvert(),
           py::arg("run_char").noconvert(), py::arg("marker").noconvert(), py::arg("sentence_end").noconvert(),
           py::arg("think_end"), py::arg("exact_params").noconvert(), py::arg("run_max_threshold"),
           py::arg("feature_windows").noconvert(), py::arg("atom_meta").noconvert(), py::arg("atom_thr").noconvert(),
           py::arg("persist").noconvert())
      .def("start", &Detector::start)
      .def("finish", &Detector::finish)
      .def("feed_events", &Detector::feed_events);
}
