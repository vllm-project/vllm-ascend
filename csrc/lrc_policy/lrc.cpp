// SPDX-License-Identifier: Apache-2.0
// CPU-only LRC state shared by Python and native graph admission; mutex protected.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <mutex>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <numeric>
#include <limits>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace py = pybind11;
using Id = int64_t;
using Counts = std::vector<std::pair<Id, Id>>;

template <typename T>
T read_scalar(const void* ptr) {
  T value;
  std::memcpy(&value, ptr, sizeof(T));
  return value;
}

struct Layer {
  std::vector<Id> freq, last;
  std::vector<float> ema;
  std::vector<double> router;
  std::deque<Counts> queue;
  Id step = 0;
  explicit Layer(Id n) : freq(n, 0), last(n, -1), ema(n, 0), router(n, 0) {}
};

class Policy {
  Id experts_, window_;
  double beta_, recent_, ema_weight_, router_weight_, age_weight_;
  bool scalar_f32_;
  std::vector<Layer> layers_;

  Layer& layer(Id i) {
    if (i < 0) i += static_cast<Id>(layers_.size());
    if (i < 0 || i >= static_cast<Id>(layers_.size())) throw py::index_error("layer index out of range");
    return layers_[i];
  }
  Id expert(Id i) const {
    if (i < 0) i += experts_;
    if (i < 0 || i >= experts_) throw py::index_error("expert index out of range");
    return i;
  }
  void trim(Layer& s) {
    while (static_cast<Id>(s.queue.size()) > window_) {
      for (auto [e, count] : s.queue.front()) s.freq[e] -= count;
      s.queue.pop_front();
    }
  }
  double score(const Layer& s, Id e) const {
    Id age = s.last[e] < 0 ? 0 : s.step - s.last[e];
    if (scalar_f32_) {
      // NumPy 2 weak Python-scalar promotion, matching hotness().
      float value = static_cast<float>(recent_ * s.freq[e]) + static_cast<float>(ema_weight_) * s.ema[e];
      value = value + static_cast<float>(router_weight_ * s.router[e]);
      value = value - static_cast<float>(age_weight_ * age);
      return value;
    }
    return recent_ * s.freq[e] + ema_weight_ * static_cast<double>(s.ema[e]) + router_weight_ * s.router[e] -
           age_weight_ * age;
  }

 public:
  std::recursive_mutex state_mutex;
  Policy(Id layers, Id experts, Id window, double beta, double recent, double ema_weight, double router_weight,
         double age_weight, bool scalar_f32)
      : experts_(experts),
        window_(window),
        beta_(beta),
        recent_(recent),
        ema_weight_(ema_weight),
        router_weight_(router_weight),
        age_weight_(age_weight),
        scalar_f32_(scalar_f32) {
    if (layers < 1 || experts < 1 || window < 1 || !(beta >= 0 && beta < 1))
      throw py::value_error("Invalid LRC dimensions or EMA beta");
    for (Id i = 0; i < layers; ++i) layers_.emplace_back(experts);
  }
  Id add_layer() {
    std::lock_guard<std::recursive_mutex> lock(state_mutex);
    layers_.emplace_back(experts_);
    return static_cast<Id>(layers_.size()) - 1;
  }
  Id num_layers() const { return layers_.size(); }
  Id step(Id idx) { std::lock_guard<std::recursive_mutex> lock(state_mutex); return layer(idx).step; }

  std::unordered_set<Id> observe_values(Id idx, const std::vector<std::vector<Id>>& rows,
                                        const std::vector<std::vector<double>>& scores, bool has_scores) {
    std::lock_guard<std::recursive_mutex> state_lock(state_mutex);
    auto& s = layer(idx);
    std::unordered_set<Id> unique;
    for (size_t r = 0; r < rows.size(); ++r) {
      const auto& row = rows[r];
      ++s.step;
      for (auto& v : s.ema) v = v * static_cast<float>(beta_);
      Counts counts;
      for (Id e : row) {
        if (e < 0 || e >= experts_) continue;
        unique.insert(e);
        auto found = std::find_if(counts.begin(), counts.end(), [e](const auto& v) { return v.first == e; });
        if (found == counts.end()) {
          counts.emplace_back(e, 1);
          s.ema[e] = s.ema[e] + static_cast<float>(1.0 - beta_);
        } else {
          ++found->second;
        }
        ++s.freq[e];
        s.last[e] = s.step;
      }
      s.queue.push_back(counts);
      // Match the reference's error ordering (state is already updated).
      if (has_scores) {
        if (r >= scores.size()) throw py::index_error("router score row missing");
        if (scores[r].size() != row.size()) throw py::value_error("router score width does not match topk ID width");
        for (size_t c = 0; c < row.size(); ++c) {
          Id e = row[c];
          if (e >= 0 && e < experts_) s.router[e] = scores[r][c];
        }
      }
      trim(s);
    }
    return unique;
  }

  std::unordered_set<Id> observe(Id idx, const std::vector<std::vector<Id>>& rows, const py::object& score_obj) {
    bool has_scores = !score_obj.is_none();
    auto scores = has_scores ? score_obj.cast<std::vector<std::vector<double>>>() : std::vector<std::vector<double>>{};
    return observe_values(idx, rows, scores, has_scores);
  }

  std::unordered_set<Id> observe_global(Id idx, const std::vector<Id>& counts, const py::object& score_obj) {
    if (static_cast<Id>(counts.size()) != experts_) throw py::value_error("global_counts has wrong shape");
    for (auto v : counts)
      if (v < 0) throw py::value_error("global_counts must be non-negative");
    bool has_scores = !score_obj.is_none();
    std::vector<float> scores;
    if (has_scores) {
      scores = score_obj.cast<std::vector<float>>();
      if (scores.size() != counts.size()) throw py::value_error("global_router_score has wrong shape");
    }
    std::lock_guard<std::recursive_mutex> state_lock(state_mutex);
    auto& s = layer(idx);
    ++s.step;
    Counts snapshot;
    std::unordered_set<Id> active;
    for (Id e = 0; e < experts_; ++e) {
      s.ema[e] = s.ema[e] * static_cast<float>(beta_);
      float increment = static_cast<float>(counts[e]) * static_cast<float>(1.0 - beta_);
      s.ema[e] = s.ema[e] + increment;
      if (counts[e]) {
        active.insert(e);
        snapshot.emplace_back(e, counts[e]);
        s.freq[e] += counts[e];
        s.last[e] = s.step;
        if (has_scores) s.router[e] = scores[e];
      }
    }
    s.queue.push_back(snapshot);
    trim(s);
    return active;
  }

  std::vector<Id> choose(Id idx, const std::vector<Id>& residents, const std::unordered_set<Id>& protected_ids,
                         Id count) {
    if (count < 0) throw py::value_error("victim count must be >= 0");
    if (!count) return {};
    std::lock_guard<std::recursive_mutex> state_lock(state_mutex);
    const auto& s = layer(idx);
    std::vector<std::tuple<double, Id, Id>> keys;
    for (Id e : residents) {
      if (!protected_ids.count(e)) keys.emplace_back(score(s, expert(e)), s.last[expert(e)], e);
    }
    std::stable_sort(keys.begin(), keys.end());
    std::vector<Id> result;
    for (Id i = 0; i < std::min(count, static_cast<Id>(keys.size())); ++i) result.push_back(std::get<2>(keys[i]));
    return result;
  }
  double hotness(Id idx, Id e) { std::lock_guard<std::recursive_mutex> lock(state_mutex); return score(layer(idx), expert(e)); }
  std::vector<float> hotness_array(Id idx) {
    std::lock_guard<std::recursive_mutex> state_lock(state_mutex);
    const auto& s = layer(idx);
    std::vector<float> result(experts_);
    for (Id e = 0; e < experts_; ++e) {
      float last = static_cast<float>(s.last[e]);
      float age = last < 0 ? 0 : static_cast<float>(s.step) - last;
      float value =
          static_cast<float>(recent_) * static_cast<float>(s.freq[e]) + static_cast<float>(ema_weight_) * s.ema[e];
      value = value + static_cast<float>(router_weight_) * static_cast<float>(s.router[e]);
      result[e] = value - static_cast<float>(age_weight_) * age;
    }
    return result;
  }
  void seed(Id idx, Id eid, Id freq, double weight) {
    std::lock_guard<std::recursive_mutex> state_lock(state_mutex);
    auto& s = layer(idx);
    Id e = expert(eid);
    s.freq[e] = freq;
    s.router[e] = weight;
    s.last[e] = s.step;
  }
  py::dict snapshot(Id idx) {
    std::lock_guard<std::recursive_mutex> state_lock(state_mutex);
    const auto& s = layer(idx);
    py::dict d;
    d["freq"] = s.freq;
    d["ema"] = s.ema;
    d["router_score"] = s.router;
    d["last_used"] = s.last;
    d["step"] = s.step;
    d["recent_queue"] = s.queue;
    return d;
  }
};

#ifdef __linux__
#include "native_dispatch.h"
#endif

PYBIND11_MODULE(_vllm_ascend_lrc, m) {
#ifdef __linux__
  m.attr("native_dispatch_api_version") = 1;
  py::class_<NativePlan>(m, "NativePlan")
      .def_readonly("mapping", &NativePlan::mapping).def_readonly("loads", &NativePlan::loads)
      .def_readonly("cpu_ids", &NativePlan::ids).def_readonly("cpu_weights", &NativePlan::weights);
  py::class_<NativeHostPlanner, std::shared_ptr<NativeHostPlanner>>(m, "NativeHostPlanner")
      .def(py::init<Id, Id, Id, Id, Id, Id, Policy*, std::vector<double>, Id, Id>(),
           py::arg("experts"), py::arg("slots"), py::arg("layer"), py::arg("numerator"),
           py::arg("denominator"), py::arg("max_transfers"),
           py::arg("lrc"), py::arg("scores"), py::arg("npu_fixed_cost") = 0,
           py::arg("cpu_extra_cost") = -1, py::keep_alive<1, 8>())
      .def("plan", &NativeHostPlanner::plan)
      .def("plan_prefetch", &NativeHostPlanner::plan_prefetch)
      .def("prepare_prefetch", &NativeHostPlanner::prepare_prefetch)
      .def("prepare", &NativeHostPlanner::prepare);
  m.attr("NATIVE_CPU_MAX_CHANNELS") = NativeCpuDispatcher::kMaxChannels;
  py::class_<NativeCpuDispatcher>(m, "NativeCpuDispatcher")
      .def(py::init<py::object, uintptr_t, uintptr_t, int, int>())
      .def("configure_dma", &NativeCpuDispatcher::configure_dma)
      .def("add_dma_layer", &NativeCpuDispatcher::add_dma_layer)
      .def("bind_dma_channel", &NativeCpuDispatcher::bind_dma_channel)
      .def("dma_stats", &NativeCpuDispatcher::dma_stats)
      .def("set_dma_capture", &NativeCpuDispatcher::set_dma_capture, py::call_guard<py::gil_scoped_release>())
      .def("dma_timings", &NativeCpuDispatcher::dma_timings)
      .def("add", &NativeCpuDispatcher::add, py::arg("flag"), py::arg("cpu"), py::arg("task"),
           py::arg("ids"), py::arg("weights"), py::arg("mapping"), py::arg("ready"), py::arg("weight_ready"),
           py::arg("tokens"), py::arg("topk"), py::arg("layer"), py::arg("id_size"), py::arg("map_size"),
           py::arg("planner"), py::arg("active_rows") = 0)
      .def("demand_stats", &NativeCpuDispatcher::demand_stats)
      .def("add_prefetch", &NativeCpuDispatcher::add_prefetch)
      .def("add_prefetch_after", &NativeCpuDispatcher::add_prefetch_after)
      .def("add_prefetch_for_generation", &NativeCpuDispatcher::add_prefetch_for_generation)
      .def("prefetch_stats", &NativeCpuDispatcher::prefetch_stats)
      .def("stats", &NativeCpuDispatcher::stats)
      .def("close", &NativeCpuDispatcher::close, py::call_guard<py::gil_scoped_release>());
#endif
  m.attr("api_version") = 3;
  py::class_<Policy>(m, "Policy")
      .def(py::init<Id, Id, Id, double, double, double, double, double, bool>())
      .def("add_layer", &Policy::add_layer)
      .def("num_layers", &Policy::num_layers)
      .def("step", &Policy::step)
      .def("observe", &Policy::observe)
      .def("observe_global", &Policy::observe_global)
      .def("choose", &Policy::choose)
      .def("hotness", &Policy::hotness)
      .def("hotness_array", &Policy::hotness_array)
      .def("seed", &Policy::seed)
      .def("snapshot", &Policy::snapshot);
}
