// The v5 solver for many threads.
//
// A superstep moves a band of the nearest frontier vertices inside at once, then propagates windows
// in substeps. Within a step the threads read frozen distances and lists, and sort their output by
// the thread that owns its target. After a barrier each owner merges its part without locks.
//
// The thread count and the schedule cannot change the result. In one step a list receives at most
// one chain at its front (as a left child), one at its back (as a right child) or one window (from
// the vertex it faces); distances take a minimum; all other decisions depend on counts alone.
#pragma once
#include "geo_v5_1t.hpp"

namespace geo_v5 {

inline constexpr int32_t kMaxBandVerts = 2048;
inline constexpr int32_t kTailCarryThresh = 128;  // fewer half-edges wait for the next superstep
inline constexpr int32_t kStealBlock = 16;

enum class TaskKind : uint8_t { kDone, kActivateBand, kReemitSaddles, kPropSubstep };

// As solve_1t_impl, with threads in [1, kMaxThreads]. Throws std::bad_alloc when a thread ran out
// of memory, and std::system_error when one could not be started.
template <bool KeepPaths>
void solve_mt_impl(const PreprocessedMesh& pm, const int32_t* sources, int32_t source_count,
	int32_t threads, bool enable_case56, double* out_dist_old, int32_t* links, RecordArena* records,
	Stats& stats) {
	const int32_t T = threads;
	const auto owner_v = [T](int32_t v) { return (v >> 4) % T; };
	const auto owner_e = [T](int32_t e) { return (e >> 4) % T; };

	SolverV5Base<KeepPaths> s(pm, enable_case56, records, links);
	auto& state = s.state_;
	auto& heap = s.heap_;
	ChunkArena8 arena;
	std::vector<WorkerCtx> ctx(T);
	for (WorkerCtx& w : ctx) w.recorder.arena = records;
	const auto store_of = [&](WorkerCtx& w) { return SegChunkStore8{&arena, &w.free_chunks}; };

	// Written between steps only, by the last thread to arrive at sync_end.
	TaskKind task = TaskKind::kDone;
	std::vector<int32_t> band, reemit, ready;  // what each kind of step works on
	// Shorter than most edges even if a mesh has long thin triangles, unlike the mean edge length.
	const double min_delta = 0.25 * pm.p10_edge_len, max_delta = 3.5 * pm.p10_edge_len;
	double cur_delta = 1.8 * pm.p10_edge_len;
	int64_t superstep_reemits = 0, superstep_substeps = 0, last_band_sz = 0;

	std::vector<uint8_t> in_reemit(pm.nv, 0);
	std::atomic<int32_t> work_cursor{0};
	std::atomic<bool> failed{false};
	SpinBarrier sync_mid(T), sync_end(T);

	// Every thread must reach every barrier, so no exception may leave a step.
	const auto guarded = [&](const auto& part) noexcept {
		try {
			part();
		} catch (...) {
			failed.store(true, std::memory_order_relaxed);
		}
	};
	const auto enqueue = [&](std::vector<int32_t>& out, int32_t h) {
		if (s.in_queue_[h]) return;
		s.in_queue_[h] = 1;
		out.push_back(h);
	};

	// ---- Producers: read shared state, write to their own outputs only.

	const auto emit_saddle_windows = [&](WorkerCtx& w, int32_t v) {
		SegChunkStore8 store = store_of(w);
		for (int32_t i = pm.nbr_start[v]; i < pm.nbr_start[v + 1]; ++i) {
			const auto [nb, len] = pm.nbrs[i];
			const double d = s.dist_[v] + len;
			if (d < s.dist_[nb]) w.vtx_out[owner_v(nb)].push_back({nb, d, s.vertex_link(v)});
		}
		for (int32_t i = pm.spoke_start[v]; i < pm.spoke_start[v + 1]; ++i) {
			const int32_t facing = pm.next_he(pm.spokes[i]);
			if (pm.hinges[facing].v_top < 0) continue;
			EdgeList made;
			s.append_one(store, w, made, v, facing);
			w.emit_out[owner_e(facing)].push_back({facing, made.head, made.tail});
		}
	};
	const auto for_share = [T](const std::vector<int32_t>& items, int32_t id, const auto& visit) {
		const int64_t n = int64_t(items.size());
		for (int64_t i = n * id / T, end = n * (id + 1) / T; i < end; ++i) visit(items[i]);
	};
	const auto activate = [&](WorkerCtx& w, int32_t v) {
		for (int32_t i = pm.nbr_start[v]; i < pm.nbr_start[v + 1]; ++i) {
			const int32_t nb = pm.nbrs[i].v;
			std::atomic_ref<uint8_t> nb_state(state[nb]);
			uint8_t expected = kUnvisited;
			if (nb_state.load(std::memory_order_relaxed) == kUnvisited &&
				nb_state.compare_exchange_strong(expected, kFrontier, std::memory_order_relaxed))
				w.heap_updates.push_back({nb, kInf, kNoLink});
		}
		if (pm.bends[v]) emit_saddle_windows(w, v);
		for (int32_t i = pm.inc_he_start[v]; i < pm.inc_he_start[v + 1]; ++i) {
			const int32_t h = pm.inc_hes[i];
			if (s.lists_[h].head >= 0) w.cand_ready[owner_e(h)].push_back(h);
		}
	};
	// Needs the states that activate leaves behind.
	const auto discover_opposite = [&](WorkerCtx& w, int32_t v) {
		for (int32_t i = pm.opp_start[v]; i < pm.opp_start[v + 1]; ++i) {
			const auto& oe = pm.opps[i];
			if (oe.opp_v < 0 || state[oe.opp_v] == kUnvisited) continue;
			// v itself may just have emitted onto h0.
			if (pm.bends[v] || s.lists_[oe.h0].head >= 0) w.cand_ready[owner_e(oe.h0)].push_back(oe.h0);
			if (s.lists_[oe.h1].head >= 0) w.cand_ready[owner_e(oe.h1)].push_back(oe.h1);
		}
	};
	const auto propagate_blocks = [&](WorkerCtx& w) {
		SegChunkStore8 store = store_of(w);
		const int32_t n = int32_t(ready.size());
		for (int32_t at; (at = work_cursor.fetch_add(kStealBlock, std::memory_order_relaxed)) < n;) {
			for (const int32_t end = std::min(at + kStealBlock, n); at < end; ++at) {
				const Hinge& g = pm.hinges[ready[at]];
				const auto [d, link, left, right] = s.propagate(store, w, ready[at]);
				if (d < s.dist_[g.v_top]) w.vtx_out[owner_v(g.v_top)].push_back({g.v_top, d, link});
				if (left.head >= 0)
					w.left_out[owner_e(g.e_left)].push_back({g.e_left, left.head, left.tail});
				if (right.head >= 0)
					w.right_out[owner_e(g.e_right)].push_back({g.e_right, right.head, right.tail});
			}
		}
	};

	// ---- Owners: take what producers p = 0 .. T - 1 have for them.

	// Record numbers depend on the schedule, the half-edges in them do not.
	const auto link_rank = [&](int32_t link) { return link < 0 ? link : records->at(link).half; };
	const auto merge_vtx_updates = [&](int32_t id) {
		WorkerCtx& w = ctx[id];
		for (int32_t p = 0; p < T; ++p) {
			auto& in = ctx[p].vtx_out[id];
			for (const auto& [v, d, link] : in) {
				if (s.improve(v, d, link)) {
					if (state[v] == kFrontier) w.heap_updates.push_back({v, d, link});
					else if (state[v] == kInside && pm.bends[v] && !in_reemit[v])
						in_reemit[v] = 1, w.reemit_saddles.push_back(v);
				} else if constexpr (KeepPaths) {
					// Producers send strict improvements only, so this is a tie within the step.
					int32_t& best = links[pm.new_to_old_v[v]];
					if (d == s.dist_[v] && link_rank(link) < link_rank(best)) best = link;
				}
			}
			in.clear();
		}
	};
	const auto merge_chains = [&](int32_t id, auto out, bool to_front) {
		WorkerCtx& w = ctx[id];
		SegChunkStore8 store = store_of(w);
		for (int32_t p = 0; p < T; ++p) {
			auto& in = (ctx[p].*out)[id];
			for (const auto& [h, head, tail] : in) {
				if (to_front) prepend_chain(store, s.lists_[h], {head, tail});
				else append_chain(store, s.lists_[h], {head, tail});
				if (s.touches_inside(h)) enqueue(w.next_ready, h);
			}
			in.clear();
		}
	};
	const auto merge_candidates = [&](int32_t id) {
		for (int32_t p = 0; p < T; ++p) {
			auto& in = ctx[p].cand_ready[id];
			for (const int32_t h : in)
				if (s.lists_[h].head >= 0) enqueue(ctx[id].next_ready, h);
			in.clear();
		}
	};

	// ---- Between steps, by one thread.

	const auto start_superstep = [&] {
		if (superstep_reemits * 25 > last_band_sz) cur_delta *= 0.65;
		else if (superstep_reemits * 100 < last_band_sz && last_band_sz < 1024) cur_delta *= 1.15;
		cur_delta = std::clamp(cur_delta, min_delta, max_delta);
		const int32_t hsz = heap.size(), target_k = std::clamp(hsz / 2, 64, kMaxBandVerts);
		const double limit = heap.top_key() + cur_delta;
		band.clear();
		while (!heap.empty() && int32_t(band.size()) < target_k && heap.top_key() <= limit) {
			const int32_t v = heap.pop_min();
			state[v] = kInside;
			band.push_back(v);
		}
		last_band_sz = int64_t(band.size());
		superstep_reemits = superstep_substeps = 0;
		++ctx[0].st.supersteps;
		ctx[0].st.vertex_pops += last_band_sz;
		task = TaskKind::kActivateBand;
	};
	const auto plan = [&] {
		if (task == TaskKind::kReemitSaddles) reemit.clear();
		if (task == TaskKind::kPropSubstep) ready.clear();
		for (WorkerCtx& w : ctx) {
			for (const VtxUpdate& u : w.heap_updates)
				if (s.dist_[u.v] < kInf) heap.push_or_decrease(u.v, s.dist_[u.v]);
			for (const int32_t v : w.reemit_saddles) in_reemit[v] = 0, reemit.push_back(v);
			ready.insert(ready.end(), w.next_ready.begin(), w.next_ready.end());
			w.heap_updates.clear(), w.reemit_saddles.clear(), w.next_ready.clear();
		}
		const bool carry = superstep_substeps > 0 && int32_t(ready.size()) < kTailCarryThresh;
		if (!reemit.empty()) {
			superstep_reemits += int64_t(reemit.size());
			ctx[0].st.reemits += int64_t(reemit.size());
			task = TaskKind::kReemitSaddles;
		} else if (!ready.empty() && (!carry || heap.empty())) {
			++superstep_substeps, ++ctx[0].st.par_substeps;
			work_cursor.store(0, std::memory_order_relaxed);
			task = TaskKind::kPropSubstep;
		} else if (!heap.empty()) {
			start_superstep();
		} else {
			task = TaskKind::kDone;
		}
	};
	const auto on_step_end = [&] {
		if (!failed.load(std::memory_order_relaxed)) guarded(plan);
		if (failed.load(std::memory_order_relaxed)) task = TaskKind::kDone;
	};

	const auto work = [&](int32_t id) {
		WorkerCtx& w = ctx[id];
		while (task != TaskKind::kDone) {
			switch (task) {
			case TaskKind::kActivateBand:
				guarded([&] { for_share(band, id, [&](int32_t v) { activate(w, v); }); });
				sync_mid.arrive_and_wait();
				guarded([&] { for_share(band, id, [&](int32_t v) { discover_opposite(w, v); }); });
				sync_mid.arrive_and_wait();
				guarded([&] {
					merge_vtx_updates(id);
					merge_chains(id, &WorkerCtx::emit_out, false);
					merge_candidates(id);
				});
				break;
			case TaskKind::kReemitSaddles:
				guarded([&] { for_share(reemit, id, [&](int32_t v) { emit_saddle_windows(w, v); }); });
				sync_mid.arrive_and_wait();
				guarded([&] {
					merge_vtx_updates(id);
					merge_chains(id, &WorkerCtx::emit_out, false);
				});
				break;
			case TaskKind::kPropSubstep:
				guarded([&] { propagate_blocks(w); });
				sync_mid.arrive_and_wait();
				// All left children first: how windows fill chunks must not depend on the producers.
				guarded([&] {
					merge_vtx_updates(id);
					merge_chains(id, &WorkerCtx::left_out, true);
					merge_chains(id, &WorkerCtx::right_out, false);
				});
				break;
			case TaskKind::kDone: break;
			}
			sync_end.arrive_and_wait(on_step_end);
		}
	};

	// Seeds before any thread starts.
	const std::vector<int32_t> roots = s.mark_sources(sources, source_count);
	SegChunkStore8 seed_store = store_of(ctx[0]);
	for (const int32_t v : roots) {
		for (int32_t i = pm.nbr_start[v]; i < pm.nbr_start[v + 1]; ++i) {
			const auto [nb, len] = pm.nbrs[i];
			s.improve(nb, len, s.vertex_link(v));
			if (state[nb] == kInside) continue;
			state[nb] = kFrontier;
			heap.push_or_decrease(nb, s.dist_[nb]);
		}
		for (int32_t i = pm.spoke_start[v]; i < pm.spoke_start[v + 1]; ++i) {
			const int32_t facing = pm.next_he(pm.spokes[i]);
			if (pm.hinges[facing].v_top < 0) continue;
			s.append_one(seed_store, ctx[0], s.lists_[facing], v, facing);
			if (s.touches_inside(facing)) enqueue(ready, facing);
		}
	}
	plan();

	std::atomic<int32_t> gate{0};  // 1: work, -1: some thread could not be started
	{
		std::vector<std::jthread> pool;
		try {
			pool.reserve(T);
			for (int32_t id = 1; id < T; ++id)
				pool.emplace_back([&, id] {
					gate.wait(0);
					if (gate.load() > 0) work(id);
				});
		} catch (...) {
			gate = -1;
			gate.notify_all();
			throw;
		}
		gate = 1;
		gate.notify_all();
		work(0);
	}
	if (failed) throw std::bad_alloc();
	for (const WorkerCtx& w : ctx) stats += w.st;
	s.export_distances(out_dist_old);
}

}
