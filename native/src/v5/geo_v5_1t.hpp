// The v5 solver for one thread, and what it shares with the one for many.
//
// A wavefront takes vertices in order of distance. Windows cross an edge as soon as one of its ends
// is inside; until then they wait in the list of the edge. Distances may still shrink afterwards;
// a vertex where geodesics bend then emits again.
#pragma once
#include <utility>

#include "geo_v5_propagate.hpp"

namespace geo_v5 {

enum : uint8_t { kUnvisited = 0, kFrontier = 1, kInside = 2 };  // state of a vertex

// Puts the non-empty chain c before the windows of list.
template <class Store>
inline void prepend_chain(Store& store, EdgeList& list, EdgeList c) {
	store.at(c.tail).next = list.head;
	if (list.tail < 0) list.tail = c.tail;
	list.head = c.head;
}

// Puts the non-empty chain c after the windows of list. A single chunk moves into the last one of
// the list when it fits.
template <class Store>
inline void append_chain(Store& store, EdgeList& list, EdgeList c) {
	if (list.tail < 0) {
		list = c;
		return;
	}
	Chunk8& to = store.at(list.tail);
	const Chunk8& from = store.at(c.head);
	if (c.head != c.tail || to.count + from.count > 8) {
		to.next = c.head, list.tail = c.tail;
		return;
	}
	const int32_t at = to.count, n = from.count;
	const auto move = [&](auto* column, const auto* source) { std::copy_n(source, n, column + at); };
	move(to.lo, from.lo), move(to.hi, from.hi), move(to.px, from.px), move(to.py, from.py);
	move(to.d, from.d), move(to.link, from.link), move(to.flags, from.flags);
	to.count = at + n;
	store.release(c.head);
}

template <bool KeepPaths>
struct SolverV5Base {
	const PreprocessedMesh& pm_;
	const bool case56_;
	RecordArena* const records_;
	int32_t* const links_;  // by old vertex
	std::vector<double> dist_;
	std::vector<uint8_t> state_, in_queue_;  // by vertex, by half-edge
	std::vector<EdgeList> lists_;            // windows by half-edge
	IndexedHeap4 heap_;                      // frontier vertices by distance

	SolverV5Base(const PreprocessedMesh& pm, bool case56, RecordArena* records, int32_t* links)
		: pm_(pm), case56_(case56), records_(records), links_(links), dist_(pm.nv, kInf),
		state_(pm.nv, kUnvisited), in_queue_(pm.nh, 0), lists_(pm.nh) {
		heap_.init(pm.nv);
		if constexpr (KeepPaths) std::fill_n(links_, pm.nv, kNoLink);
	}

	// Returns the sources in new indices, all of them inside.
	std::vector<int32_t> mark_sources(const int32_t* sources, int32_t count) {
		std::vector<int32_t> marked(count);
		for (int32_t i = 0; i < count; ++i) {
			const int32_t s = marked[i] = pm_.old_to_new_v[sources[i]];
			dist_[s] = 0.0, state_[s] = kInside;
			if constexpr (KeepPaths) links_[sources[i]] = kNoLink;
		}
		return marked;
	}

	bool improve(int32_t v, double d, [[maybe_unused]] int32_t link) {
		if (!(d < dist_[v])) return false;
		dist_[v] = d;
		if constexpr (KeepPaths) links_[pm_.new_to_old_v[v]] = link;
		return true;
	}

	bool touches_inside(int32_t h) const {
		const Hinge& g = pm_.hinges[h];
		return state_[g.v_left] == kInside || state_[g.v_right] == kInside;
	}
	int32_t vertex_link(int32_t v) const { return -1 - pm_.new_to_old_v[v]; }
	int32_t old_half(int32_t h) const { return KeepPaths && h >= 0 ? pm_.new_to_old_h[h] : -1; }

	// Appends to list the window that covers all of the edge facing pseudo-source v.
	template <class Store>
	void append_one(Store& store, WorkerCtx& w, EdgeList& list, int32_t v, int32_t facing) {
		const BackApex& from = pm_.back_apex[facing];
		Chunk8Builder<Store, KeepPaths> cb{store, &w.recorder, list};
		cb.push(0.0, pm_.hinges[facing].len, from.cx, from.cy, dist_[v], kLoApex | kHiApex,
			old_half(facing), vertex_link(v));
		list = cb.list;
		++w.st.windows_created;
	}

	struct Propagated {
		double d;  // of the apex
		int32_t link;
		EdgeList left, right;  // for e_left and e_right
	};
	// Takes all windows of half-edge h, of which there must be some, through the face ahead.
	template <class Store>
	Propagated propagate(Store& store, WorkerCtx& w, int32_t h) {
		const Hinge& g = pm_.hinges[h];
		const int32_t head = std::exchange(lists_[h], EdgeList{}).head;
		in_queue_[h] = 0;
		++w.st.list_pops;
		Chunk8Builder<Store, KeepPaths> left{store, &w.recorder}, right{store, &w.recorder};
		Propagated out;
		VtpKernels::propagate_chain_pure<KeepPaths>(store, w.cur, w.idx_l, w.idx_r, w.st, head, g,
			pm_.back_apex[h], dist_[g.v_left], dist_[g.v_right], dist_[g.v_top], case56_, out.d,
			out.link, left, right, old_half(g.e_left), old_half(g.e_right), &w.recorder);
		out.left = left.list, out.right = right.list;
		return out;
	}

	void export_distances(double* out_dist_old) const {
		for (int32_t v = 0; v < pm_.nv; ++v) out_dist_old[pm_.new_to_old_v[v]] = dist_[v];
	}
};

// Distances from the nearest of the sources, by old vertex index as the sources are. Only when
// paths are kept, links receives a link per old vertex, and records what the links refer to;
// otherwise both may be null. Adds to stats.
template <bool KeepPaths>
void solve_1t_impl(const PreprocessedMesh& pm, const int32_t* sources, int32_t source_count,
	bool enable_case56, double* out_dist_old, int32_t* links, RecordArena* records, Stats& stats) {
	SolverV5Base<KeepPaths> s(pm, enable_case56, records, links);
	auto& state = s.state_;
	FlatChunkStore8 store;
	WorkerCtx w;
	w.recorder.arena = records;
	std::vector<int32_t> q, again;  // active half-edges, first in first out; vertices to emit again
	size_t q_head = 0;

	const auto enqueue = [&](int32_t h) {
		if (s.in_queue_[h] || s.lists_[h].head < 0) return;
		s.in_queue_[h] = 1;
		q.push_back(h);
	};
	// Lets geodesics bend at v. inside_traversed: v was already inside, so that nothing else will
	// enqueue the facing edges.
	const auto emit_pseudo = [&](int32_t v, bool inside_traversed) {
		for (int32_t i = pm.nbr_start[v]; i < pm.nbr_start[v + 1]; ++i) {
			const auto [nb, len] = pm.nbrs[i];
			const bool closer = s.improve(nb, s.dist_[v] + len, s.vertex_link(v));
			if (state[nb] == kUnvisited) state[nb] = kFrontier;
			if (state[nb] == kFrontier) s.heap_.push_or_decrease(nb, s.dist_[nb]);
			else if (closer && pm.bends[nb]) again.push_back(nb);
		}
		for (int32_t i = pm.spoke_start[v]; i < pm.spoke_start[v + 1]; ++i) {
			const int32_t facing = pm.next_he(pm.spokes[i]);
			const Hinge& g = pm.hinges[facing];
			if (g.v_top < 0) continue;
			s.append_one(store, w, s.lists_[facing], v, facing);
			if (inside_traversed && (state[g.v_left] != kFrontier || state[g.v_right] != kFrontier))
				enqueue(facing);
		}
	};
	const auto drain = [&] {
		for (;;) {
			if (!again.empty()) {
				const int32_t v = again.back();
				again.pop_back();
				++w.st.reemits;
				emit_pseudo(v, true);
				continue;
			}
			if (q_head == q.size()) break;
			const int32_t h = q[q_head++];
			const Hinge& g = pm.hinges[h];
			const auto made = s.propagate(store, w, h);
			if (s.improve(g.v_top, made.d, made.link)) {
				if (state[g.v_top] == kFrontier) {
					s.heap_.push_or_decrease(g.v_top, made.d);
				} else if (state[g.v_top] == kInside && pm.bends[g.v_top]) {
					++w.st.reemits;
					emit_pseudo(g.v_top, true);
				}
			}
			if (made.left.head >= 0) {
				prepend_chain(store, s.lists_[g.e_left], made.left);
				if (s.touches_inside(g.e_left)) enqueue(g.e_left);
			}
			if (made.right.head >= 0) {
				append_chain(store, s.lists_[g.e_right], made.right);
				if (s.touches_inside(g.e_right)) enqueue(g.e_right);
			}
		}
		q.clear();
		q_head = 0;
	};

	for (const int32_t v : s.mark_sources(sources, source_count)) emit_pseudo(v, source_count > 1);
	if (source_count > 1) drain();
	while (!s.heap_.empty()) {
		const int32_t v = s.heap_.pop_min();
		++w.st.vertex_pops;
		state[v] = kInside;
		for (int32_t i = pm.nbr_start[v]; i < pm.nbr_start[v + 1]; ++i) {
			const int32_t nb = pm.nbrs[i].v;
			if (state[nb] != kUnvisited) continue;
			state[nb] = kFrontier;
			// Otherwise pushed by the first ray to arrive.
			if (s.dist_[nb] < kInf) s.heap_.push_or_decrease(nb, s.dist_[nb]);
		}
		if (pm.bends[v]) emit_pseudo(v, false);
		for (int32_t i = pm.inc_he_start[v]; i < pm.inc_he_start[v + 1]; ++i) enqueue(pm.inc_hes[i]);
		for (int32_t i = pm.opp_start[v]; i < pm.opp_start[v + 1]; ++i) {
			const auto& oe = pm.opps[i];
			if (oe.opp_v >= 0 && state[oe.opp_v] != kUnvisited) enqueue(oe.h0), enqueue(oe.h1);
		}
		drain();
	}
	stats += w.st;
	s.export_distances(out_dist_old);
}

}
