// Core data structures and geometric predicates of the v5 engine.
//
// Every window lives in the frame of a half-edge h (a -> b): a is the origin, b is (len, 0), the
// face of h lies below the edge and the face it propagates into lies above. A window [lo, hi] holds
// the rays that leave the unfolded pseudo-source (px, py), py <= 0, at distance d and cross the
// edge there. Geometry uses lengths and square roots only, never angles.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "geo_v5_abi.h"

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace geo_v5 {

inline constexpr double kInf = std::numeric_limits<double>::infinity();
inline constexpr double kRule2Eps = 1.0 - 1e-12;  // a rival route must be shorter by this factor
inline constexpr double kInvRule2Eps = 1.0 / kRule2Eps;
inline constexpr double kRule1SpEps = 1e-8;
inline constexpr double kFindSpEps = 1e-14;
inline constexpr double kPathHitEps = 1e-12;
inline constexpr int32_t kMaxThreads = 16;
inline constexpr int32_t kNoLink = INT32_MIN;
inline constexpr int32_t kSmallMeshHalfEdges = 12288;  // 4096 faces * 3

// The bounding ray at lo or hi grazes a vertex where geodesics bend.
enum : uint8_t { kLoApex = 1u, kHiApex = 2u };

// Four times the area of a triangle, by Kahan's sorted form of Heron's formula.
inline double quadruple_area(double a, double b, double c) {
	if (a < b) std::swap(a, b);
	if (b < c) std::swap(b, c);
	if (a < b) std::swap(a, b);
	const double thin = std::max(0.0, (c - (a - b)) * (c + (a - b)));
	return std::sqrt((a + (b + c)) * (a + (b - c))) * std::sqrt(thin);
}

// The face across half-edge a -> b, unfolded above it. All of it but len, v_left and v_right is
// void (zero lengths, -1 indices) on the boundary.
struct alignas(64) Hinge {
	double len, top_x, top_y, left_len, right_len;
	int32_t v_left, v_right, v_top;  // a, b and the apex c
	int32_t e_left, e_right;         // a -> c and c -> b, or -1 when nothing lies beyond
	int32_t pad;
};
static_assert(sizeof(Hinge) == 64);

struct BackApex {  // of the half-edge's own face, so cy < 0
	double cx, cy;
};

struct alignas(64) Chunk8 {  // six cache lines
	double lo[8], hi[8], px[8], py[8], d[8];
	int32_t link[8];  // meaningful only when paths are kept
	uint8_t flags[8];
	int32_t count, next;
};
static_assert(sizeof(Chunk8) == 384);

struct EdgeList {  // a chain of chunks
	int32_t head = -1, tail = -1;
};

inline void cpu_relax() {
#if defined(__AVX2__)
	_mm_pause();
#elif defined(__x86_64__)
	__builtin_ia32_pause();
#endif
}

// Sense-reversing barrier in user space. The last thread to arrive runs on_complete, which must not
// throw, while the others wait; its writes are visible to all of them afterwards.
class alignas(64) SpinBarrier {
public:
	explicit SpinBarrier(int32_t parties) : parties_(parties) {}
	SpinBarrier(const SpinBarrier&) = delete;
	SpinBarrier& operator=(const SpinBarrier&) = delete;

	template <class Fn>
	void arrive_and_wait(Fn&& on_complete) {
		// Cannot flip before this thread has arrived.
		const uint32_t sense = sense_.load(std::memory_order_relaxed);
		if (arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == parties_) {
			on_complete();
			arrived_.store(0, std::memory_order_relaxed);
			sense_.store(sense ^ 1u, std::memory_order_release);
			return;
		}
		for (int32_t spins = 0; sense_.load(std::memory_order_acquire) == sense;) {
			if (spins < kSpins) ++spins, cpu_relax();
			else std::this_thread::yield();
		}
	}
	void arrive_and_wait() {
		arrive_and_wait([] {});
	}

private:
	static constexpr int32_t kSpins = 8192;
	const int32_t parties_;
	alignas(64) std::atomic<int32_t> arrived_{0};
	alignas(64) std::atomic<uint32_t> sense_{0};
};

// Growing array of segments that never move. Access and claims are lock-free; only the first touch
// of a segment takes the mutex.
template <class T, int32_t kShift, int32_t kSegments>
class SegmentedArena {
public:
	static constexpr int32_t kSegShift = kShift;
	static constexpr int32_t kSegSize = 1 << kSegShift;
	static constexpr int32_t kSegMask = kSegSize - 1;
	static constexpr int32_t kMaxSegs = kSegments;

	SegmentedArena() = default;
	SegmentedArena(const SegmentedArena&) = delete;
	SegmentedArena& operator=(const SegmentedArena&) = delete;
	~SegmentedArena() {
		for (auto& seg : seg_ptrs_) delete[] seg.load(std::memory_order_relaxed);
	}

	T& at(int32_t i) const {
		return seg_ptrs_[i >> kSegShift].load(std::memory_order_acquire)[i & kSegMask];
	}
	int32_t used() const { return used_.load(std::memory_order_acquire); }

	// The first of batch > 0 consecutive items; throws std::bad_alloc when full.
	int32_t alloc_batch(int32_t batch) {
		const int32_t base = used_.fetch_add(batch, std::memory_order_acq_rel);
		const int32_t last = (base + batch - 1) >> kSegShift;
		for (int32_t seg = base >> kSegShift; seg <= last; ++seg) ensure_seg(seg);
		return base;
	}

private:
	void ensure_seg(int32_t seg) {
		if (seg >= kMaxSegs) throw std::bad_alloc();
		if (seg_ptrs_[seg].load(std::memory_order_acquire)) return;
		const std::lock_guard<std::mutex> lock(grow_);
		if (seg_ptrs_[seg].load(std::memory_order_relaxed)) return;
		seg_ptrs_[seg].store(new T[kSegSize], std::memory_order_release);
	}

	std::atomic<T*> seg_ptrs_[kMaxSegs] = {};
	alignas(64) std::atomic<int32_t> used_{0};
	std::mutex grow_;
};

// kSegShift = 13, kSegSize = 8192, kSegMask = 8191, kMaxSegs = 256
class ChunkArena8 : public SegmentedArena<Chunk8, 13, 256> {};
static_assert(ChunkArena8::kSegSize == 8192 && ChunkArena8::kSegMask == 8191);

struct PathRecord {  // old half-edge crossed, and the link before it
	int32_t half = -1, link = kNoLink;
};
// kSegShift = 16, kSegSize = 65536
class RecordArena : public SegmentedArena<PathRecord, 16, 1 << 14> {};
static_assert(RecordArena::kSegSize == 65536);

struct PathRecorder {  // one per thread; used only when KeepPaths is true
	static constexpr int32_t kBatch = 1024;
	RecordArena* arena = nullptr;
	int32_t cur = 0, end = 0;

	int32_t record(int32_t old_h, int32_t prev_link) {
		if (cur == end) {
			cur = arena->alloc_batch(kBatch);
			end = cur + kBatch;
		}
		PathRecord& r = arena->at(cur);
		r.half = old_h, r.link = prev_link;
		return cur++;
	}
};

// Whether the rays from (x1, y1) through (x2, 0) and from (x3, y3) through (x4, 0) meet beyond the
// edge, by more than rounding. The second goes on by -a * sx / denom of its length, the first by
// -b * sx / denom.
inline bool rays_cross_valid(double x1, double y1, double x2, double x3, double y3, double x4) {
	const double a = -y1, b = -y3;
	const double denom = b * (x2 - x1) - a * (x4 - x3), sx = x2 - x4, max_ab = std::max(a, b);
	const bool beyond = denom > 0.0 ? sx < 0.0 : (denom < 0.0 && sx > 0.0);
	return beyond && std::fabs(sx) * max_ab > 1e-12 * std::fabs(denom);
}

// Cases 5 and 6, for disjoint windows on an edge of length len below the face with apex (cx, cy),
// cy > 0. True when the two rays meet strictly inside that face and route 1, of base distance
// d1_base, is the shorter one there.
//
// Let ray 1 be the bounding ray of window 1 nearest to window 2, and ray 2 the bounding ray of
// window 2 farthest from window 1. Then every ray of window 2 crosses ray 1 no later than ray 2
// does, and by the triangle inequality is beaten there as well, so window 2 is useless. Ray 1 must
// not graze a vertex where geodesics bend (kLoApex, kHiApex).
//
// All quantities are scaled by D > 0, which replaces each division by a multiplication.
inline bool check_disjoint_crossing_nodiv(double x1, double y1, double x2, double d1_base,
	double x3, double y3, double x4, double d2_base, double len, double cx, double cy) {
	if (!rays_cross_valid(x1, y1, x2, x3, y3, x4)) return false;
	const double a = -y1, b = -y3, run1 = x2 - x1, run2 = x4 - x3;
	double D = b * run1 - a * run2, S = x2 - x4;
	if (D < 0.0) D = -D, S = -S;
	// The crossing (ix, iy) has iy = abS / D and ix = (x2 * D - S * b * run1) / D. Its barycentric
	// weights are v = iy / cy at the apex and u = (ix - v * cx) / len at (len, 0).
	const double abS = -(a * b * S), D_cy = D * cy;
	if (!(abS > 1e-12 * D_cy && abS < (1.0 - 1e-11) * D_cy)) return false;
	const double u = (x2 * D - S * b * run1) * cy - abS * cx, tol = 1e-12 * len * D_cy;
	if (!(u >= -tol && u <= len * (D_cy - abS) + tol)) return false;
	const double L1 = std::sqrt(run1 * run1 + a * a), L2 = std::sqrt(run2 * run2 + b * b);
	const double lhs = d1_base * D + (D - S * b) * L1, rhs = d2_base * D + (D - S * a) * L2;
	return lhs < rhs * kRule2Eps;
}

// Rule 2A: every ray is beaten by a route along the edge from one of its ends. If the ray at hi is
// longer than the way through the left vertex, so are all rays left of it; or mirrored.
inline bool pruned_by_vertices_nosqrt(double lo, double hi, double px, double py, double d,
	double dv_left, double dv_right, double len) {
	const double rem_l = (dv_left + hi) * kInvRule2Eps - d;
	const double rem_r = (dv_right + (len - lo)) * kInvRule2Eps - d;
	const double to_hi = hi - px, to_lo = lo - px, py2 = py * py;
	return rem_l < 0.0 || rem_r < 0.0 || to_hi * to_hi + py2 > rem_l * rem_l ||
		to_lo * to_lo + py2 > rem_r * rem_r;
}

// 4-ary min-heap of items 0 .. n - 1. Ties go to the smaller item, so the order of pops does not
// depend on the order of pushes.
class IndexedHeap4 {
public:
	void init(int32_t n) {
		heap_.clear();
		heap_.reserve(n);
		pos_.assign(n, -1);
	}
	bool empty() const { return heap_.empty(); }
	int32_t size() const { return int32_t(heap_.size()); }
	double top_key() const { return heap_[0].key; }

	void push_or_decrease(int32_t v, double key) {
		int32_t i = pos_[v];
		if (i >= 0 && !(key < heap_[i].key)) return;
		if (i < 0) i = size(), heap_.push_back({key, v});
		const Node node{key, v};
		while (i > 0) {
			const int32_t up = (i - 1) >> 2;
			if (!less(node, heap_[up])) break;
			place(i, heap_[up]);
			i = up;
		}
		place(i, node);
	}

	int32_t pop_min() {
		const int32_t top = heap_[0].v;
		const Node last = heap_.back();
		heap_.pop_back();
		pos_[top] = -1;
		const int32_t n = size();
		if (n == 0) return top;
		int32_t i = 0;
		for (int32_t best; (best = 4 * i + 1) < n; i = best) {
			const int32_t end = std::min(best + 4, n);
			for (int32_t j = best + 1; j < end; ++j)
				if (less(heap_[j], heap_[best])) best = j;
			if (!less(heap_[best], last)) break;
			place(i, heap_[best]);
		}
		place(i, last);
		return top;
	}

private:
	struct Node {
		double key;
		int32_t v;
	};
	static bool less(const Node& a, const Node& b) {
		return (a.key < b.key) || (a.key == b.key && a.v < b.v);
	}
	void place(int32_t i, const Node& node) {
		heap_[i] = node;
		pos_[node.v] = i;
	}

	std::vector<Node> heap_;
	std::vector<int32_t> pos_;  // -1 when absent
};

struct Stats {
	int64_t windows_created = 0, windows_propagated = 0;
	int64_t windows_pruned_vtx = 0, windows_pruned_pair = 0, windows_prepruned = 0;
	int64_t list_pops = 0, fast1_pops = 0, vertex_pops = 0;
	int64_t supersteps = 0, par_substeps = 0, reemits = 0;

	Stats& operator+=(const Stats& s) {
		windows_created += s.windows_created, windows_propagated += s.windows_propagated;
		windows_pruned_vtx += s.windows_pruned_vtx, windows_pruned_pair += s.windows_pruned_pair;
		windows_prepruned += s.windows_prepruned, list_pops += s.list_pops;
		fast1_pops += s.fast1_pops, vertex_pops += s.vertex_pops, supersteps += s.supersteps;
		par_substeps += s.par_substeps, reemits += s.reemits;
		return *this;
	}
};

struct Neighbor {
	int32_t v;
	double len;
};

// Windows of one edge, unpacked. The arrays always hold a multiple of 8 items, so that whole lanes
// may be read and written up to the one of item n - 1.
struct alignas(64) SoAScratch {
	std::vector<double> lo, hi, px, py, d, sp;  // sp: where the ray to the apex crosses the edge
	std::vector<uint8_t> flags;
	std::vector<int32_t> link;
	int32_t n = 0;

	void reserve(int32_t capacity) {
		if (capacity <= int32_t(link.size())) return;
		const size_t whole = (size_t(capacity) + 7) & ~size_t(7);
		for (auto* column : {&lo, &hi, &px, &py, &d, &sp}) column->resize(whole);
		flags.resize(whole);
		link.resize(whole);
	}
	void clear() { n = 0; }
	void ensure_extra(int32_t extra) {
		if (n + extra > int32_t(link.size())) reserve(std::max(n + extra, 2 * n));
	}
	// After ensure_extra.
	void push_unchecked(double lo_, double hi_, double px_, double py_, double d_, double sp_,
		uint8_t flags_, int32_t link_) {
		lo[n] = lo_, hi[n] = hi_, px[n] = px_, py[n] = py_, d[n] = d_, sp[n] = sp_;
		flags[n] = flags_, link[n] = link_;
		++n;
	}
};

struct VtxUpdate {  // a shorter distance of v
	int32_t v;
	double d;
	int32_t link;
};

struct ChainOut {  // chunks to append to the list of an edge
	int32_t edge, head, tail;
};

// Chunks of a single thread. alloc may move the pool, so references from at do not survive it.
struct FlatChunkStore8 {
	std::vector<Chunk8> pool;
	std::vector<int32_t> free_ids;

	Chunk8& at(int32_t id) { return pool[id]; }
	int32_t alloc() {
		if (free_ids.empty()) {
			pool.emplace_back();
			return int32_t(pool.size()) - 1;
		}
		const int32_t id = free_ids.back();
		free_ids.pop_back();
		return id;
	}
	void release(int32_t id) { free_ids.push_back(id); }
};

// A worker's view of the shared arena, with the worker's own free list. Chunks never move.
struct SegChunkStore8 {
	static constexpr int32_t kBatch = 128;
	ChunkArena8* arena;
	std::vector<int32_t>* free_chunks;

	Chunk8& at(int32_t id) { return arena->at(id); }
	int32_t alloc() {
		if (free_chunks->empty()) {
			const int32_t base = arena->alloc_batch(128);
			for (int32_t i = kBatch - 1; i >= 0; --i) free_chunks->push_back(base + i);
		}
		const int32_t id = free_chunks->back();
		free_chunks->pop_back();
		return id;
	}
	void release(int32_t id) { free_chunks->push_back(id); }
};

// Appends windows to a chain. When paths are kept, each gets a record of the half-edge crossed.
template <class Store, bool KeepPaths>
struct Chunk8Builder {
	Store& store;
	PathRecorder* recorder;  // may be null unless KeepPaths
	EdgeList list{};

	void push(double lo, double hi, double px, double py, double d, uint8_t flags,
		[[maybe_unused]] int32_t old_h, [[maybe_unused]] int32_t prev_link) {
		if (list.tail < 0 || store.at(list.tail).count == 8) grow();
		Chunk8& c = store.at(list.tail);
		const int32_t i = c.count++;
		c.lo[i] = lo, c.hi[i] = hi, c.px[i] = px, c.py[i] = py, c.d[i] = d, c.flags[i] = flags;
		if constexpr (KeepPaths) c.link[i] = recorder->record(old_h, prev_link);
	}

private:
	void grow() {
		const int32_t id = store.alloc();
		store.at(id).count = 0, store.at(id).next = -1;
		(list.tail < 0 ? list.head : store.at(list.tail).next) = id;
		list.tail = id;
	}
};

// What one worker owns. Outputs are split by the thread that owns their target, so that each thread
// merges its own part without locks.
struct alignas(64) WorkerCtx {
	SoAScratch cur;
	std::vector<int32_t> idx_l, idx_r;  // windows of cur that reach the left and the right child
	std::vector<int32_t> free_chunks;
	Stats st;
	std::vector<VtxUpdate> vtx_out[kMaxThreads];
	std::vector<ChainOut> emit_out[kMaxThreads], left_out[kMaxThreads], right_out[kMaxThreads];
	std::vector<int32_t> cand_ready[kMaxThreads];
	std::vector<VtxUpdate> heap_updates;
	std::vector<int32_t> reemit_saddles, next_ready;
	PathRecorder recorder;
};

}
