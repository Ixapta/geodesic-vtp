// Macro-bucketed window propagation. Each phase takes every window of the current bucket:
//   propagate  workers clip disjoint shares into private slabs and only read vertex state
//   settle     each vertex is updated by its one owner; owners count the slabs they need
//   append     owners move the children into their own chain of the target bucket
// Memory grows only at the barriers between.
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <thread>

#include "geo_solver.hpp"

struct geo_run {
	std::vector<double> distance;
	std::vector<int> parent;
	std::vector<std::pair<int, int>> records;  // (half-edge, link)
	std::vector<geo::Slab> slabs;
	std::vector<geo::Block> blocks;
	int64_t counters[GEO_COUNTERS] = {};
};

namespace geo {
namespace {

thread_local int propagating = 0;
constexpr int kNoLink = INT32_MIN;
constexpr int kBuckets = 1 << 14;  // the last one takes all the rest

struct Candidate {
	double value;
	int vertex, link, half;
};

struct alignas(64) Worker {
	Slab made;
	Block block;
	std::vector<Candidate> found;
	std::vector<int> chains, filled;  // newest slab and window count of each bucket
	std::vector<int> movers;  // new emitters
	int slabs_needed, records_needed, slot;
	int64_t tally[GEO_COUNTERS] = {};

	void grow(int64_t capacity) {
		found.reserve(capacity);
		block = std::make_unique_for_overwrite<CacheLine[]>(Slab::lines(capacity));
		made = Slab(block.get(), capacity);
	}
};

class Propagation {
 public:
	Propagation(const Surface& surface, std::span<const int> sources, const geo_config& config,
		geo_run& out)
		: s_(surface), c_(config), out_(out), kernel_(clip_kernel(config.isa)),
		per_width_(1.0 / (config.bucket_width_factor * surface.mean_length)),
		distance_(out.distance = surface.edge_bounds(sources)), emitted_(distance_.size(), kInf),
		parent_half_(distance_.size()), vertex_stamp_(distance_.size()),
		edge_stamp_(surface.hinges.size()), workers_(config.threads),
		barrier_(config.threads, Step{this}) {
		for (double& d : distance_) d /= kKeep;  // so that the first real route improves on it
		out.parent.assign(distance_.size(), kNoLink);
		for (Worker& w : workers_) {
			w.chains.assign(kBuckets, -1);
			w.filled.resize(kBuckets);
			w.movers.reserve(distance_.size());
		}
		for (const int v : sources) {
			distance_[v] = kInf;
			workers_[0].found.push_back({0.0, v, kNoLink, 0});
		}
	}

	void work(int id) noexcept {
		Worker& self = workers_[id];
		self.tally[GEO_THREADS_USED] = propagating = 1;
		while (!stop_) {
			propagate(self, id);
			barrier_.arrive_and_wait();
			settle(self, id);
			barrier_.arrive_and_wait();
			if (!stop_) append(self, id);
			barrier_.arrive_and_wait();
		}
		propagating = 0;
	}

	geo_status finish() {
		for (const Worker& w : workers_)
			for (int i = 0; i < GEO_COUNTERS; ++i) out_.counters[i] += w.tally[i];
		out_.counters[GEO_BUCKET_PHASES] = phase_;
		out_.counters[GEO_SLABS] = out_.slabs.size();
		return status_;
	}

 private:
	struct Step {
		Propagation* run;
		void operator()() noexcept {
			const int stage = run->stage_++ % 3;
			if (stage == 1) run->reserve();
			if (stage == 2 && !run->stop_) run->advance();
		}
	};

	void offer(Worker& self, int v, double value, int link, int half) {
		if (value < distance_[v]) self.found.push_back({value, v, link, half});
	}

	// Sends rays from a pseudo-source across the face left of a spoke.
	void emit(Worker& self, int spoke, double d, int link) {
		if (d != emitted_[m_.origin[spoke]]) return;  // superseded by a shorter emission
		const int facing = m_.next[spoke], last = m_.next[facing];
		const int near = m_.origin[facing], far = m_.origin[last];
		const double to_near = d + m_.length[spoke], to_far = d + m_.length[last];
		offer(self, near, to_near, link, spoke);
		if (m_.twin[last] < 0) offer(self, far, to_far, link, last);
		const double size = m_.length[facing], x = s_.apex_x[facing], y = s_.apex_y[facing];
		if (m_.twin[facing] < 0 || !(y > kVertexSnap * size)) return;
		++self.tally[GEO_CREATED];
		self.made.push({{0.0, size, x, y, d, d + y}, facing, link});
	}

	void flush(Worker& self, Batch& batch, const int* half, const int* link, int count) {
		kernel_(batch, count);
		const uint32_t live = (1u << count) - 1;
		self.tally[GEO_PROPAGATED] += count;
		self.tally[GEO_LANE_SLOTS] += c_.batch_width;
		if (count < c_.batch_width) ++self.tally[GEO_TAILS + count];
		for (uint32_t lanes = batch.tip_reached & live; lanes != 0; lanes &= lanes - 1) {
			const int k = __builtin_ctz(lanes);
			offer(self, s_.hinges[half[k]].corner[2], batch.tip[k], link[k], half[k]);
		}
		for (int side = 0; side < 2; ++side) {
			const ChildLanes& child = batch.child[side];
			for (uint32_t lanes = child.made & live; lanes != 0; lanes &= lanes - 1) {
				const int k = __builtin_ctz(lanes);
				Window w{{}, s_.hinges[half[k]].child[side], link[k]};
				for (int j = 0; j < kReals; ++j) w.real[j] = child.real[j][k];
				if (w.half < 0) continue;
				++self.tally[GEO_CREATED];
				if (child.kept >> k & 1u) self.made.push(w);
				else ++self.tally[GEO_CLIPPED];
			}
		}
	}

	void propagate(Worker& self, int id) {
		const int64_t begin = total_ * id / c_.threads, end = total_ * (id + 1) / c_.threads;
		Batch batch{};
		int half[kLanes], link[kLanes], fill = 0;
		int64_t offset = 0;
		for (const int index : work_) {
			const Slab& slab = out_.slabs[index];
			const int to = std::min<int64_t>(end - offset, slab.count);
			for (int i = std::max<int64_t>(begin - offset, 0); i < to; ++i) {
				const int h = slab.half[i];
				if (h < 0) {
					emit(self, -1 - h, slab.real[kD][i], slab.link[i]);
					continue;
				}
				half[fill] = h;
				link[fill] = slab.link[i];
				const Hinge& g = s_.hinges[h];
				for (int j = 0; j < kLow; ++j) batch.real[j][fill] = slab.real[j][i];
				for (int j = 0; j < kFields; ++j) batch.hinge[j][fill] = g.value[j];
				for (int j = 0; j < 3; ++j) batch.bound[j][fill] = distance_[g.corner[j]];
				if (++fill < c_.batch_width) continue;
				flush(self, batch, half, link, fill);
				fill = 0;
			}
			offset += slab.count;
			if (offset >= end) break;
		}
		if (fill > 0) flush(self, batch, half, link, fill);
	}

	// Whether the slot was already written in this phase.
	bool stamp(uint32_t& slot, int id) {
		const uint32_t mine = phase_ << 3 | id;
		const uint32_t old = std::atomic_ref(slot).exchange(mine, std::memory_order_relaxed);
		const bool again = old >> 3 == phase_;
		if (again && old != mine) ++workers_[id].tally[GEO_DUPLICATE_WRITES];
		return again;
	}

	bool owns(int id, int block) const { return block % c_.threads == id; }
	int bucket_of(double low) const {
		return std::max<int>(current_, std::min(low * per_width_, kBuckets - 1.0));
	}

	void expect(Worker& self, double low) {
		if (self.filled[bucket_of(low)]++ % c_.slab_capacity == 0) ++self.slabs_needed;
	}

	void settle(Worker& self, int id) {
		self.movers.clear();
		self.slabs_needed = self.records_needed = 0;
		// Keeping the least (value, half-edge) equals committing in that sorted order.
		for (const Worker& producer : workers_) {
			for (const auto& [value, v, link, half] : producer.found) {
				if (!owns(id, v >> 4)) continue;
				const bool tied = value == distance_[v] && vertex_stamp_[v] >> 3 == phase_;
				if (!(value < distance_[v] || (tied && half < parent_half_[v]))) continue;
				distance_[v] = value;
				out_.parent[v] = link;
				parent_half_[v] = half;
				if (!stamp(vertex_stamp_[v], id) && (m_.bends[v] != 0 || value == 0.0))
					self.movers.push_back(v);
			}
			for (int i = 0; i < producer.made.count; ++i) {
				if (!owns(id, producer.made.half[i] >> 5)) continue;
				++self.records_needed;
				expect(self, producer.made.real[kLow][i]);
			}
		}
		std::erase_if(self.movers, [&](int v) { return distance_[v] >= emitted_[v] * kKeep; });
		for (const int v : self.movers) {
			emitted_[v] = distance_[v];
			for (int k = s_.spoke_start[v]; k < s_.spoke_start[v + 1]; ++k) expect(self, emitted_[v]);
		}
	}

	void place(Worker& self, const Window& w) {
		int& newest = self.chains[bucket_of(w.real[kLow])];
		if (newest < 0 || out_.slabs[newest].count == c_.slab_capacity) {
			const int fresh = free_[free_count_.fetch_sub(1) - 1];
			out_.slabs[fresh].next = newest;
			newest = fresh;
		}
		out_.slabs[newest].push(w);
	}

	void append(Worker& self, int id) {
		for (const int v : self.movers)
			for (int k = s_.spoke_start[v]; k < s_.spoke_start[v + 1]; ++k)
				place(self, {{0, 0, 0, 0, emitted_[v], emitted_[v]}, -1 - s_.spokes[k], -1 - v});
		for (const Worker& producer : workers_) {
			for (int i = 0; i < producer.made.count; ++i) {
				Window w{{}, producer.made.half[i], producer.made.link[i]};
				if (!owns(id, w.half >> 5)) continue;
				stamp(edge_stamp_[w.half], id);
				for (int j = 0; j < kReals; ++j) w.real[j] = producer.made.real[j][i];
				if (c_.keep_paths != 0) {
					out_.records[self.slot] = {w.half, w.link};
					w.link = self.slot++;
				}
				place(self, w);
				++self.tally[GEO_COMMITTED];
			}
		}
	}

	void grow_at_barrier(auto grow) {
		propagating = 0;
		++out_.counters[GEO_GROWTHS];
		try {
			grow();
		} catch (...) {
			status_ = GEO_NO_MEMORY;
			stop_ = true;
		}
		propagating = 1;
	}

	void reserve() {
		int64_t missing = -free_count_, records = out_.records.size();
		for (Worker& w : workers_) {
			missing += w.slabs_needed;
			w.slot = records;
			records += c_.keep_paths != 0 ? w.records_needed : 0;
		}
		const int64_t held = out_.slabs.size(), size = c_.slab_capacity;
		if (std::max((held + missing) * size, records) > c_.window_limit) status_ = GEO_CAPACITY;
		stop_ = status_ != GEO_OK;
		if (stop_) return;
		if (missing > 0) {
			grow_at_barrier([&] {
				const int64_t extra = std::max({missing, held, int64_t{16}}), lines = Slab::lines(size);
				out_.slabs.reserve(held + extra);
				work_.reserve(held + extra);
				free_.resize(held + extra);
				out_.blocks.push_back(std::make_unique_for_overwrite<CacheLine[]>(extra * lines));
				for (int64_t i = 0; i < extra; ++i) {
					free_[free_count_++] = held + i;
					out_.slabs.emplace_back(out_.blocks.back().get() + i * lines, size);
				}
			});
		}
		if (records > int64_t(out_.records.capacity()))
			grow_at_barrier([&] { out_.records.reserve(2 * records); });
		if (!stop_) out_.records.resize(records);
	}

	void advance() {
		for (Worker& w : workers_) {
			w.made.count = 0;
			w.found.clear();
		}
		for (const int slab : work_) {
			out_.slabs[slab].count = 0;
			free_[free_count_++] = slab;
		}
		work_.clear();
		for (total_ = 0; total_ == 0 && current_ < kBuckets; current_ += total_ == 0) {
			for (Worker& w : workers_) {
				for (int slab = w.chains[current_]; slab >= 0; slab = out_.slabs[slab].next) {
					work_.push_back(slab);
					total_ += out_.slabs[slab].count;
				}
				w.chains[current_] = -1;
				w.filled[current_] = 0;
			}
		}
		++phase_;
		stop_ = total_ == 0;
		// One item yields at most two children and two vertex candidates.
		const int64_t most = 2 * (total_ / c_.threads + 1);
		if (most <= capacity_) return;
		capacity_ = 2 * ((most + 15) / 16 * 16);
		grow_at_barrier([&] {
			for (Worker& w : workers_) w.grow(capacity_);
		});
	}

	const Surface& s_;
	const geo_mesh& m_ = s_.m;
	const geo_config c_;
	geo_run& out_;
	const ClipKernel kernel_;
	const double per_width_;
	int current_ = 0;
	std::vector<double>& distance_;  // least route so far, at first an upper bound
	std::vector<double> emitted_;
	std::vector<int> parent_half_;
	std::vector<uint32_t> vertex_stamp_, edge_stamp_;  // phase << 3 | last writer
	int64_t total_ = 0, capacity_ = 0;  // items in work_; room in a private slab
	std::vector<Worker> workers_;
	std::vector<int> free_, work_;  // slabs to reuse; slabs of this phase
	std::atomic<int64_t> free_count_{0};
	uint32_t phase_ = 1, stage_ = 0;
	geo_status status_ = GEO_OK;
	bool stop_ = false;
	std::barrier<Step> barrier_;
};

bool run_std_threads(Propagation& run, int threads) {
	std::atomic<int> gate{0};  // 1 starts the workers, 2 sends them home
	std::vector<std::jthread> pool;
	const auto work = [&](int id) {
		gate.wait(0);
		if (gate == 1) run.work(id);
	};
	try {
		for (int id = 1; id < threads; ++id) pool.emplace_back(work, id);
		gate = 1;
	} catch (...) {
		gate = 2;
	}
	gate.notify_all();
	work(0);
	return gate == 1;
}

bool run_openmp(Propagation& run, int threads) {
	std::atomic<bool> complete{true};
#pragma omp parallel num_threads(threads)
	{
		if (omp_get_num_threads() == threads) run.work(omp_get_thread_num());
		else complete = false;  // too few to pass the barrier
	}
	return complete;
}

}  // namespace
}  // namespace geo

int geo_propagation_active() { return geo::propagating; }

int geo_engine_solve(const geo_mesh* mesh, const int* sources, int source_count,
	const geo_config* config, double* distances, int64_t* counters, geo_run** out) {
	const geo_config& c = *config;
	const auto inside = [&](int v) { return 0 <= v && v < mesh->vertices; };
	const bool valid = source_count > 0 && std::all_of(sources, sources + source_count, inside) &&
		c.bucket_width_factor >= 1e-6 && c.window_limit > 0 && c.window_limit <= INT32_MAX &&
		c.slab_capacity > 0 && c.slab_capacity % 16 == 0 &&
		c.threads >= 1 && c.threads <= 8 && (c.batch_width == 4 || c.batch_width == 8);
	if (!valid) return GEO_BAD_ARGUMENT;
	if (geo_isa_state(c.isa) != 2) return GEO_ISA_UNAVAILABLE;
	try {
		auto run = std::make_unique<geo_run>();
		const geo::Surface surface(*mesh);
		geo::Propagation solver(surface, {sources, std::size_t(source_count)}, c, *run);
		const auto start = c.use_openmp != 0 ? geo::run_openmp : geo::run_std_threads;
		if (!start(solver, c.threads)) return GEO_NO_THREADS;
		const geo_status status = solver.finish();
		if (status != GEO_OK) return status;
		std::copy(run->distance.begin(), run->distance.end(), distances);
		std::copy_n(run->counters, GEO_COUNTERS, counters);
		*out = run.release();
		return GEO_OK;
	} catch (...) {
		return GEO_NO_MEMORY;
	}
}

void geo_run_finish(geo_run* run, uint64_t* slabs, int* links, int* records) {
	for (const geo::Slab& s : run->slabs) {
		for (const double* array : s.real) *slabs++ = uintptr_t(array);
		for (const int* array : {s.half, s.link}) *slabs++ = uintptr_t(array);
	}
	std::copy(run->parent.begin(), run->parent.end(), links);
	for (const auto& [half, link] : run->records) {
		*records++ = half;
		*records++ = link;
	}
	delete run;
}
