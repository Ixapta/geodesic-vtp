// Engine run for the sanitizer and allocation-audit builds.
//   driver [width-factor slab-capacity batch-width threads]
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

#include "geo_abi.h"

#ifdef GEO_COUNT_ALLOCATIONS
static std::atomic<long> propagation_allocations{0};
void* operator new(std::size_t size, std::align_val_t alignment) {
	if (geo_propagation_active() != 0) ++propagation_allocations;
	if (void* p = std::aligned_alloc(std::size_t(alignment), size)) return p;
	throw std::bad_alloc();
}
void* operator new(std::size_t size) { return operator new(size, std::align_val_t{16}); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
#endif

// Every configuration must give the same distances from vertex 0.
static void run(const std::vector<double>& points, const std::vector<int>& origin,
	const std::vector<geo_config>& configs) {
	const int count = points.size() / 3, sides = origin.size(), source = 0;
	std::vector<int> next(sides), twin(sides, -1), links(count), records;
	std::vector<double> length(sides), first, distance(count);
	std::vector<uint64_t> slabs;
	const std::vector<uint8_t> bends(count, 1);  // needless pseudo-sources do no harm
	for (int h = 0; h < sides; ++h) {
		next[h] = h - h % 3 + (h + 1) % 3;
		const int a = origin[h], b = origin[next[h]];
		const double *p = &points[3 * a], *q = &points[3 * b];
		length[h] = std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
		for (int g = 0; g < h; ++g)
			if (origin[g] == b && origin[next[g]] == a) twin[twin[h] = g] = h;
	}
	const geo_mesh mesh{count, sides, next.data(), twin.data(), origin.data(), length.data(),
		bends.data()};
	int64_t tails[8] = {}, n[GEO_COUNTERS];
	for (geo_config c : configs) {
		for (int choice = 0; choice < 16; ++choice) {
			c.isa = choice >> 2;
			c.use_openmp = choice >> 1 & 1;
			c.keep_paths = choice & 1;
			if (geo_isa_state(c.isa) != 2) continue;
			geo_run* run = nullptr;
			const int status = geo_engine_solve(&mesh, &source, 1, &c, distance.data(), n, &run);
			assert(status == GEO_OK && n[GEO_DUPLICATE_WRITES] == 0);
			records.resize(2 * n[GEO_COMMITTED]);
			slabs.resize(8 * n[GEO_SLABS]);
			geo_run_finish(run, slabs.data(), links.data(), records.data());
			if (first.empty()) first = distance;
			for (int v = 0; v < count; ++v)
				assert(std::abs(distance[v] - first[v]) <= 1e-12 * first[v]);
			for (int i = 0; i < 8; ++i) tails[i] += n[GEO_TAILS + i];
		}
	}
	for (int i = 1; i < 8 && count > 4 && configs.size() > 1; ++i) assert(tails[i] > 0);
}

int main(int argc, char** argv) {
	std::vector<geo_config> configs;
	for (const int threads : {1, 2, 4})
		for (const int slab : {16, 4096})
			for (const int batch : {4, 8})
				configs.push_back({slab == 16 ? 0.25 : 16.0, 1 << 24, slab, batch, threads, 0, 0, 0});
	if (argc == 5)
		configs = {{std::atof(argv[1]), 1 << 24, std::atoi(argv[2]), std::atoi(argv[3]),
			std::atoi(argv[4]), 0, 0, 0}};
	run({1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, 1}, {0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2}, configs);
	// A square with a boundary, flat and then with a saddle at every inner vertex.
	for (const double bend : {0.0, 0.01}) {
		std::vector<double> points;
		std::vector<int> origin;
		for (int i = 0; i < 100; ++i) {
			const int x = i % 10, y = i / 10, up = i + 10;
			points.insert(points.end(), {double(x), double(y), bend * (x * x - y * y)});
			if (x < 9 && y < 9) origin.insert(origin.end(), {i, i + 1, up + 1, i, up + 1, up});
		}
		run(points, origin, configs);
	}
#ifdef GEO_COUNT_ALLOCATIONS
	std::printf("propagation_allocations=%ld\n", propagation_allocations.load());
#endif
}
