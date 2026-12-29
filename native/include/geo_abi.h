// C ABI of the geodesic engine and the scalar baseline.
#pragma once
#include <stdint.h>

#define GEO_API extern "C" __attribute__((visibility("default")))

enum geo_status : int {
	GEO_OK,
	GEO_BAD_ARGUMENT,
	GEO_ISA_UNAVAILABLE,
	GEO_CAPACITY,  // window limit reached, no result
	GEO_NO_MEMORY,
	GEO_NO_THREADS,
};
enum geo_isa : int { GEO_SCALAR, GEO_AVX2, GEO_AVX512, GEO_NEON };

enum geo_counter {
	GEO_CREATED, GEO_CLIPPED, GEO_COMMITTED, GEO_PROPAGATED, GEO_LANE_SLOTS, GEO_DUPLICATE_WRITES,
	GEO_THREADS_USED, GEO_BUCKET_PHASES, GEO_GROWTHS, GEO_SLABS,
	GEO_TAILS,  // eight slots: batches of only n windows
	GEO_COUNTERS = GEO_TAILS + 8
};

// Half-edge h runs from origin[h] to origin[next[h]], its face on the left. twin is -1 on the
// boundary; bends marks the pseudo-sources.
struct geo_mesh {
	int vertices, half_edges;
	const int *next, *twin, *origin;
	const double* length;
	const uint8_t* bends;
};

struct geo_config {
	double bucket_width_factor;  // in mean edge lengths
	int64_t window_limit;
	int slab_capacity, batch_width, threads, isa, use_openmp, keep_paths;
};

// 0: not compiled, 1: compiled only, 2: executable on this host.
GEO_API int geo_isa_state(int isa);
struct geo_run;  // stored by a successful solve
GEO_API int geo_engine_solve(const geo_mesh* mesh, const int* sources, int source_count,
	const geo_config* config, double* distances, int64_t* counters, geo_run** out);
// Destroys a run after copying out eight array addresses per slab, a parent link per vertex and,
// with paths, GEO_COMMITTED (half-edge, link) records. A link is a record, -1 - v for
// pseudo-source v, or INT32_MIN.
GEO_API void geo_run_finish(geo_run* run, uint64_t* slabs, int* links, int* records);
// Whether the calling thread is propagating, not growing memory at a barrier.
GEO_API int geo_propagation_active();

GEO_API int geo_scalar_vtp_solve(const geo_mesh* mesh, const int* sources,
	int source_count, double* distances);
