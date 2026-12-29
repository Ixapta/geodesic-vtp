// C ABI of the v5 geodesic engine. No C++ exception crosses it.
#pragma once
#include "geo_abi.h"

enum geo_v5_status : int { GEO_V5_OK, GEO_V5_BAD_ARG, GEO_V5_NO_MEMORY };

enum geo_v5_counter {
	GEO_V5_CREATED,  // the sum of the next four
	GEO_V5_PROPAGATED,
	GEO_V5_PRUNED_VTX,
	GEO_V5_PRUNED_PAIR,
	GEO_V5_PREPRUNED,
	GEO_V5_SUPERSTEPS,
	GEO_V5_PAR_SUBSTEPS,
	GEO_V5_REEMITS,  // of pseudo-sources, from a shorter distance
	GEO_V5_PATH_RECORDS,
	GEO_V5_STATS_COUNT
};

struct geo_v5_run;

// Whether this host can run the library; if not, a solve returns GEO_V5_BAD_ARG.
GEO_API int geo_v5_isa_available();

// Distances (infinite when unreachable) from the nearest source. The mesh must be a valid
// half-edge structure. threads is in [1, 16]; every count above 1 gives the same bits.
// enable_case56 = 0 leaves out the crossing-ray rule. *out_run is null unless keep_paths is set.
GEO_API int geo_v5_solve(const geo_mesh* mesh, const int* sources, int source_count, int threads,
	int enable_case56, int keep_paths, double* out_distances, int64_t* out_stats,
	geo_v5_run** out_run);

// Destroys a run after copying out a link per vertex and GEO_V5_PATH_RECORDS pairs (half-edge,
// link). A link is a record, -1 - v for pseudo-source v, or INT32_MIN for none.
GEO_API void geo_v5_run_finish(geo_v5_run* run, int* out_parent_links, int* out_path_records);

// Prepared meshes own their data and support independent solves.
struct geo_v5_mesh;
GEO_API int geo_v5_mesh_create(const geo_mesh* mesh, geo_v5_mesh** out_mesh);
GEO_API void geo_v5_mesh_destroy(geo_v5_mesh* mesh);
GEO_API int geo_v5_mesh_solve(const geo_v5_mesh* mesh, const int* sources, int source_count,
	int threads, int enable_case56, int keep_paths, double* out_distances, int64_t* out_stats,
	geo_v5_run** out_run);
