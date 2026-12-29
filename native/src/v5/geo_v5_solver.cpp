#include "geo_v5_mt.hpp"

struct geo_v5_run {
	geo_v5::RecordArena records;
	std::vector<int32_t> links;
};
struct geo_v5_mesh { geo_v5::PreprocessedMesh pm; };

namespace {
using namespace geo_v5;

class SolverV5 {
	const PreprocessedMesh& pm_;

public:
	explicit SolverV5(const PreprocessedMesh& pm) : pm_(pm) {}

	int solve(const int* sources, int count, int threads, bool case56, bool keep_paths,
		double* distances, int64_t* stats, geo_v5_run** out_run) const {
		Stats st;
		std::unique_ptr<geo_v5_run> run;
		if (keep_paths) {
			run = std::make_unique<geo_v5_run>();
			run->links.resize(pm_.nv, kNoLink);
		}
		const auto dispatch = [&]<bool KeepPaths>() {
			auto* links = KeepPaths ? run->links.data() : nullptr;
			auto* records = KeepPaths ? &run->records : nullptr;
			if (threads <= 1 || pm_.nh < 192)
				solve_1t_impl<KeepPaths>(pm_, sources, count, case56, distances, links, records, st);
			else
				solve_mt_impl<KeepPaths>(pm_, sources, count, threads, case56, distances, links, records, st);
		};
		if (keep_paths) dispatch.operator()<true>();
		else dispatch.operator()<false>();
		stats[GEO_V5_PROPAGATED] = st.windows_propagated;
		stats[GEO_V5_PRUNED_VTX] = st.windows_pruned_vtx;
		stats[GEO_V5_PRUNED_PAIR] = st.windows_pruned_pair;
		stats[GEO_V5_PREPRUNED] = st.windows_prepruned;
		stats[GEO_V5_CREATED] = st.windows_propagated + st.windows_pruned_vtx
			+ st.windows_pruned_pair + st.windows_prepruned;
		stats[GEO_V5_SUPERSTEPS] = st.supersteps;
		stats[GEO_V5_PAR_SUBSTEPS] = st.par_substeps;
		stats[GEO_V5_REEMITS] = st.reemits;
		stats[GEO_V5_PATH_RECORDS] = run ? run->records.used() : 0;
		*out_run = run.release();
		return GEO_V5_OK;
	}
};

bool valid_mesh(const geo_mesh* mesh) {
	return mesh && mesh->vertices > 0 && mesh->half_edges > 0 && mesh->half_edges % 3 == 0
		&& mesh->next && mesh->twin && mesh->origin && mesh->length && mesh->bends;
}

bool valid_solve(int nv, const int* sources, int count, int threads,
	const double* distances, const int64_t* stats, geo_v5_run** out_run) {
	if (!out_run) return false;
	*out_run = nullptr;
	return geo_v5_isa_available() && sources && count > 0 && threads >= 1 && threads <= 16
		&& distances && stats && std::all_of(sources, sources + count,
			[nv](int v) { return v >= 0 && v < nv; });
}
}

int geo_v5_isa_available() {
#ifdef __AVX2__
	return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
	return 1;
#endif
}

int geo_v5_mesh_create(const geo_mesh* mesh, geo_v5_mesh** out_mesh) {
	if (!out_mesh) return GEO_V5_BAD_ARG;
	*out_mesh = nullptr;
	if (!geo_v5_isa_available() || !valid_mesh(mesh)) return GEO_V5_BAD_ARG;
	try {
		*out_mesh = new geo_v5_mesh{PreprocessedMesh::build(*mesh)};
		return GEO_V5_OK;
	} catch (...) {
		return GEO_V5_NO_MEMORY;
	}
}

void geo_v5_mesh_destroy(geo_v5_mesh* mesh) { delete mesh; }

int geo_v5_mesh_solve(const geo_v5_mesh* mesh, const int* sources, int count, int threads,
	int case56, int keep_paths, double* distances, int64_t* stats, geo_v5_run** out_run) {
	if (!valid_solve(mesh ? mesh->pm.nv : 0, sources, count, threads, distances, stats, out_run))
		return GEO_V5_BAD_ARG;
	try {
		return SolverV5(mesh->pm).solve(sources, count, threads, case56, keep_paths,
			distances, stats, out_run);
	} catch (...) {
		return GEO_V5_NO_MEMORY;
	}
}

int geo_v5_solve(const geo_mesh* mesh, const int* sources, int count, int threads,
	int case56, int keep_paths, double* distances, int64_t* stats, geo_v5_run** out_run) {
	const int nv = valid_mesh(mesh) ? mesh->vertices : 0;
	if (!valid_solve(nv, sources, count, threads, distances, stats, out_run))
		return GEO_V5_BAD_ARG;
	try {
		const auto pm = PreprocessedMesh::build(*mesh);
		return SolverV5(pm).solve(sources, count, threads, case56, keep_paths,
			distances, stats, out_run);
	} catch (...) {
		return GEO_V5_NO_MEMORY;
	}
}

void geo_v5_run_finish(geo_v5_run* run, int* links, int* records) {
	std::unique_ptr<geo_v5_run> owner(run);
	if (!run) return;
	if (links) std::copy(run->links.begin(), run->links.end(), links);
	if (records) {
		const int count = run->records.used();
		for (int i = 0; i < count; ++i, records += 2) {
			const auto& record = run->records.at(i);
			records[0] = record.half;
			records[1] = record.link;
		}
	}
}
