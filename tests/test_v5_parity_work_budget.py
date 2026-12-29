"""v5 core types, predicates, preprocessed mesh, propagation kernels and solvers."""

import ctypes
import itertools
import json
import re
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np
import pytest

import geodesic_vtp as package
from geodesic_vtp import mesh_io, native_build, oracle_vtp, v5_engine
from geodesic_vtp.simd_engine import _checked_input, _parent_record

ROOT = native_build.NATIVE_ROOT
TYPES, MESH = ROOT / "src/v5/geo_v5_types.hpp", ROOT / "src/v5/geo_v5_mesh.hpp"
PROJECT, PROPAGATE = ROOT / "src/v5/geo_v5_project.hpp", ROOT / "src/v5/geo_v5_propagate.hpp"
ONE, MANY = ROOT / "src/v5/geo_v5_1t.hpp", ROOT / "src/v5/geo_v5_mt.hpp"
TYPE_NAMES = """Hinge BackApex Chunk8 SpinBarrier ChunkArena8 RecordArena PathRecorder IndexedHeap4
SoAScratch FlatChunkStore8 SegChunkStore8 Chunk8Builder WorkerCtx""".split()
PREDICATES = "rays_cross_valid check_disjoint_crossing_nodiv pruned_by_vertices_nosqrt".split()
MESH_NAMES = """PreprocessedMesh p10_edge_len spoke_start nbr_start inc_he_start opp_start
new_to_old_h""".split()

# Returns the line of the first failed check, or 0.
PROBE = r"""
#include <random>
#include "geo_v5_mesh.hpp"
using namespace geo_v5;
#define CHECK(x) do { if (!(x)) return __LINE__; } while (0)
static bool near(double a, double b) { return std::fabs(a - b) <= 1e-12 * (1.0 + std::fabs(b)); }

template <class Store>
static int chain(Store store) {
	RecordArena records;
	PathRecorder recorder{&records};
	Chunk8Builder<Store, true> out{store, &recorder};
	for (int i = 0; i < 2000; ++i) out.push(i, i + 1, 0, -1, 0, kLoApex, i, i - 1);
	int n = 0;
	for (int k = out.list.head; k >= 0; k = store.at(k).next)
		for (int i = 0; i < store.at(k).count; ++i, ++n) {
			const PathRecord& r = records.at(store.at(k).link[i]);
			CHECK(store.at(k).lo[i] == n && r.half == n && r.link == n - 1);
		}
	CHECK(n == 2000 && records.used() == 2048);
	store.release(out.list.head);
	CHECK(store.alloc() == out.list.head);
	return 0;
}

extern "C" int probe_core() {
	std::mt19937_64 rng(7);
	const auto uniform = [&](double lo, double hi) {
		return std::uniform_real_distribution<double>(lo, hi)(rng);
	};
	int hits[2] = {}, prunes[2] = {};
	for (int i = 0; i < 200000; ++i) {
		const double x1 = uniform(-1, 2), y1 = uniform(-2, -.1), x2 = uniform(0, 1);
		const double x3 = uniform(-1, 2), y3 = uniform(-2, -.1), x4 = uniform(0, 1);
		const double d1 = uniform(0, 1), d2 = uniform(0, 1), cx = uniform(-.5, 1.5), cy = uniform(.2, 2);
		// Meeting point by plain division.
		const double s1 = (x2 - x1) / -y1, s2 = (x4 - x3) / -y3, y = (x4 - x2) / (s1 - s2);
		const double x = x2 + s1 * y, v = y / cy, u = x - v * cx;
		const double gap = d1 + std::hypot(x - x1, y - y1) - d2 - std::hypot(x - x3, y - y3);
		const bool sure = std::fabs(gap) > 1e-9 && std::fabs(u) > 1e-9 && std::fabs(1 - u - v) > 1e-9;
		const bool meets = y > 0 && v < 1 && u > 0 && u + v < 1, wins = meets && gap < 0;
		if (sure) CHECK(check_disjoint_crossing_nodiv(x1, y1, x2, d1, x3, y3, x4, d2, 1, cx, cy) == wins);
		++hits[wins];
		const double lo = std::min(x2, x4), hi = std::max(x2, x4), da = uniform(0, 3), db = uniform(0, 3);
		const double left = d1 + std::hypot(hi - x1, y1) - da - hi;
		const double right = d1 + std::hypot(lo - x1, y1) - db - (1 - lo);
		if (std::min(std::fabs(left), std::fabs(right)) < 1e-9) continue;
		const bool beaten = left > 0 || right > 0;
		CHECK(pruned_by_vertices_nosqrt(lo, hi, x1, y1, d1, da, db, 1) == beaten);
		++prunes[beaten];
	}
	CHECK(std::min({hits[0], hits[1], prunes[0], prunes[1]}) > 1000);
	CHECK(!pruned_by_vertices_nosqrt(0, 1, .5, -1, 0, kInf, kInf, 1));
	CHECK(!rays_cross_valid(0, -1, .2, 0, -1, .6) && rays_cross_valid(0, -1, .5, 2, -1, .6));

	IndexedHeap4 heap;
	heap.init(500);
	std::vector<double> key(500, kInf);
	for (int i = 0; i < 3000; ++i) {
		const int v = int(rng() % 500);
		const double k = double(rng() % 40);
		heap.push_or_decrease(v, k), key[v] = std::min(key[v], k);
	}
	std::pair<double, int> last{-1, -1};
	for (; !heap.empty(); key[last.second] = kInf) {
		const double top = heap.top_key();
		const std::pair<double, int> now{top, heap.pop_min()};
		CHECK(last < now && key[now.second] == top);
		last = now;
	}
	CHECK(std::all_of(key.begin(), key.end(), [](double k) { return k == kInf; }));

	auto arena = std::make_unique<ChunkArena8>();
	SpinBarrier barrier(4);
	int turns = 0;  // guarded by the barrier alone
	std::atomic<int> wrong{0};
	const auto work = [&](int id) {
		for (int turn = 1; turn <= 25; ++turn) {
			const int base = arena->alloc_batch(100);
			for (int i = 0; i < 100; ++i) arena->at(base + i).count = id;
			barrier.arrive_and_wait([&] { ++turns; });
			wrong += turns != turn;
			for (int i = 0; i < 100; ++i) wrong += arena->at(base + i).count != id;
			barrier.arrive_and_wait();
		}
	};
	std::vector<std::thread> team;
	for (int id = 0; id < 4; ++id) team.emplace_back(work, id);
	for (auto& t : team) t.join();
	CHECK(wrong == 0 && turns == 25 && arena->used() == 10000);

	SoAScratch s;
	for (int i = 0; i < 100; ++i) s.ensure_extra(1), s.push_unchecked(i, 0, 0, 0, 0, 0, 0, i);
	CHECK(s.n == 100 && s.lo[99] == 99 && s.lo.size() % 8 == 0);
	std::vector<int32_t> spare;
	if (const int line = chain(FlatChunkStore8{})) return line;
	return chain(SegChunkStore8{arena.get(), &spare});
}

extern "C" int probe_mesh(const geo_mesh* g, int bfs) {
	const auto m = PreprocessedMesh::build(*g, bfs != 0);
	CHECK(m.nv == g->vertices && m.nh == g->half_edges);
	std::vector<int> old_to_new(m.nh, -1), degree(m.nv, 0);
	for (int h = 0; h < m.nh; ++h) old_to_new[m.new_to_old_h[h]] = h;
	CHECK(std::count(old_to_new.begin(), old_to_new.end(), -1) == 0);
	for (int v = 0; v < m.nv; ++v) {
		CHECK(m.old_to_new_v[m.new_to_old_v[v]] == v && m.bends[v] == g->bends[m.new_to_old_v[v]]);
		CHECK(bfs || m.new_to_old_v[v] == v);
	}
	for (int h = 0; h < m.nh; ++h) {
		const int old = m.new_to_old_h[h], t = g->twin[old], follow = m.next_he(h);
		const Hinge &e = m.hinges[h], &a = m.hinges[follow], &b = m.hinges[m.next_he(follow)];
		CHECK((bfs || old == h) && m.new_to_old_h[follow] == g->next[old]);
		CHECK(e.len == g->length[old] && m.new_to_old_v[e.v_left] == g->origin[old]);
		CHECK(e.v_right == a.v_left && m.back_apex[h].cy < 0);
		CHECK(near(std::hypot(m.back_apex[h].cx, m.back_apex[h].cy), b.len));
		CHECK(near(std::hypot(e.len - m.back_apex[h].cx, m.back_apex[h].cy), a.len));
		++degree[e.v_left], degree[e.v_right] += t < 0;
		if (t < 0) { CHECK(e.v_top == -1 && e.e_left == -1 && e.e_right == -1); continue; }
		const int l = m.next_he(old_to_new[t]), r = m.next_he(l);
		CHECK(e.top_y > 0 && near(std::hypot(e.top_x, e.top_y), e.left_len));
		CHECK(near(std::hypot(e.len - e.top_x, e.top_y), e.right_len));
		CHECK(e.left_len == m.hinges[l].len && e.right_len == m.hinges[r].len);
		CHECK(m.hinges[l].v_left == e.v_left && m.hinges[r].v_left == e.v_top);
		CHECK(e.e_left == (m.hinges[l].v_top < 0 ? -1 : l));
		CHECK(e.e_right == (m.hinges[r].v_top < 0 ? -1 : r));
	}
	CHECK(int(m.spokes.size()) == m.nh && int(m.opps.size()) == m.nh);
	CHECK(int(m.inc_hes.size()) == 2 * m.nh);
	for (int v = 0; v < m.nv; ++v) {
		for (int i = m.spoke_start[v]; i < m.spoke_start[v + 1]; ++i)
			CHECK(m.hinges[m.spokes[i]].v_left == v);
		for (int i = m.inc_he_start[v]; i < m.inc_he_start[v + 1]; ++i)
			CHECK(m.hinges[m.inc_hes[i]].v_left == v || m.hinges[m.inc_hes[i]].v_right == v);
		for (int i = m.opp_start[v]; i < m.opp_start[v + 1]; ++i) {
			const auto& o = m.opps[i];
			CHECK(m.hinges[m.next_he(o.h0)].v_right == v && o.opp_v == m.hinges[o.h0].v_top);
			CHECK((o.h1 < 0) == (o.opp_v < 0));
			CHECK(o.h1 < 0 || m.hinges[o.h1].v_left == m.hinges[o.h0].v_right);
		}
		std::vector<int> around;
		for (int i = m.nbr_start[v]; i < m.nbr_start[v + 1]; ++i) around.push_back(m.nbrs[i].v);
		std::sort(around.begin(), around.end());
		CHECK(int(around.size()) == degree[v]);
		CHECK(std::adjacent_find(around.begin(), around.end()) == around.end());
	}
	const int count = std::min(m.nh, 4096);
	std::vector<double> sample;
	for (int64_t i = 0; i < count; ++i) sample.push_back(g->length[i * m.nh / count]);
	std::sort(sample.begin(), sample.end());
	CHECK(m.p10_edge_len == sample[count / 10] && m.mean_edge_len >= sample[0]);
	return 0;
}
"""

# A plain one-thread solver around propagate_chain_pure, for either store.
SOLVER = r"""
#include "geo_v5_propagate.hpp"
using namespace geo_v5;
static std::unique_ptr<RecordArena> records;

template <bool Keep, class Store>
static void solve(Store& store, const geo_mesh& g, const int* roots, int count, bool case56,
	double* out, int* links, Stats& st) {
	const auto m = PreprocessedMesh::build(g);
	PathRecorder recorder{records.get()};
	std::vector<double> dist(m.nv, kInf);
	std::vector<EdgeList> lists(m.nh);
	IndexedHeap4 heap;  // half-edges, then vertices
	heap.init(m.nh + m.nv);
	SoAScratch cur;
	std::vector<int32_t> idx_l, idx_r;
	const auto improve = [&](int v, double d, int link) {
		if (!(d < dist[v])) return;
		dist[v] = d, links[m.new_to_old_v[v]] = link;
		if (m.bends[v] || d == 0.0) heap.push_or_decrease(m.nh + v, d);
	};
	const auto append = [&](int h, EdgeList made) {
		if (made.head < 0) return;
		(lists[h].tail < 0 ? lists[h].head : store.at(lists[h].tail).next) = made.head;
		lists[h].tail = made.tail;
		double low = kInf;
		for (int k = made.head; k >= 0; k = store.at(k).next)
			for (int i = 0; i < store.at(k).count; ++i) {
				const Chunk8& c = store.at(k);
				const double x = std::clamp(c.px[i], c.lo[i], c.hi[i]) - c.px[i];
				low = std::min(low, c.d[i] + std::hypot(x, c.py[i]));
			}
		heap.push_or_decrease(h, low);
	};
	for (int i = 0; i < count; ++i) improve(m.old_to_new_v[roots[i]], 0.0, kNoLink);
	while (!heap.empty()) {
		const int item = heap.pop_min(), v = item - m.nh;
		if (v < 0) {
			const Hinge& e = m.hinges[item];
			const int head = lists[item].head;
			lists[item] = {};
			const auto old = [&](int h) { return h < 0 ? -1 : m.new_to_old_h[h]; };
			Chunk8Builder<Store, Keep> left{store, &recorder}, right{store, &recorder};
			double best;
			int link;
			VtpKernels::propagate_chain_pure<Keep>(store, cur, idx_l, idx_r, st, head, e,
				m.back_apex[item], dist[e.v_left], dist[e.v_right], dist[e.v_top], case56, best, link,
				left, right, old(e.e_left), old(e.e_right), &recorder);
			improve(e.v_top, best, link);
			append(e.e_left, left.list), append(e.e_right, right.list);
			continue;
		}
		const int link = -1 - m.new_to_old_v[v];
		for (int i = m.nbr_start[v]; i < m.nbr_start[v + 1]; ++i)
			improve(m.nbrs[i].v, dist[v] + m.nbrs[i].len, link);
		for (int i = m.opp_start[v]; i < m.opp_start[v + 1]; ++i) {
			const int h = m.opps[i].h0;
			if (m.opps[i].h1 < 0) continue;
			Chunk8Builder<Store, Keep> made{store, &recorder};
			++st.windows_created;
			made.push(0, m.hinges[h].len, m.back_apex[h].cx, m.back_apex[h].cy, dist[v],
				kLoApex | kHiApex, m.new_to_old_h[h], link);
			append(h, made.list);
		}
	}
	for (int v = 0; v < m.nv; ++v) out[m.new_to_old_v[v]] = dist[v];
}

// Returns the number of path records, or -1 if a chunk leaked.
extern "C" int probe_solve(const geo_mesh* g, const int* roots, int count, int segmented, int keep,
	int case56, double* out, int* links, int64_t* stats) {
	records = std::make_unique<RecordArena>();
	const auto arena = std::make_unique<ChunkArena8>();
	std::vector<int32_t> spare;
	FlatChunkStore8 flat;
	SegChunkStore8 seg{arena.get(), &spare};
	Stats st;
	std::fill_n(links, g->vertices, kNoLink);
	const auto run = [&](auto& store) {
		if (keep) solve<true>(store, *g, roots, count, case56, out, links, st);
		else solve<false>(store, *g, roots, count, case56, out, links, st);
	};
	if (segmented) run(seg);
	else run(flat);
	const int64_t all[] = {st.windows_created, st.windows_propagated, st.windows_pruned_vtx,
		st.windows_pruned_pair, st.windows_prepruned, st.fast1_pops};
	std::copy(std::begin(all), std::end(all), stats);
	const size_t freed = segmented ? spare.size() : flat.free_ids.size();
	return freed == (segmented ? size_t(arena->used()) : flat.pool.size()) ? records->used() : -1;
}
extern "C" void probe_records(int* out) {
	for (int i = 0; i < records->used(); ++i, out += 2)
		out[0] = records->at(i).half, out[1] = records->at(i).link;
}
"""

# The same entry points for the real solvers: 1, 4, 7, ... threads instead of a choice of store.
WAVEFRONT = r"""
#include "geo_v5_mt.hpp"
using namespace geo_v5;
static std::unique_ptr<RecordArena> records;

extern "C" int probe_solve(const geo_mesh* g, const int* roots, int count, int more, int keep,
	int case56, double* out, int* links, int64_t* stats) {
	records = std::make_unique<RecordArena>();
	const auto m = PreprocessedMesh::build(*g);
	Stats st;
	const auto run = [&]<bool Keep>(std::bool_constant<Keep>, int* to, RecordArena* arena) {
		if (more) solve_mt_impl<Keep>(m, roots, count, 1 + 3 * more, case56, out, to, arena, st);
		else solve_1t_impl<Keep>(m, roots, count, case56, out, to, arena, st);
	};
	if (keep) run(std::true_type{}, links, records.get());
	else run(std::false_type{}, nullptr, nullptr);
	const int64_t all[] = {st.windows_created, st.windows_propagated, st.windows_pruned_vtx,
		st.windows_pruned_pair, st.windows_prepruned, st.fast1_pops};
	std::copy(std::begin(all), std::end(all), stats);
	return records->used();
}
extern "C" void probe_records(int* out) {
	for (int i = 0; i < records->used(); ++i, out += 2)
		out[0] = records->at(i).half, out[1] = records->at(i).link;
}
"""


def begin_compile(source, *flags):
    compiler = native_build.find_tool("c++", "g++", "clang++")
    command = [compiler, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pthread", *flags]
    command += [f"-I{ROOT / 'include'}", f"-I{ROOT / 'src/v5'}", str(source)]
    log = tempfile.TemporaryFile("w+")
    return subprocess.Popen(command, stdout=log, stderr=log), log


def finish_compile(process, log):
    process.wait(timeout=120)
    log.seek(0)
    messages = log.read()
    assert process.returncode == 0 and not messages, messages


CODES = {"probe": PROBE, "kernels": SOLVER, "solvers": WAVEFRONT}
KINDS = {"scalar": [], "host": ["-march=native"]}  # the host build has AVX2 where the CPU does
SYNTAX = {"plain": [], "avx2": ["-mavx2"], "fma": ["-mavx2", "-mfma"]}
JOBS = [("probe", "scalar"), *itertools.product(["kernels", "solvers"], [*KINDS, "plain"])]
JOBS += [("kernels", "avx2"), ("kernels", "fma")]  # the solver headers have no code for either


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    """Compiles all JOBS at once, which take most of the time here. Call it to wait for one."""
    root, opt_level, running = tmp_path_factory.mktemp("compiled"), 1, {}

    def finish(name, kind):
        finish_compile(*running[name, kind])
        return root / f"{name}-{kind}.so"

    try:
        for name, kind in JOBS:
            source = root / f"{name}-{kind}.cpp"
            source.write_text(CODES[name])
            if kind in SYNTAX:
                flags = ["-fsyntax-only", *SYNTAX[kind]]
            else:
                output = str(source.with_suffix(".so"))
                flags = [*KINDS[kind], f"-O{opt_level}", "-fPIC", "-shared", "-o", output]
            running[name, kind] = begin_compile(source, *flags)
        yield finish
    finally:
        for process, log in running.values():
            process.kill()  # does nothing to one that has finished
            process.wait()
            log.close()


@pytest.fixture(scope="module")
def probe(compiled):
    return ctypes.CDLL(compiled("probe", "scalar"))


@pytest.fixture(scope="module")
def queries():
    ball, found = mesh_io.icosphere_mesh(2), []
    meshes = [ball, mesh_io.without_faces(ball, range(16)), mesh_io.genus_two_mesh()]
    for mesh in [*meshes, mesh_io.saddle_mesh(2), mesh_io.torus_mesh(16, 8, 2.0, 0.7)]:
        nv = len(mesh.vertices)
        for sources in ([0], [1, nv // 3, nv - 1]):
            expected = oracle_vtp.solve_reference_geodesics(mesh, sources).distances
            found.append((mesh, sources, expected))
    return found


def test_headers_define_v5_structures():
    types, mesh = TYPES.read_text(), MESH.read_text()
    for name in TYPE_NAMES:
        assert re.search(rf"\b(?:struct|class)\s+(?:alignas\(64\)\s+)?{name}\b", types), name
    for name in PREDICATES:
        assert re.search(rf"inline bool {name}\(", types), name
    for name in MESH_NAMES:
        assert re.search(rf"\b{name}\b", mesh), name
    assert "static_assert(sizeof(Hinge) == 64)" in types
    assert "static_assert(sizeof(Chunk8) == 384)" in types
    assert len(TYPES.read_bytes()) <= 20 * 1024 and len(MESH.read_bytes()) <= 12 * 1024
    assert package.audit_v5_sources() == ()


def test_headers_pass_strict_syntax_check(tmp_path, compiled):  # the others compile meanwhile
    unit = tmp_path / "unit.cpp"
    unit.write_text('#include "geo_v5_mesh.hpp"\ngeo_v5::WorkerCtx context;\n')
    finish_compile(*begin_compile(unit, "-fsyntax-only"))
    assert list(tmp_path.iterdir()) == [unit]


def test_kernel_headers_are_complete():
    project, propagate = PROJECT.read_text(), PROPAGATE.read_text()
    wanted = """project_nosqrt( check_pair_soa( check_disjoint_crossing_nodiv( kRule2Eps
    rays_cross_valid( lo[y]=lo[x] hi[y]=hi[x] loser_of_overlap(i1,i2) loser_of_overlap(i2,i1)
    loser_of_disjoint(i1,i2) loser_of_disjoint(i2,i1) flags[l]&kHiApex flags[r]&kLoApex
    px[l]<=hi[l]&&px[r]>=lo[r] project_batch( k3==k0+3 _mm256_fmadd_pd (a_lo==0.0)?+kLoApex
    (a_hi==base_len)?+kHiApex keep_mask==0xF&&cb.list.tail>=0&&store.at(cb.list.tail).count<=4
    memcpy(c.lo+at ifconstexpr(KeepPaths)""".split()
    assert [w for w in wanted if w not in "".join(project.split())] == []
    wanted = """structVtpKernels propagate_chain_pure( first_ch.count==1&&first_ch.next<0
    ++st.fast1_pops cb.list.tail=head_cid if(!recycled)store.release(head_cid)
    __builtin_prefetch(&store.at(nxt),0,1) pmask==0 pruned_by_vertices_x4( check_pair_soa(
    find_separating_point( mid_mask!=0xF _mm256_blendv_pd kPathHitEps kRule1SpEps
    hi<sp_lo_thr&&rays_cross_valid(list_px,list_py,list_sp lo>sp_hi_thr&&rays_cross_valid(
    project_batch<false,KeepPaths> project_batch<true,KeepPaths>""".split()
    assert [w for w in wanted if w not in "".join(propagate.split())] == []
    assert len(project.encode()) <= 18 * 1024 and len(propagate.encode()) <= 20 * 1024
    assert {PROJECT, PROPAGATE} <= {ROOT / rel for rel in v5_engine.V5_NATIVE_HEADERS}
    assert package.audit_v5_sources() == ()


def test_solver_headers_are_complete():
    one, many = ("".join(path.read_text().split()) for path in (ONE, MANY))
    wanted = """#include"geo_v5_propagate.hpp" structSolverV5Base voidsolve_1t_impl( prepend_chain(
    IndexedHeap4heap_; FlatChunkStore8store; emit_pseudo=[&](int32_tv,boolinside_traversed)
    append_chain( to.count+from.count>8 store.release(c.head) emit_pseudo(v,source_count>1)
    if(source_count>1)drain(); VtpKernels::propagate_chain_pure<KeepPaths>(""".split()
    assert [w for w in wanted if w not in one] == []
    wanted = """#include"geo_v5_1t.hpp" voidsolve_mt_impl( ChunkArena8arena; SegChunkStore8{&arena
    SpinBarriersync_mid(T),sync_end(T); min_delta=0.25*pm.p10_edge_len max_delta=3.5*pm.p10_edge_len
    cur_delta=1.8*pm.p10_edge_len kMaxBandVerts=2048 kTailCarryThresh=128
    superstep_reemits*25>last_band_sz superstep_reemits*100<last_band_sz&&last_band_sz<1024
    std::clamp(hsz/2,64,kMaxBandVerts) return(v>>4)%T; return(e>>4)%T; std::atomic_ref<uint8_t>
    caseTaskKind::kActivateBand: caseTaskKind::kReemitSaddles: caseTaskKind::kPropSubstep:
    std::jthread kStealBlock=16; work_cursor.fetch_add(kStealBlock merge_vtx_updates(id);
    merge_chains(id,&WorkerCtx::left_out,true); merge_chains(id,&WorkerCtx::right_out,false);
    sync_end.arrive_and_wait(on_step_end)""".split()
    assert [w for w in wanted if w not in many] == []
    assert not re.search("__AVX|__FMA|_mm|#if", one + many)  # see JOBS
    assert len(ONE.read_bytes()) <= 12 * 1024 and len(MANY.read_bytes()) <= 24 * 1024
    assert {ONE, MANY} <= {ROOT / rel for rel in v5_engine.V5_NATIVE_HEADERS}
    assert package.audit_v5_sources() == ()


# Instantiates both stores or both solvers, with and without paths.
@pytest.mark.parametrize(("name", "kind"), [job for job in JOBS if job[1] in SYNTAX])
def test_kernels_pass_strict_syntax_check(compiled, name, kind):
    assert not compiled(name, kind).exists()


@pytest.mark.parametrize("name", ["kernels", "solvers"])
@pytest.mark.parametrize("kind", KINDS)
def test_kernels_solve_exactly(compiled, queries, kind, name):
    library, fast_pops, crossings = ctypes.CDLL(compiled(name, kind)), 0, 0
    for mesh, sources, expected in queries:
        nv, pruned = len(mesh.vertices), {}
        (header, *owners), roots = _checked_input(mesh, sources)
        for mode in np.ndindex(2, 2, 2):  # segmented or threaded, keep, case56
            found, links, stats = np.empty(nv), np.empty(nv, np.int32), np.empty(6, np.int64)
            out = found.ctypes, links.ctypes, stats.ctypes
            used = library.probe_solve(header, roots.ctypes, len(roots), *mode, *out)
            assert used >= 0 and stats[0] == stats[1:5].sum()
            np.testing.assert_allclose(found, expected, rtol=1e-12, atol=0)
            fast_pops, pruned[mode] = fast_pops + stats[5], stats[3]
            if not mode[1]:
                assert used == 0
                continue
            records = np.empty((used, 2), np.int32)
            library.probe_records(records.ctypes)
            strips = records.tolist()
            parents = tuple(_parent_record(link, strips) for link in links.tolist())
            result = oracle_vtp.GeodesicResult(owners[0], tuple(sources), found, parents, 0, 0)
            for vertex in np.flatnonzero(np.isfinite(found))[::7]:
                trace = oracle_vtp.trace_path(result, int(vertex))
                report = oracle_vtp.verify_path_unfolding(mesh, trace)
                assert report.passed and report.max_turning_angle < 1e-10
        # One thread takes windows in such good order that only many threads need the rule here.
        crossings += any(pruned[more, 0, 0] != pruned[more, 0, 1] for more in (0, 1))
    assert fast_pops > 0 and crossings > 0
    if name == "kernels":
        return
    # Not even paths depend on the thread count, though this mesh has many ties.
    (header, *owners), roots = _checked_input(mesh_io.icosphere_mesh(4), [0, 99])
    nv, runs = len(owners[0].vertices), set()
    for more in (1, 1, 2, 5):
        found, links, stats = np.empty(nv), np.empty(nv, np.int32), np.empty(6, np.int64)
        out = found.ctypes, links.ctypes, stats.ctypes
        used = library.probe_solve(header, roots.ctypes, len(roots), more, 1, 1, *out)
        records = np.empty((used, 2), np.int32)
        library.probe_records(records.ctypes)
        strips = records.tolist()
        parents = [_parent_record(link, strips) for link in links.tolist()]
        runs.add((found.tobytes(), stats.tobytes(), repr(parents)))
    assert len(runs) == 1


def test_core_primitives(probe):
    line = probe.probe_core()
    assert line == 0, PROBE.splitlines()[line - 1]


def test_preprocessed_mesh(probe):
    ball = mesh_io.icosphere_mesh(3)
    meshes = [ball, mesh_io.without_faces(ball, range(16)), mesh_io.genus_two_mesh()]
    for mesh in [*meshes, mesh_io.saddle_mesh(2), mesh_io.tetrahedron_mesh()]:
        (header, *_owners), _roots = _checked_input(mesh, [0])
        for bfs in (0, 1):
            line = probe.probe_mesh(header, bfs)
            assert line == 0, PROBE.splitlines()[line - 1]


def test_build_requires_every_header(tmp_path):
    # Not copied from the checkout, whose directories may be read-only.
    for missing in v5_engine.V5_NATIVE_HEADERS:
        root = tmp_path / missing.replace("/", "-")
        for rel in {*v5_engine.V5_NATIVE_HEADERS} - {missing}:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).touch()
        with patch.object(v5_engine, "_run", side_effect=AssertionError("compiler invoked")):
            with pytest.raises(native_build.NativeBuildError) as failure:
                package.build_v5_library(native_root=root)
        assert str(failure.value) == f"missing native header: {missing}"


def test_activation_witness(tmp_path):
    for name in ("first.json", "second.json"):
        witness = {"build_v5_library": package.build_v5_library().parent.name}
        witness["audit_v5_sources"] = package.audit_v5_sources()
        witness["headers"] = v5_engine.V5_NATIVE_HEADERS
        (tmp_path / name).write_text(json.dumps(witness, sort_keys=True))
    assert (tmp_path / "first.json").read_bytes() == (tmp_path / "second.json").read_bytes()
