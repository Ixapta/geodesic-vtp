// A triangle mesh prepared for the v5 engine: immutable, and reusable for any sources.
#pragma once
#include "geo_v5_types.hpp"

namespace geo_v5 {

// Indices are new ones unless called old. Half-edges 3 f, 3 f + 1 and 3 f + 2 go around face f.
struct PreprocessedMesh {
	struct OppEdge {     // the edge facing a vertex v in one of the faces around it
		int32_t h0, h1;  // in the face of v and beyond, or h1 = -1 on the boundary
		int32_t opp_v;   // apex of the face beyond, or -1
	};

	int32_t nv = 0, nh = 0;
	double mean_edge_len = 0.0, p10_edge_len = 0.0;  // the latter from a sample
	std::vector<int32_t> old_to_new_v, new_to_old_v, new_to_old_h;
	std::vector<Hinge> hinges;         // by half-edge
	std::vector<BackApex> back_apex;   // by half-edge
	std::vector<uint8_t> bends;        // by vertex: whether geodesics may bend there

	// By vertex v, items start[v] .. start[v + 1] - 1 of each array.
	std::vector<int32_t> spoke_start, spokes;  // half-edges leaving v
	std::vector<int32_t> nbr_start;
	std::vector<Neighbor> nbrs;                   // across every edge at v, the boundary included
	std::vector<int32_t> inc_he_start, inc_hes;  // half-edges leaving or entering v
	std::vector<int32_t> opp_start;
	std::vector<OppEdge> opps;  // one per face at v

	static int32_t next_he(int32_t h) { return h % 3 == 2 ? h - 2 : h + 1; }

	// The input must be a valid half-edge structure of triangles, as in geo_mesh.
	[[nodiscard]] static PreprocessedMesh build(int32_t n_verts, int32_t n_he,
		const int32_t* next_in, const int32_t* twin_in, const int32_t* origin_in,
		const double* length_in, const uint8_t* bends_in, bool reorder_bfs = true) {
		PreprocessedMesh m;
		m.nv = n_verts, m.nh = n_he;
		m.measure_edges(length_in);
		m.number(next_in, origin_in, reorder_bfs);
		m.bends.resize(n_verts);
		for (int32_t v = 0; v < n_verts; ++v) m.bends[v] = bends_in[m.new_to_old_v[v]];

		std::vector<int32_t> old_to_new_h(n_he);
		for (int32_t h = 0; h < n_he; ++h) old_to_new_h[m.new_to_old_h[h]] = h;
		m.unfold(next_in, twin_in, origin_in, length_in, old_to_new_h);
		m.connect(twin_in, old_to_new_h);
		return m;
	}

	[[nodiscard]] static PreprocessedMesh build(const geo_mesh& g, bool reorder_bfs = true) {
		return build(g.vertices, g.half_edges, g.next, g.twin, g.origin, g.length, g.bends,
			reorder_bfs);
	}

private:
	void measure_edges(const double* length) {
		if (nh == 0) return;
		double sum = 0.0;
		for (int32_t h = 0; h < nh; ++h) sum += length[h];
		mean_edge_len = sum / nh;
		// The tenth percentile of at most 4096 half-edges, evenly strided over all of them.
		const int32_t count = std::min(nh, 4096);
		std::vector<double> sample(count);
		for (int32_t i = 0; i < count; ++i) sample[i] = length[int64_t(i) * nh / count];
		std::nth_element(sample.begin(), sample.begin() + count / 10, sample.end());
		p10_edge_len = sample[count / 10];
	}

	// Numbers vertices in breadth-first order and faces as the search meets them, so that what is
	// near on the surface is near in memory. Otherwise both keep their order.
	void number(const int32_t* next, const int32_t* origin, bool reorder_bfs) {
		old_to_new_v.assign(nv, -1);
		new_to_old_v.reserve(nv);
		new_to_old_h.reserve(nh);
		std::vector<uint8_t> placed(nh, 0);
		const auto add_vertex = [&](int32_t v) {
			if (old_to_new_v[v] >= 0) return;
			old_to_new_v[v] = int32_t(new_to_old_v.size());
			new_to_old_v.push_back(v);
		};
		const auto add_face = [&](int32_t first) {
			for (int32_t h = first; !placed[h]; h = next[h]) {
				placed[h] = 1;
				new_to_old_h.push_back(h);
			}
		};
		if (!reorder_bfs) {
			for (int32_t v = 0; v < nv; ++v) add_vertex(v);
			for (int32_t h = 0; h < nh; ++h) add_face(h);
			return;
		}
		std::vector<int32_t> start, leaving;
		fill_csr(start, leaving, [&](const auto& add) {
			for (int32_t h = 0; h < nh; ++h) add(origin[h], h);
		});
		size_t done = 0;  // new_to_old_v is the queue
		for (int32_t root = 0; root < nv; ++root) {
			add_vertex(root);
			for (; done < new_to_old_v.size(); ++done) {
				const int32_t v = new_to_old_v[done];
				for (int32_t i = start[v]; i < start[v + 1]; ++i) {
					const int32_t h = leaving[i], second = next[h];
					add_face(h);
					add_vertex(origin[second]);
					add_vertex(origin[next[second]]);
				}
			}
		}
	}

	void unfold(const int32_t* next, const int32_t* twin, const int32_t* origin,
		const double* length, const std::vector<int32_t>& old_to_new_h) {
		// Apex of the face of an old half-edge, in the frame where that face lies above it.
		const auto apex = [&](int32_t h) -> BackApex {
			const int32_t facing = next[h], last = next[facing];
			const double base = length[h], far = length[facing], near = length[last];
			return {(base * base + (near - far) * (near + far)) / (2.0 * base),
				quadruple_area(base, far, near) / (2.0 * base)};
		};
		const auto vertex = [&](int32_t h) { return old_to_new_v[origin[h]]; };
		const auto open = [&](int32_t h) { return twin[h] < 0 ? -1 : old_to_new_h[h]; };
		hinges.resize(nh);
		back_apex.resize(nh);
		for (int32_t h = 0; h < nh; ++h) {
			const int32_t old = new_to_old_h[h], t = twin[old];
			const BackApex own = apex(old);
			back_apex[h] = {own.cx, -own.cy};
			Hinge& g = hinges[h];
			g = {length[old], 0.0, 0.0, 0.0, 0.0, vertex(old), vertex(next[old]), -1, -1, -1, 0};
			if (t < 0) continue;
			const int32_t left = next[t], right = next[left];
			const BackApex top = apex(t);  // from the other end of the edge
			g.top_x = g.len - top.cx, g.top_y = top.cy;
			g.left_len = length[left], g.right_len = length[right];
			g.v_top = vertex(right), g.e_left = open(left), g.e_right = open(right);
		}
	}

	void connect(const int32_t* twin, const std::vector<int32_t>& old_to_new_h) {
		fill_csr(spoke_start, spokes, [&](const auto& add) {
			for (int32_t h = 0; h < nh; ++h) add(hinges[h].v_left, h);
		});
		fill_csr(nbr_start, nbrs, [&](const auto& add) {
			for (int32_t h = 0; h < nh; ++h) {
				const Hinge& g = hinges[h];
				add(g.v_left, Neighbor{g.v_right, g.len});
				if (g.v_top < 0) add(g.v_right, Neighbor{g.v_left, g.len});  // has no twin
			}
		});
		fill_csr(inc_he_start, inc_hes, [&](const auto& add) {
			for (int32_t h = 0; h < nh; ++h) add(hinges[h].v_left, h), add(hinges[h].v_right, h);
		});
		fill_csr(opp_start, opps, [&](const auto& add) {
			for (int32_t h = 0; h < nh; ++h) {
				const int32_t t = twin[new_to_old_h[h]];
				const int32_t facing_v = hinges[next_he(next_he(h))].v_left;
				add(facing_v, OppEdge{h, t < 0 ? -1 : old_to_new_h[t], hinges[h].v_top});
			}
		});
	}

	// visit(add) must call add(v, item) for the same items each time; they keep that order.
	template <class T, class Visit>
	void fill_csr(std::vector<int32_t>& start, std::vector<T>& items, const Visit& visit) const {
		start.assign(size_t(nv) + 1, 0);
		visit([&](int32_t v, const T&) { ++start[v + 1]; });
		for (int32_t v = 0; v < nv; ++v) start[v + 1] += start[v];
		items.resize(start[nv]);
		std::vector<int32_t> at(start.begin(), start.end() - 1);
		visit([&](int32_t v, const T& item) { items[at[v]++] = item; });
	}
};

}
