#include <algorithm>

#include "geo_solver.hpp"

namespace geo {

// Kahan's stable formula for four times the area of a triangle.
static double quadruple_area(double a, double b, double c) {
	if (a < b) std::swap(a, b);
	if (b < c) std::swap(b, c);
	if (a < b) std::swap(a, b);
	const double thin = std::max(0.0, (c - (a - b)) * (c + (a - b)));
	return std::sqrt((a + (b + c)) * (a + (b - c))) * std::sqrt(thin);
}

Surface::Surface(const geo_mesh& mesh)
	: m(mesh), apex_x(m.half_edges), apex_y(m.half_edges), hinges(m.half_edges),
	spoke_start(m.vertices + 1), spokes(m.half_edges) {
	for (int h = 0; h < m.half_edges; ++h) {
		const int facing = m.next[h];
		const double base = m.length[h], far = m.length[facing], near = m.length[m.next[facing]];
		apex_x[h] = (base * base + (near - far) * (near + far)) / (2.0 * base);
		apex_y[h] = quadruple_area(base, far, near) / (2.0 * base);
		mean_length += base / m.half_edges;
		++spoke_start[m.origin[h] + 1];
	}
	for (int v = 0; v < m.vertices; ++v) spoke_start[v + 1] += spoke_start[v];
	std::vector<int> slot = spoke_start;
	for (int h = 0; h < m.half_edges; ++h) {
		spokes[slot[m.origin[h]]++] = h;
		const int t = m.twin[h];
		if (t < 0) continue;
		const int left = m.next[t], right = m.next[left];
		const double size = m.length[h], l = m.length[left], r = m.length[right], y = apex_y[t];
		hinges[h] = {{size, l, (size - apex_x[t]) / l, y / l, r, apex_x[t] / r, y / r},
			{m.twin[left] < 0 ? -1 : left, m.twin[right] < 0 ? -1 : right},
			{m.origin[h], m.origin[t], m.origin[right]}};
	}
}

std::vector<double> Surface::edge_bounds(std::span<const int> sources) const {
	std::vector<double> best(m.vertices, kInf);
	std::vector<int> queue;
	const auto relax = [&](int v, double value) {
		if (!(value < best[v])) return;
		best[v] = value;
		queue.push_back(v);
	};
	for (const int s : sources) relax(s, 0.0);
	for (std::size_t i = 0; i < queue.size(); ++i) {
		const int v = queue[i];
		for (int k = spoke_start[v]; k < spoke_start[v + 1]; ++k) {
			const int facing = m.next[spokes[k]], last = m.next[facing];
			relax(m.origin[facing], best[v] + m.length[spokes[k]]);
			relax(m.origin[last], best[v] + m.length[last]);
		}
	}
	return best;
}

}  // namespace geo
