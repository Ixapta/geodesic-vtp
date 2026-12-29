// in_repo_scalar_vtp: single-threaded vertex-ordered triangle propagation, not the published VTP
// program. Vertices leave a queue in order of distance and open their triangles, which the window
// lists waiting on the edges then cross. Overlapping windows trim each other.
#include <algorithm>
#include <cmath>
#include <deque>
#include <functional>
#include <list>
#include <queue>
#include <vector>

#include "geo_abi.h"

namespace {

constexpr double kKeep = 1.0 - 1e-12, kVertexSnap = 1e-12;

// Rays from the pseudo-source (x, y), at distance d, through [lo, hi] on an edge.
struct Window {
	double lo, hi, x, y, d;
	double at(double p) const { return d + std::sqrt((p - x) * (p - x) + y * y); }
};
using WindowList = std::list<Window>;

class ScalarVtp {
 public:
	explicit ScalarVtp(const geo_mesh& mesh)
		: distance(mesh.vertices, HUGE_VAL), m_(mesh), open_(mesh.vertices),
		angle_(mesh.half_edges), lists_(mesh.half_edges), leaving_(mesh.vertices) {
		for (int h = 0; h < m_.half_edges; ++h) {
			const double base = m_.length[h], far = m_.length[m_.next[h]];
			const double near = m_.length[m_.next[m_.next[h]]];
			const double ratio = (base * base + near * near - far * far) / (2.0 * base * near);
			angle_[h] = std::acos(std::clamp(ratio, -1.0, 1.0));
			leaving_[m_.origin[h]].push_back(h);
		}
	}

	void solve(const int* sources, int count) {
		for (int i = 0; i < count; ++i) improve(sources[i], 0.0);
		while (!queue_.empty()) {
			const auto [value, v] = queue_.top();
			queue_.pop();
			if (value > distance[v]) continue;
			open_[v] = 1;
			const bool emits = m_.bends[v] != 0 || value == 0.0;
			for (const int h : leaving_[v]) {
				const int facing = m_.next[h], last = m_.next[facing];
				const double turn = angle_[facing], near = m_.length[h];
				improve(m_.origin[facing], value + near);
				improve(m_.origin[last], value + m_.length[last]);
				if (emits)
					add(facing, {0.0, m_.length[facing], near * std::cos(turn), near * std::sin(turn), value});
				for (const int side : {h, facing, last}) wake(m_.twin[side]);
			}
			while (!ready_.empty()) {
				const int h = ready_.front();
				ready_.pop_front();
				WindowList moving;
				moving.swap(lists_[h]);
				for (const Window& w : moving) cross(h, w);
			}
		}
	}

	std::vector<double> distance;

 private:
	void improve(int v, double value) {
		if (value < distance[v]) queue_.emplace(distance[v] = value, v);
	}

	void wake(int h) {
		if (h >= 0 && !lists_[h].empty()) ready_.push_back(h);
	}

	void cross(int h, const Window& w) {
		const int t = m_.twin[h], left = m_.next[t], right = m_.next[left];
		const double base = m_.length[h], span = m_.length[left], turn = angle_[left];
		const double px = w.x - span * std::cos(turn), py = w.y + span * std::sin(turn);
		const double hit = w.x - px * w.y / py;  // of the ray to the third vertex
		const double snap = kVertexSnap * base;
		if (w.lo - snap <= hit && hit <= w.hi + snap)
			improve(m_.origin[right], w.d + std::hypot(px, py));
		const auto mirror = [](const Window& u, double size) {
			return Window{size - u.hi, size - u.lo, size - u.x, u.y, u.d};
		};
		if (w.lo < hit) pass(w, hit, base, span, turn, distance[m_.origin[t]], left, std::identity{});
		if (w.hi > hit) {
			const double far = m_.length[right];
			pass(mirror(w, base), base - hit, base, far, angle_[t], distance[m_.origin[h]], right,
				[&](const Window& child) { return mirror(child, far); });
		}
	}

	// Turns the pseudo-source into the frame of the side that shares a corner with h.
	void pass(const Window& w, double hit, double base, double span, double turn, double beyond,
		int side, const auto& frame) {
		const double ux = std::cos(turn), uy = std::sin(turn);
		const double radius = std::hypot(w.x, w.y), angle = std::atan2(w.y, w.x) + turn;
		const auto cut = [&](double r, double flat) {
			const double slope = ux * w.y + uy * (w.x - r);
			return slope > 0.0 ? std::min(span, w.y * r / slope) : flat;
		};
		const Window child{cut(w.lo, 0.0), w.hi >= hit ? span : cut(w.hi, span),
			radius * std::cos(angle), radius * std::sin(angle), w.d};
		// A shorter route over the far end of h hides the child.
		const double around = beyond + std::hypot(base * ux - child.lo, base * uy);
		if (child.at(child.lo) * kKeep <= around) add(side, frame(child));
	}

	void add(int h, const Window& w) {
		const double base = m_.length[h];
		const int t = m_.twin[h], a = m_.origin[h], b = m_.origin[m_.next[h]];
		if (t < 0 || !(w.lo < w.hi) || !(w.y > kVertexSnap * base)) return;
		if (w.at(w.hi) * kKeep > distance[a] + w.hi) return;
		if (w.at(w.lo) * kKeep > distance[b] + (base - w.lo)) return;
		const bool idle = lists_[h].empty();
		insert(lists_[h], w);
		if (idle && (open_[a] | open_[b] | open_[m_.origin[m_.next[m_.next[t]]]]) != 0) wake(h);
	}

	// Cuts the farther of two windows wherever the nearer one covers it.
	static void insert(WindowList& list, Window w) {
		for (auto it = list.begin(); it != list.end();) {
			const double s = std::max(w.lo, it->lo), e = std::min(w.hi, it->hi);
			const int order = s < e ? compare(w, *it, s, e) : 0;
			Window& far = order > 0 ? w : *it;
			const Window before{far.lo, s, far.x, far.y, far.d};
			if (order != 0) far.lo = e;
			if (order != 0 && before.lo < s) list.insert(it, before);
			if (!(w.lo < w.hi)) return;
			it = it->lo < it->hi ? std::next(it) : list.erase(it);
		}
		list.push_back(w);
	}

	// 1 if v covers u on [s, e], -1 for the reverse, else 0. Their difference turns only on the
	// line through the two pseudo-sources.
	static int compare(const Window& u, const Window& v, double s, double e) {
		const auto sign = [&](double p) {
			const double fu = u.at(p), fv = v.at(p);
			return fu * kKeep > fv ? 1 : fv * kKeep > fu ? -1 : 0;
		};
		const double turn = u.x + (v.x - u.x) * u.y / (u.y - v.y);
		const auto [least, most] = std::minmax({sign(s), sign(e), s < turn && turn < e ? sign(turn) : 0});
		return least * most < 0 ? 0 : least + most;
	}

	const geo_mesh m_;
	std::vector<unsigned char> open_;
	std::vector<double> angle_;  // at the origin of each half-edge
	std::vector<WindowList> lists_;
	std::vector<std::vector<int>> leaving_;
	using Entry = std::pair<double, int>;
	std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue_;
	std::deque<int> ready_;
};

}  // namespace

int geo_scalar_vtp_solve(const geo_mesh* mesh, const int* sources, int source_count,
	double* distances) {
	try {
		ScalarVtp solver(*mesh);
		solver.solve(sources, source_count);
		std::copy(solver.distance.begin(), solver.distance.end(), distances);
		return GEO_OK;
	} catch (...) {
		return GEO_NO_MEMORY;
	}
}
