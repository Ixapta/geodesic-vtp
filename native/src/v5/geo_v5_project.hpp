// Rule 2B, and the projection of windows through a face onto its two far edges.
//
// Every rule drops only rays that a real route beats by more than rounding, so the order in which
// windows are compared affects the work but not the distances.
#pragma once
#include "geo_v5_mesh.hpp"

#if defined(__AVX2__) && defined(__FMA__)
#define GEO_V5_AVX2 1
#else
#define GEO_V5_AVX2 0
#endif

namespace geo_v5::vtp_detail {

inline constexpr double kWidthEps = 1e-15;  // narrower windows, relative to the edge, are empty

// Projects a window onto the edge of length span that leaves the origin in direction
// (cos_a, sin_a), sin_a > 0. In the frame of that edge its near end is the origin. False when no
// ray arrives, or, with prepruned set, when Rule 2A already discards all that do.
//
// The ray through (t, 0) meets the line of the edge at t * -py / den(t), where
// den(t) = -py * cos_a + (px - t) * sin_a, or not at all unless den(t) > 0.
inline bool project_nosqrt(double px, double py, double lo, double hi, double d, double cos_a,
	double sin_a, double span, double dv_near, double dv_far, double& o_lo, double& o_hi,
	double& o_px, double& o_py, bool& prepruned) {
	prepruned = false;
	const double cpx = px * cos_a + py * sin_a, cpy = py * cos_a - px * sin_a;
	if (!(cpy < -kWidthEps * span)) return false;  // rays along the edge, or from beyond it
	const double base = -py * cos_a, d_lo = base + (px - lo) * sin_a, d_hi = base + (px - hi) * sin_a;
	const double nlo = d_lo > 0.0 ? std::min(lo * -py / d_lo, span) : span;
	const double nhi = d_hi > 0.0 ? std::min(hi * -py / d_hi, span) : span;
	if (!(nhi > nlo + kWidthEps * span)) return false;
	o_lo = nlo, o_hi = nhi, o_px = cpx, o_py = cpy;
	prepruned = pruned_by_vertices_nosqrt(nlo, nhi, cpx, cpy, d, dv_near, dv_far, span);
	return !prepruned;
}

// The same for the left child a -> c, or the right child c -> b. The latter is the mirror image of
// a left child: near stands for b, and base_len - x for x.
template <bool kRight>
inline bool project_side(double& lo, double& hi, double& px, double& py, double d, double base_len,
	double cos_a, double sin_a, double span, double dv_near, double dv_far, Stats& st) {
	bool prepruned;
	if constexpr (kRight) {
		const double from = base_len - hi;
		hi = base_len - lo, lo = from, px = base_len - px;
	}
	const bool kept = project_nosqrt(px, py, lo, hi, d, cos_a, sin_a, span, dv_near, dv_far, lo, hi,
		px, py, prepruned);
	st.windows_created += kept || prepruned, st.windows_prepruned += prepruned;
	if constexpr (kRight) {
		const double from = span - hi;
		hi = span - lo, lo = from, px = span - px;
	}
	return kept;
}

// Whether the bounding ray of the child inside the face grazes b (left child) or a (right child).
template <bool kRight>
inline uint8_t apex_flags(double a_lo, double a_hi, double base_len) {
	return uint8_t(kRight ? ((a_lo == 0.0) ? +kLoApex : 0) : ((a_hi == base_len) ? +kHiApex : 0));
}

// Rule 2B for windows i1 and i2 of an edge of length len: 1 or 2 when that window is useless, else
// 0. May shorten either. ba is the apex of the face that the rays enter, so ba.cy > 0: disjoint
// windows can only be compared where their rays meet, which is past the edge.
inline int32_t check_pair_soa(SoAScratch& cur, int32_t i1, int32_t i2, double len,
	const BackApex& ba, bool enable_case56) {
	double *lo = cur.lo.data(), *hi = cur.hi.data();
	const double *px = cur.px.data(), *py = cur.py.data(), *d = cur.d.data();
	uint8_t* flags = cur.flags.data();

	// Cases 5 and 6: l lies left of r. The winner's ray nearest to the loser must not graze a
	// saddle apex, and the windows must lean towards each other.
	const auto loser_of_disjoint = [&](int32_t l, int32_t r) -> int32_t {
		if (!enable_case56 || !(px[l] <= hi[l] && px[r] >= lo[r])) return -1;
		if (!(flags[l] & kHiApex) && check_disjoint_crossing_nodiv(px[l], py[l], hi[l], d[l], px[r],
				py[r], hi[r], d[r], len, ba.cx, ba.cy)) return r;
		if (!(flags[r] & kLoApex) && check_disjoint_crossing_nodiv(px[r], py[r], lo[r], d[r], px[l],
				py[l], lo[l], d[l], len, ba.cx, ba.cy)) return l;
		return -1;
	};
	if (lo[i2] > hi[i1] || lo[i1] > hi[i2]) {
		const bool ordered = lo[i2] > hi[i1];
		const int32_t loser = ordered ? loser_of_disjoint(i1, i2) : loser_of_disjoint(i2, i1);
		return loser < 0 ? 0 : loser == i1 ? 1 : 2;
	}

	// Cases 1 to 4: an endpoint t of window x lies in window y. The winner at t also wins at every
	// point of its ray before t. All rays of the loser on one side of t cross that ray before the
	// edge, hence are useless, if the loser's source lies on the other side of it, and the winner's
	// source outside of the loser's rays. Both hold when one window leans further right than the
	// other at t and at the far end of those rays. The crossings are on the surface, not just in the
	// plane, since no vertex lies among the rays of a window.
	const auto leans_right = [&](int32_t i, int32_t j, double t) {
		// Ray i meets ray j beyond the edge once j has been moved right.
		return rays_cross_valid(px[i], py[i], t, px[j] + len, py[j], t + len);
	};
	const auto dist = [&](int32_t i, double t) {
		return d[i] + std::sqrt((t - px[i]) * (t - px[i]) + py[i] * py[i]);
	};
	const auto collapsed = [&](int32_t i) { return !(hi[i] > lo[i] + kWidthEps * len); };
	// The window that dies, or -1.
	const auto loser_of_overlap = [&](int32_t x, int32_t y) -> int32_t {
		if (lo[y] <= lo[x] && lo[x] <= hi[y] && leans_right(x, y, lo[x])) {
			const double t = lo[x], d1 = dist(x, t), d2 = dist(y, t);
			if (d2 < d1 * kRule2Eps && leans_right(x, y, hi[x])) return x;
			if (lo[y] < t && d1 < d2 * kRule2Eps && leans_right(x, y, lo[y])) {
				lo[y] = lo[x], flags[y] &= uint8_t(~kLoApex);
				if (collapsed(y)) return y;
			}
		}
		if (lo[y] <= hi[x] && hi[x] <= hi[y] && leans_right(y, x, hi[x])) {
			const double t = hi[x], d1 = dist(x, t), d2 = dist(y, t);
			if (d2 < d1 * kRule2Eps && leans_right(y, x, lo[x])) return x;
			if (hi[y] > t && d1 < d2 * kRule2Eps && leans_right(y, x, hi[y])) {
				hi[y] = hi[x], flags[y] &= uint8_t(~kHiApex);
				if (collapsed(y)) return y;
			}
		}
		return -1;
	};
	int32_t loser = loser_of_overlap(i1, i2);         // lo1 or hi1 in [lo2, hi2]: lo2 = lo1, hi2 = hi1
	if (loser < 0) loser = loser_of_overlap(i2, i1);  // lo2 or hi2 in [lo1, hi1]: lo1 = lo2, hi1 = hi2
	return loser < 0 ? 0 : loser == i1 ? 1 : 2;
}

#if GEO_V5_AVX2
// pruned_by_vertices_nosqrt for four windows, as a lane mask.
inline __m256d pruned_by_vertices_x4(__m256d lo, __m256d hi, __m256d px, __m256d py, __m256d d,
	__m256d dv_left, __m256d dv_right, __m256d len) {
	const __m256d inv = _mm256_set1_pd(kInvRule2Eps), zero = _mm256_setzero_pd();
	const __m256d rem_l = _mm256_fmsub_pd(_mm256_add_pd(dv_left, hi), inv, d);
	const __m256d rem_r = _mm256_fmsub_pd(_mm256_add_pd(dv_right, _mm256_sub_pd(len, lo)), inv, d);
	const __m256d to_hi = _mm256_sub_pd(hi, px), to_lo = _mm256_sub_pd(lo, px);
	const __m256d py2 = _mm256_mul_pd(py, py);
	const __m256d far_l = _mm256_cmp_pd(
		_mm256_fmadd_pd(to_hi, to_hi, py2), _mm256_mul_pd(rem_l, rem_l), _CMP_GT_OQ);
	const __m256d far_r = _mm256_cmp_pd(
		_mm256_fmadd_pd(to_lo, to_lo, py2), _mm256_mul_pd(rem_r, rem_r), _CMP_GT_OQ);
	const __m256d behind = _mm256_or_pd(
		_mm256_cmp_pd(rem_l, zero, _CMP_LT_OQ), _mm256_cmp_pd(rem_r, zero, _CMP_LT_OQ));
	return _mm256_or_pd(behind, _mm256_or_pd(far_l, far_r));
}
#endif

// Projects the windows idxs of cur, in ascending order, onto the left or the right child, and
// appends what survives to cb. dv_near and dv_far are distances of the end that the child shares
// with the edge, and of the apex. When paths are kept, recorder must be that of cb.
template <bool kRight, bool KeepPaths, typename Store>
inline void project_batch([[maybe_unused]] Store& store, SoAScratch& cur, Stats& st,
	const std::vector<int32_t>& idxs, double base_len, double cos_a, double sin_a, double span,
	double dv_near, double dv_far, Chunk8Builder<Store, KeepPaths>& cb,
	[[maybe_unused]] int32_t child_old_h, [[maybe_unused]] PathRecorder* recorder) {
	const auto link_of = [&]([[maybe_unused]] int32_t k) {
		if constexpr (KeepPaths) return cur.link[k];
		else return kNoLink;
	};
	const size_t n = idxs.size();
	size_t i = 0;
#if GEO_V5_AVX2
	const __m256d v_base = _mm256_set1_pd(base_len), v_span = _mm256_set1_pd(span);
	const __m256d v_cos = _mm256_set1_pd(cos_a), v_sin = _mm256_set1_pd(sin_a);
	const __m256d v_near = _mm256_set1_pd(dv_near), v_far = _mm256_set1_pd(dv_far);
	const __m256d v_eps = _mm256_set1_pd(kWidthEps * span), zero = _mm256_setzero_pd();
	for (; i + 4 <= n; i += 4) {
		const int32_t k0 = idxs[i], k1 = idxs[i + 1], k2 = idxs[i + 2], k3 = idxs[i + 3];
		const bool contiguous = k3 == k0 + 3;
		const auto load = [&](const std::vector<double>& column) {
			const double* p = column.data();
			return contiguous ? _mm256_loadu_pd(p + k0) : _mm256_set_pd(p[k3], p[k2], p[k1], p[k0]);
		};
		const __m256d a_lo = load(cur.lo), a_hi = load(cur.hi), d = load(cur.d);
		const __m256d py = load(cur.py), depth = _mm256_sub_pd(zero, py);
		__m256d lo = a_lo, hi = a_hi, px = load(cur.px);
		if constexpr (kRight) {
			lo = _mm256_sub_pd(v_base, a_hi), hi = _mm256_sub_pd(v_base, a_lo);
			px = _mm256_sub_pd(v_base, px);
		}
		const __m256d cpx = _mm256_fmadd_pd(px, v_cos, _mm256_mul_pd(py, v_sin));
		const __m256d cpy = _mm256_fmsub_pd(py, v_cos, _mm256_mul_pd(px, v_sin));
		const __m256d base = _mm256_mul_pd(depth, v_cos);
		const auto cut = [&](__m256d t) {
			const __m256d den = _mm256_fmadd_pd(_mm256_sub_pd(px, t), v_sin, base);
			const __m256d at = _mm256_min_pd(_mm256_div_pd(_mm256_mul_pd(t, depth), den), v_span);
			return _mm256_blendv_pd(v_span, at, _mm256_cmp_pd(den, zero, _CMP_GT_OQ));
		};
		const __m256d nlo = cut(lo), nhi = cut(hi);
		const __m256d below = _mm256_cmp_pd(cpy, _mm256_sub_pd(zero, v_eps), _CMP_LT_OQ);
		const __m256d wide = _mm256_cmp_pd(nhi, _mm256_add_pd(nlo, v_eps), _CMP_GT_OQ);
		const int made = _mm256_movemask_pd(_mm256_and_pd(below, wide));
		if (made == 0) continue;
		const int pruned = made &
			_mm256_movemask_pd(pruned_by_vertices_x4(nlo, nhi, cpx, cpy, d, v_near, v_far, v_span));
		const int keep_mask = made ^ pruned;
		st.windows_created += __builtin_popcount(unsigned(made));
		st.windows_prepruned += __builtin_popcount(unsigned(pruned));
		if (keep_mask == 0) continue;

		alignas(32) double o_lo[4], o_hi[4], o_px[4], o_py[4], o_d[4];
		_mm256_store_pd(o_lo, kRight ? _mm256_sub_pd(v_span, nhi) : nlo);
		_mm256_store_pd(o_hi, kRight ? _mm256_sub_pd(v_span, nlo) : nhi);
		_mm256_store_pd(o_px, kRight ? _mm256_sub_pd(v_span, cpx) : cpx);
		_mm256_store_pd(o_py, cpy);
		_mm256_store_pd(o_d, d);
		const int apex = _mm256_movemask_pd(kRight ? _mm256_cmp_pd(a_lo, zero, _CMP_EQ_OQ)
												   : _mm256_cmp_pd(a_hi, v_base, _CMP_EQ_OQ));
		uint8_t o_flags[4];
		for (int j = 0; j < 4; ++j)
			o_flags[j] = uint8_t((apex >> j & 1) * (kRight ? kLoApex : kHiApex));

		if (keep_mask == 0xF && cb.list.tail >= 0 && store.at(cb.list.tail).count <= 4) {
			Chunk8& c = store.at(cb.list.tail);
			const int32_t at = c.count;
			std::memcpy(c.lo + at, o_lo, sizeof o_lo), std::memcpy(c.hi + at, o_hi, sizeof o_hi);
			std::memcpy(c.px + at, o_px, sizeof o_px), std::memcpy(c.py + at, o_py, sizeof o_py);
			std::memcpy(c.d + at, o_d, sizeof o_d);
			std::memcpy(c.flags + at, o_flags, sizeof o_flags);
			if constexpr (KeepPaths)
				for (int j = 0; j < 4; ++j)
					c.link[at + j] = recorder->record(child_old_h, cur.link[idxs[i + j]]);
			c.count = at + 4;
			continue;
		}
		for (int j = 0; j < 4; ++j)
			if (keep_mask >> j & 1)
				cb.push(o_lo[j], o_hi[j], o_px[j], o_py[j], o_d[j], o_flags[j], child_old_h,
					link_of(idxs[i + j]));
	}
#endif
	for (; i < n; ++i) {
		const int32_t k = idxs[i];
		double lo = cur.lo[k], hi = cur.hi[k], px = cur.px[k], py = cur.py[k];
		const uint8_t flags = apex_flags<kRight>(lo, hi, base_len);
		if (project_side<kRight>(lo, hi, px, py, cur.d[k], base_len, cos_a, sin_a, span, dv_near,
				dv_far, st))
			cb.push(lo, hi, px, py, cur.d[k], flags, child_old_h, link_of(k));
	}
}

}
