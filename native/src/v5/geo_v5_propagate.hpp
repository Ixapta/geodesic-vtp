// Moves all windows of an edge through the face ahead at once.
#pragma once
#include "geo_v5_project.hpp"

namespace geo_v5 {

struct VtpKernels {
	// The shortest route of a window, or of the best window of a list, to the apex.
	struct SeparatingPoint {
		double sp = 0.0, px = 0.0, py = 0.0;  // where it crosses the edge, and its source
		double d = kInf;
	};

	// Consumes the non-empty chain head_cid of the edge with hinge g, which must have a face ahead,
	// and appends its children to cb_left (a -> c) and cb_right (c -> b). dv_left, dv_right and
	// dv_top_in are the distances of a, b and c so far.
	//
	// best_d_out is the distance of c afterwards. When paths are kept, only rays that hit c lower
	// it, and best_link_out is the link of the best such window; it is kNoLink if none did.
	// left_old_h and right_old_h are the old indices of the child edges, for the path records;
	// recorder must be that of both builders.
	//
	// ba is the apex of the face behind the edge. No rule needs it: rays of disjoint windows are
	// compared where they meet, in the face ahead.
	template <bool KeepPaths, typename Store>
	static inline void propagate_chain_pure(Store& store, SoAScratch& cur,
		std::vector<int32_t>& idx_l, std::vector<int32_t>& idx_r, Stats& st, int32_t head_cid,
		const Hinge& g, [[maybe_unused]] const BackApex& ba, double dv_left, double dv_right,
		double dv_top_in, bool enable_case56, double& best_d_out, int32_t& best_link_out,
		Chunk8Builder<Store, KeepPaths>& cb_left, Chunk8Builder<Store, KeepPaths>& cb_right,
		int32_t left_old_h, int32_t right_old_h, PathRecorder* recorder) {
		best_d_out = dv_top_in, best_link_out = kNoLink;
		const double len = g.len, tx = g.top_x, ty = g.top_y;
		const double cos_l = tx / g.left_len, sin_l = ty / g.left_len;
		const double cos_r = (len - tx) / g.right_len, sin_r = ty / g.right_len;

		if (const Chunk8& first_ch = store.at(head_cid); first_ch.count == 1 && first_ch.next < 0) {
			++st.fast1_pops;
			const double lo = first_ch.lo[0], hi = first_ch.hi[0], d = first_ch.d[0];
			const double px = first_ch.px[0], py = first_ch.py[0];
			int32_t link = kNoLink;
			if constexpr (KeepPaths) link = first_ch.link[0];
			if (pruned_by_vertices_nosqrt(lo, hi, px, py, d, dv_left, dv_right, len)) {
				++st.windows_pruned_vtx;
				store.release(head_cid);
				return;
			}
			++st.windows_propagated;
			double raw_sp;
			const double best_d = std::min(dv_top_in, aim(lo, hi, px, py, d, len, tx, ty, raw_sp).d);
			if constexpr (KeepPaths)
				note_hit(lo, hi, px, py, d, raw_sp, link, len, tx, ty, best_d_out, best_link_out);
			else best_d_out = best_d;

			// The first child to survive takes over the chunk.
			bool recycled = false;
			const auto emit = [&]<bool kRight>(std::bool_constant<kRight>, double cos_a, double sin_a,
				double span, double dv_near, auto& cb, int32_t old_h) {
				double c_lo = lo, c_hi = hi, c_px = px, c_py = py;
				if (!vtp_detail::project_side<kRight>(c_lo, c_hi, c_px, c_py, d, len, cos_a, sin_a,
						span, dv_near, best_d, st)) return;
				const uint8_t flags = vtp_detail::apex_flags<kRight>(lo, hi, len);
				if (recycled) {
					cb.push(c_lo, c_hi, c_px, c_py, d, flags, old_h, link);
					return;
				}
				recycled = true;
				Chunk8& c = store.at(head_cid);
				c.lo[0] = c_lo, c.hi[0] = c_hi, c.px[0] = c_px, c.py[0] = c_py, c.flags[0] = flags;
				if constexpr (KeepPaths) c.link[0] = recorder->record(old_h, link);
				(cb.list.tail < 0 ? cb.list.head : store.at(cb.list.tail).next) = head_cid;
				cb.list.tail = head_cid;
			};
			if (g.e_left >= 0)
				emit(std::false_type{}, cos_l, sin_l, g.left_len, dv_left, cb_left, left_old_h);
			if (g.e_right >= 0)
				emit(std::true_type{}, cos_r, sin_r, g.right_len, dv_right, cb_right, right_old_h);
			if (!recycled) store.release(head_cid);
			return;
		}

		drain_chain<KeepPaths>(store, cur, st, head_cid, dv_left, dv_right, len);
		compact_pairs<KeepPaths>(cur, st, len, BackApex{tx, ty}, enable_case56);
		const int32_t n = cur.n;
		st.windows_propagated += n;
		if (n == 0) return;

		// Rule 1A.
		const auto [list_sp, list_px, list_py, list_d] = find_separating_point(cur, len, tx, ty);
		const double best_d = std::min(dv_top_in, list_d);
		if constexpr (KeepPaths) {
			for (int32_t i = 0; i < n; ++i)
				note_hit(cur.lo[i], cur.hi[i], cur.px[i], cur.py[i], cur.d[i], cur.sp[i], cur.link[i],
					len, tx, ty, best_d_out, best_link_out);
		} else {
			best_d_out = best_d;
		}

		// Rule 1B, one angle two sides: no route of the list reaches the apex sooner than the one
		// through list_sp. A ray that starts left of list_sp and ends on the right child crosses
		// that route, and is beaten there; or mirrored.
		const double sp_lo_thr = list_sp - kRule1SpEps * len, sp_hi_thr = list_sp + kRule1SpEps * len;
		idx_l.clear();
		idx_r.clear();
		for (int32_t i = 0; i < n; ++i) {
			const double lo = cur.lo[i], hi = cur.hi[i], px = cur.px[i], py = cur.py[i];
			const bool only_left =
				hi < sp_lo_thr && rays_cross_valid(list_px, list_py, list_sp, px, py, hi);
			const bool only_right =
				lo > sp_hi_thr && rays_cross_valid(list_px, list_py, list_sp, px, py, lo);
			if (!only_right) idx_l.push_back(i);
			if (!only_left) idx_r.push_back(i);
		}
		if (g.e_left >= 0)
			vtp_detail::project_batch<false, KeepPaths>(store, cur, st, idx_l, len, cos_l, sin_l,
				g.left_len, dv_left, best_d, cb_left, left_old_h, recorder);
		if (g.e_right >= 0)
			vtp_detail::project_batch<true, KeepPaths>(store, cur, st, idx_r, len, cos_r, sin_r,
				g.right_len, dv_right, best_d, cb_right, right_old_h, recorder);
	}

private:
	// The shortest route of a window to the apex (tx, ty): straight if the ray to the apex, which
	// crosses the edge at raw_sp, belongs to the window, else bent at the end nearest to raw_sp.
	static inline SeparatingPoint aim(double lo, double hi, double px, double py, double d, double len,
		double tx, double ty, double& raw_sp) {
		const double dx = tx - px, dy = ty - py, eps = kFindSpEps * len;
		raw_sp = px - dx * py / dy;
		if (lo - eps <= raw_sp && raw_sp <= hi + eps)
			return {raw_sp, px, py, d + std::sqrt(dx * dx + dy * dy)};
		const double end = raw_sp < lo ? lo : hi, in = end - px, out = tx - end;
		return {end, px, py, d + std::sqrt(in * in + py * py) + std::sqrt(out * out + ty * ty)};
	}

	// Only for kept paths, which must not bend where a window happens to end.
	static inline void note_hit(double lo, double hi, double px, double py, double d, double raw_sp,
		int32_t link, double len, double tx, double ty, double& best_d_out, int32_t& best_link_out) {
		if (!(lo - kPathHitEps * len <= raw_sp && raw_sp <= hi + kPathHitEps * len)) return;
		const double straight = d + std::hypot(tx - px, ty - py);
		if (straight < best_d_out) best_d_out = straight, best_link_out = link;
	}

	// Unpacks a chain into cur, without the windows that Rule 2A discards, and frees its chunks.
	template <bool KeepPaths, typename Store>
	static inline void drain_chain(Store& store, SoAScratch& cur, Stats& st, int32_t cid,
		double dv_left, double dv_right, double len) {
		cur.clear();
		for (int32_t nxt; cid >= 0; cid = nxt) {
			const Chunk8& ch = store.at(cid);
			nxt = ch.next;
			if (nxt >= 0) __builtin_prefetch(&store.at(nxt), 0, 1);
			cur.ensure_extra(8);
			const auto keep = [&](int32_t i) {
				int32_t link = kNoLink;
				if constexpr (KeepPaths) link = ch.link[i];
				cur.push_unchecked(
					ch.lo[i], ch.hi[i], ch.px[i], ch.py[i], ch.d[i], 0.0, ch.flags[i], link);
			};
			int32_t i = 0;
#if GEO_V5_AVX2
			const __m256d v_left = _mm256_set1_pd(dv_left), v_right = _mm256_set1_pd(dv_right);
			const __m256d v_len = _mm256_set1_pd(len);
			for (; i + 4 <= ch.count; i += 4) {
				const __m256d lo = _mm256_load_pd(ch.lo + i), hi = _mm256_load_pd(ch.hi + i);
				const __m256d px = _mm256_load_pd(ch.px + i), py = _mm256_load_pd(ch.py + i);
				const __m256d d = _mm256_load_pd(ch.d + i);
				const int pmask = _mm256_movemask_pd(
					vtp_detail::pruned_by_vertices_x4(lo, hi, px, py, d, v_left, v_right, v_len));
				if (pmask == 0) {
					const int32_t at = cur.n;
					_mm256_storeu_pd(&cur.lo[at], lo), _mm256_storeu_pd(&cur.hi[at], hi);
					_mm256_storeu_pd(&cur.px[at], px), _mm256_storeu_pd(&cur.py[at], py);
					_mm256_storeu_pd(&cur.d[at], d);
					std::memcpy(&cur.flags[at], ch.flags + i, 4);
					if constexpr (KeepPaths) std::memcpy(&cur.link[at], ch.link + i, 16);
					cur.n = at + 4;
					continue;
				}
				st.windows_pruned_vtx += __builtin_popcount(unsigned(pmask));
				for (int32_t j = 0; j < 4; ++j)
					if (!(pmask >> j & 1)) keep(i + j);
			}
#endif
			for (; i < ch.count; ++i) {
				if (pruned_by_vertices_nosqrt(ch.lo[i], ch.hi[i], ch.px[i], ch.py[i], ch.d[i], dv_left,
						dv_right, len)) ++st.windows_pruned_vtx;
				else keep(i);
			}
			store.release(cid);
		}
	}

	// Rule 2B between each window and the survivors before it, which form a stack at the front.
	template <bool KeepPaths>
	static inline void compact_pairs(
		SoAScratch& cur, Stats& st, double len, const BackApex& ahead, bool enable_case56) {
		int32_t top = 0;
		for (int32_t i = 0; i < cur.n; ++i) {
			int32_t dead = 0;
			while (top > 0) {
				dead = vtp_detail::check_pair_soa(cur, top - 1, i, len, ahead, enable_case56);
				if (dead == 0) break;
				++st.windows_pruned_pair;
				if (dead == 2) break;
				--top;
			}
			if (dead == 2) continue;
			if (top != i) {
				cur.lo[top] = cur.lo[i], cur.hi[top] = cur.hi[i], cur.d[top] = cur.d[i];
				cur.px[top] = cur.px[i], cur.py[top] = cur.py[i], cur.flags[top] = cur.flags[i];
				if constexpr (KeepPaths) cur.link[top] = cur.link[i];
			}
			++top;
		}
		cur.n = top;
	}

	// Rule 1A: the least of aim over the list. Leaves each raw_sp in cur.sp.
	static inline SeparatingPoint find_separating_point(
		SoAScratch& cur, double len, double tx, double ty) {
		SeparatingPoint best;
		const int32_t n = cur.n;
		int32_t i = 0;
#if GEO_V5_AVX2
		if (n >= 4) {
			const __m256d v_tx = _mm256_set1_pd(tx), v_ty = _mm256_set1_pd(ty);
			const __m256d ty2 = _mm256_set1_pd(ty * ty), eps = _mm256_set1_pd(kFindSpEps * len);
			__m256d b_d = _mm256_set1_pd(kInf), b_sp = _mm256_setzero_pd(), b_px = b_sp, b_py = b_sp;
			for (; i + 4 <= n; i += 4) {
				const __m256d lo = _mm256_loadu_pd(&cur.lo[i]), hi = _mm256_loadu_pd(&cur.hi[i]);
				const __m256d px = _mm256_loadu_pd(&cur.px[i]), py = _mm256_loadu_pd(&cur.py[i]);
				const __m256d d = _mm256_loadu_pd(&cur.d[i]);
				const __m256d dx = _mm256_sub_pd(v_tx, px), dy = _mm256_sub_pd(v_ty, py);
				const __m256d raw = _mm256_sub_pd(px, _mm256_div_pd(_mm256_mul_pd(dx, py), dy));
				_mm256_storeu_pd(&cur.sp[i], raw);
				const __m256d left = _mm256_cmp_pd(raw, _mm256_sub_pd(lo, eps), _CMP_LT_OQ);
				const __m256d right = _mm256_cmp_pd(raw, _mm256_add_pd(hi, eps), _CMP_GT_OQ);
				const __m256d outside = _mm256_or_pd(left, right);
				const int mid_mask = _mm256_movemask_pd(outside) ^ 0xF;
				__m256d sp = raw;
				__m256d way = _mm256_sqrt_pd(_mm256_fmadd_pd(dx, dx, _mm256_mul_pd(dy, dy)));
				if (mid_mask != 0xF) {
					const __m256d end = _mm256_blendv_pd(hi, lo, left);
					const __m256d in = _mm256_sub_pd(end, px), out = _mm256_sub_pd(v_tx, end);
					const __m256d bent = _mm256_add_pd(
						_mm256_sqrt_pd(_mm256_fmadd_pd(in, in, _mm256_mul_pd(py, py))),
						_mm256_sqrt_pd(_mm256_fmadd_pd(out, out, ty2)));
					sp = _mm256_blendv_pd(sp, end, outside);
					way = _mm256_blendv_pd(way, bent, outside);
				}
				const __m256d total = _mm256_add_pd(d, way);
				const __m256d less = _mm256_cmp_pd(total, b_d, _CMP_LT_OQ);
				b_d = _mm256_blendv_pd(b_d, total, less), b_sp = _mm256_blendv_pd(b_sp, sp, less);
				b_px = _mm256_blendv_pd(b_px, px, less), b_py = _mm256_blendv_pd(b_py, py, less);
			}
			alignas(32) double l_d[4], l_sp[4], l_px[4], l_py[4];
			_mm256_store_pd(l_d, b_d), _mm256_store_pd(l_sp, b_sp);
			_mm256_store_pd(l_px, b_px), _mm256_store_pd(l_py, b_py);
			for (int j = 0; j < 4; ++j)
				if (l_d[j] < best.d) best = {l_sp[j], l_px[j], l_py[j], l_d[j]};
		}
#endif
		for (; i < n; ++i) {
			const SeparatingPoint s =
				aim(cur.lo[i], cur.hi[i], cur.px[i], cur.py[i], cur.d[i], len, tx, ty, cur.sp[i]);
			if (s.d < best.d) best = s;
		}
		return best;
	}
};

}
