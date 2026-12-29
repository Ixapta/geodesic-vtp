// One clipping kernel per ISA.
#include "geo_solver.hpp"

#ifdef __x86_64__
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace geo {
namespace scalar {
#define GEO_TARGET
using V = double;
constexpr int kWidth = 1;
static V root(V v) { return std::sqrt(v); }
static uint32_t bits(bool m) { return m; }
#include "clip_body.inc"
}

#ifdef __x86_64__
namespace avx2 {
#define GEO_TARGET __attribute__((target("avx2")))
using V = __m256d;
constexpr int kWidth = 4;
GEO_TARGET static V root(V v) { return _mm256_sqrt_pd(v); }
GEO_TARGET static uint32_t bits(decltype(V{} < V{}) m) { return _mm256_movemask_pd((V)m); }
#include "clip_body.inc"
}

namespace avx512 {
#define GEO_TARGET __attribute__((target("avx512f")))
using V = __m512d;
constexpr int kWidth = 8;
GEO_TARGET static V root(V v) { return _mm512_sqrt_pd(v); }
GEO_TARGET static uint32_t bits(decltype(V{} < V{}) m) {
	return _mm512_test_epi64_mask((__m512i)m, (__m512i)m);
}
#include "clip_body.inc"
}
#elif defined(__aarch64__)
namespace neon {
#define GEO_TARGET
using V = float64x2_t;
constexpr int kWidth = 2;
static V root(V v) { return vsqrtq_f64(v); }
static uint32_t bits(decltype(V{} < V{}) m) { return (m[0] ? 1u : 0u) | (m[1] ? 2u : 0u); }
#include "clip_body.inc"
}
#endif

ClipKernel clip_kernel(int isa) noexcept {
	switch (isa) {
		case GEO_SCALAR: return scalar::clip;
#ifdef __x86_64__
		case GEO_AVX2: return avx2::clip;
		case GEO_AVX512: return avx512::clip;
#elif defined(__aarch64__)
		case GEO_NEON: return neon::clip;
#endif
		default: return nullptr;
	}
}

}  // namespace geo

int geo_isa_state(int isa) {
	if (geo::clip_kernel(isa) == nullptr) return 0;
#ifdef __x86_64__
	if (isa == GEO_AVX2 && !__builtin_cpu_supports("avx2")) return 1;
	if (isa == GEO_AVX512 && !__builtin_cpu_supports("avx512f")) return 1;
#endif
	return 2;
}
