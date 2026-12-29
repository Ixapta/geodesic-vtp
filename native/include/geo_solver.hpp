#pragma once
#include <cmath>
#include <memory>
#include <span>
#include <vector>

#include "geo_abi.h"

namespace geo {

inline constexpr int kLanes = 8;
inline constexpr double kInf = HUGE_VAL;
inline constexpr double kKeep = 1.0 - 1e-12;  // dominance margin
inline constexpr double kVertexSnap = 1e-12;  // relative to the edge length

// Rays from the pseudo-source (x, y), at distance d, that cross [lo, hi] on half into its twin
// face; low is their least distance. A negative half asks the origin of half-edge -1 - half to
// emit into the face on its left.
enum Field { kLo, kHi, kX, kY, kD, kLow, kReals };
struct Window {
	double real[kReals];
	int half, link;
};

// The twin face of half-edge a -> b, with third vertex c, unfolded: left child a -> c leaves a,
// and right child c -> b leaves b, at the given angle.
enum HingeField { kSize, kLeftSize, kLeftCos, kLeftSin, kRightSize, kRightCos, kRightSin, kFields };
struct Hinge {
	double value[kFields];
	int child[2];   // -1 on the boundary
	int corner[3];  // a, b, c
};

using Lanes = double[kLanes];
struct alignas(64) ChildLanes {
	Lanes real[kReals];
	uint32_t made, kept;  // non-empty intervals; those not dominated
};
struct alignas(64) Batch {
	Lanes real[kLow], hinge[kFields], bound[3];  // distances of a, b, c
	Lanes tip;  // distance to c through the window
	uint32_t tip_reached;
	ChildLanes child[2];
};

// The masks may hold stray bits from count on.
using ClipKernel = void (*)(Batch& batch, int count);
ClipKernel clip_kernel(int isa) noexcept;  // null when not compiled

struct Surface {
	explicit Surface(const geo_mesh& mesh);
	std::vector<double> edge_bounds(std::span<const int> sources) const;  // along mesh edges

	const geo_mesh& m;
	double mean_length = 0.0;
	std::vector<double> apex_x, apex_y;  // third vertex as seen from each half-edge
	std::vector<Hinge> hinges;
	std::vector<int> spoke_start, spokes;  // half-edges leaving each vertex
};

struct alignas(64) CacheLine {
	unsigned char bytes[64];
};
using Block = std::unique_ptr<CacheLine[]>;

// Every array is 64-byte aligned when the capacity is a multiple of 16.
struct Slab {
	double* real[kReals];
	int *half, *link;
	int count = 0, next = -1;  // chain of a bucket

	static std::size_t lines(std::size_t capacity) { return capacity * sizeof(Window) / 64; }
	Slab() = default;
	Slab(CacheLine* base, std::size_t capacity) {
		for (int j = 0; j < kReals; ++j) real[j] = reinterpret_cast<double*>(base) + j * capacity;
		half = reinterpret_cast<int*>(real[kLow] + capacity);
		link = half + capacity;
	}
	void push(const Window& w) noexcept {
		for (int j = 0; j < kReals; ++j) real[j][count] = w.real[j];
		half[count] = w.half;
		link[count++] = w.link;
	}
};

}  // namespace geo
