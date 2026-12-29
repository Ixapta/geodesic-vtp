// Clipping for the register type V. Every ISA performs the same IEEE operations in the same order,
// so the results are identical.
using M = decltype(V{} < V{});

GEO_TARGET inline V load(const double* p) { return *reinterpret_cast<const V*>(p); }
GEO_TARGET inline void store(double* p, V v) { *reinterpret_cast<V*>(p) = v; }
GEO_TARGET inline V fill(double v) { return V{} + v; }
GEO_TARGET inline V reach(V x, V y) { return root(x * x + y * y); }

// Where the ray through r meets the child edge, or flat if it never does.
GEO_TARGET inline V cut(V r, V x, V y, V cosine, V sine, V span, V flat) {
	const V slope = cosine * y + sine * (x - r);
	const M ahead = slope > fill(0.0);
	const V at = y * r / (ahead ? slope : fill(1.0));
	return ahead ? (at < span ? at : span) : flat;
}

// The rays left of hit reach the child edge at the near end; the right child is the mirror image.
template <bool kMirrored>
GEO_TARGET inline void cross(ChildLanes& out, int k, const Lanes* edge, V lo, V hi, V x, V y, V d,
		V size, V hit, V bound_near, V bound_tip, V bound_far) {
	const V keep = fill(kKeep), span = load(edge[0] + k);
	const V cosine = load(edge[1] + k), sine = load(edge[2] + k);
	const V from = cut(lo, x, y, cosine, sine, span, fill(0.0));
	const V to = hi >= hit ? span : cut(hi, x, y, cosine, sine, span, span);
	const V cx = x * cosine - y * sine, cy = y * cosine + x * sine;
	const V first = d + reach(cx - from, cy), last = d + reach(cx - to, cy);
	// Every ray crosses the segment from the far end of the hinge to the outermost point, so a
	// shorter route over that end hides the child.
	const M hidden = (last * keep > bound_near + to) | (first * keep > bound_tip + (span - from)) |
			(first * keep > bound_far + reach(size * cosine - from, size * sine));
	const M made = (lo < hit) & (from < to) & (cy > fill(kVertexSnap) * span);
	store(out.real[kLo] + k, kMirrored ? span - to : from);
	store(out.real[kHi] + k, kMirrored ? span - from : to);
	store(out.real[kX] + k, kMirrored ? span - cx : cx);
	store(out.real[kY] + k, cy);
	store(out.real[kD] + k, d);
	store(out.real[kLow] + k, cx < from ? first : (cx > to ? last : d + cy));
	out.made |= bits(made) << k;
	out.kept |= (bits(made) & ~bits(hidden)) << k;
}

GEO_TARGET void clip(Batch& w, int count) {
	w.tip_reached = 0;
	for (ChildLanes& out : w.child) out.made = out.kept = 0;
	for (int k = 0; k < count; k += kWidth) {
		const V lo = load(w.real[kLo] + k), hi = load(w.real[kHi] + k), x = load(w.real[kX] + k);
		const V y = load(w.real[kY] + k), d = load(w.real[kD] + k), size = load(w.hinge[kSize] + k);
		const V a = load(w.bound[0] + k), b = load(w.bound[1] + k), c = load(w.bound[2] + k);
		const V span = load(w.hinge[kLeftSize] + k);
		const V px = x - span * load(w.hinge[kLeftCos] + k);
		const V py = y + span * load(w.hinge[kLeftSin] + k);
		const V hit = x - px * y / py;  // of the ray to c
		const V snap = fill(kVertexSnap) * size, tip = d + reach(px, py);
		store(w.tip + k, tip);
		w.tip_reached |= bits((lo - snap <= hit) & (hit <= hi + snap) & (tip * fill(kKeep) <= c)) << k;
		cross<false>(w.child[0], k, w.hinge + kLeftSize, lo, hi, x, y, d, size, hit, a, c, b);
		cross<true>(w.child[1], k, w.hinge + kRightSize, size - hi, size - lo, size - x, y, d, size,
				size - hit, b, c, a);
	}
}
#undef GEO_TARGET
