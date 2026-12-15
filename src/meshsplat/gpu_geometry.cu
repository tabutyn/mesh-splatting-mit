// Soft coverage and reverse-mode derivatives for shared mesh vertices.
// Each triangle occupies 12 doubles: three edge equations plus their norms.
struct Edge { double x, y, z, norm; };
struct Equations { Edge e[3]; };

__device__ double eval(const Edge& e, double u, double v) {
    return e.x * u + e.y * v + e.z;
}

extern "C" __global__ void setup_edges(
    int n, const int* faces, const double* projected, double radius,
    int width, int height, Equations* equations, int4* boxes) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= n) return;
    boxes[f] = make_int4(0, 0, 0, 0);
    double3 h[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const double* p = projected + 3 * faces[3 * f + i];
        h[i] = make_double3(p[0], p[1], p[2]);
    }
    if (fmax(h[0].z, fmax(h[1].z, h[2].z)) < 1e-6) return;
    Equations eq;
    double det = 0.0, scale = 1.0, dx = 0.0, dy = 0.0;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        double3 b = h[(i + 1) % 3], c = h[(i + 2) % 3];
        double x = b.y * c.z - b.z * c.y;
        double y = b.z * c.x - b.x * c.z;
        double z = b.x * c.y - b.y * c.x;
        if (i == 0) {
            det = h[0].x * x + h[0].y * y + h[0].z * z;
            if (fabs(det) <= 1e-12) return;
        }
        x /= det;
        y /= det;
        double length = fmax(1e-18, sqrt(x*x + y*y));
        eq.e[i] = {x, y, z / det, length};
        // Offset the three edge equations by radius pixels and bound their
        // intersections, including the extensions of acute corners.
        scale += radius * length * h[i].z;
        dx += radius * length * h[i].x;
        dy += radius * length * h[i].y;
    }
    equations[f] = eq;
    if (fmin(h[0].z, fmin(h[1].z, h[2].z)) < 1e-6) {
        boxes[f] = make_int4(0, 0, width, height);
        return;
    }
    double x0 = width, x1 = 0, y0 = height, y1 = 0;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        double x = scale * h[i].x / h[i].z - dx;
        double y = scale * h[i].y / h[i].z - dy;
        x0 = fmin(x0, x); x1 = fmax(x1, x);
        y0 = fmin(y0, y); y1 = fmax(y1, y);
    }
    int left = (int)floor(fmax(0., x0)), top = (int)floor(fmax(0., y0));
    boxes[f] = make_int4(left, top, (int)ceil(fmin((double)width, x1)) - left,
                         (int)ceil(fmin((double)height, y1)) - top);
}

// First count fragments. After a prefix sum, write into disjoint pixel lists.
// One warp cooperates on each triangle. No fixed per-pixel layer limit.
extern "C" __global__ void list_fragments(
    int n, const Equations* equations, const int4* boxes, int width, double radius,
    const unsigned char* valid, int* counts, const long long* offsets,
    int* face_ids, double* depth) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int f = tid / 32;
    if (f >= n) return;
    int4 box = boxes[f];
    if (!box.z || !box.w) return;
    Equations eq = equations[f];
    for (int j = tid % 32; j < box.z * box.w; j += 32) {
        int x = box.x + j % box.z, y = box.y + j / box.z;
        int p = y * width + x;
        if (valid && !valid[p]) continue;
        bool inside = true;
        double iz = 0;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            double q = eval(eq.e[i], x + 0.5, y + 0.5);
            inside &= (q >= -radius * eq.e[i].norm - 1e-12);
            iz += q;
        }
        if (!inside || iz <= 0 || iz > 1e6) continue;
        int index = atomicAdd(counts + p, 1);
        if (offsets) {
            int slot = (int)offsets[p] + index;
            face_ids[slot] = f;
            depth[slot] = iz;
        }
    }
}

struct Sample {
    double q[3], rgb[3], sum, t, alpha;
    int edge;
};

__device__ Sample sample_face(const Equations& eq, const int* tri, const double* colors,
                              double x, double y, double radius) {
    Sample s = {};
    double minimum = 1e300;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        double q = eval(eq.e[i], x, y);
        s.q[i] = q;
        double distance = q / eq.e[i].norm;
        if (distance < minimum) { s.edge = i; minimum = distance; }
        s.sum += fmax(0., q);
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            s.rgb[c] += fmax(0., q) * colors[3 * tri[i] + c];
    }
    #pragma unroll
    for (int c = 0; c < 3; ++c) s.rgb[c] /= s.sum;
    s.t = fmin(1., fmax(0., 0.5 + minimum / (2 * radius)));
    s.alpha = s.t * s.t * (3 - 2 * s.t);
    return s;
}

extern "C" __global__ void backward_pixels(
    int pixels, int width, double radius, const int* faces, const Equations* equations,
    const long long* offsets, int* ids, double* depth_then_transmission, const double* colors,
    const double* target, const double* bg, const unsigned char* valid,
    double* losses, double* gradient) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels) return;
    if (valid && !valid[p]) { losses[p] = 0.; return; }
    int begin = (int)offsets[p], end = (int)offsets[p + 1];
    double x = p % width + 0.5, y = p / width + 0.5;
    double* z = depth_then_transmission;
    // Most pixels have just a handful of hits. Break ties by face index.
    for (int i = begin + 1; i < end; ++i) {
        double d = z[i];
        int f = ids[i], j = i;
        while (j > begin && (d > z[j - 1] || (d == z[j - 1] && f < ids[j - 1]))) {
            z[j] = z[j - 1];
            ids[j] = ids[j - 1];
            --j;
        }
        z[j] = d; ids[j] = f;
    }
    double output[3] = {}, transmission = 1.;
    for (int j = begin; j < end; ++j) {
        int f = ids[j];
        Sample s = sample_face(equations[f], faces + 3*f, colors, x, y, radius);
        z[j] = transmission;
        #pragma unroll
        for (int c = 0; c < 3; ++c) output[c] += transmission * s.alpha * s.rgb[c];
        transmission *= (1 - s.alpha);
        if (transmission == 0) { end = j + 1; break; }
    }
    double error[3], tail[3], loss = 0.;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        tail[c] = bg[c];
        error[c] = output[c] + transmission * bg[c] - target[3*p + c];
        loss += 0.5 * error[c] * error[c];
    }
    losses[p] = loss;

    // Reconstruct the color behind each layer in reverse order, avoiding
    // division by (1 - alpha) for opaque and nearly opaque layers.
    for (int j = end - 1; j >= begin; --j) {
        int f = ids[j];
        const int* tri = faces + 3*f;
        Equations eq = equations[f];
        Sample s = sample_face(eq, tri, colors, x, y, radius);
        double da = 0.;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            da += error[c] * (s.rgb[c] - tail[c]);
            tail[c] += s.alpha * (s.rgb[c] - tail[c]);
        }
        double dd = z[j] * da * (3 * s.t * (1 - s.t) / radius);
        double3 interp = make_double3(0., 0., 0.);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (s.q[k] <= 0.) continue;
            double dq = 0.;
            #pragma unroll
            for (int c = 0; c < 3; ++c)
                dq += error[c] * (colors[3 * tri[k] + c] - s.rgb[c]);
            dq *= z[j] * s.alpha / s.sum;
            interp.x += dq * eq.e[k].x;
            interp.y += dq * eq.e[k].y;
            interp.z += dq * eq.e[k].z;
        }
        Edge e = eq.e[s.edge];
        double distance = s.q[s.edge] / e.norm;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            double dot = e.x * eq.e[k].x + e.y * eq.e[k].y;
            double factor = dd * (-s.q[k] / e.norm + distance * dot / (e.norm * e.norm));
            double* g = gradient + 3 * tri[k];
            atomicAdd(g,     factor * e.x - s.q[k] * interp.x);
            atomicAdd(g + 1, factor * e.y - s.q[k] * interp.y);
            atomicAdd(g + 2, factor * e.z - s.q[k] * interp.z);
        }
    }
}
