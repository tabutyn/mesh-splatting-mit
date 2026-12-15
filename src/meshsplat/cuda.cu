// Independent, header-free NVRTC kernels for the opaque appearance stage.
// Projection and barycentric tests use double precision. Sparse RGB rows
// use float32, with double precision block aggregates in the PCG recurrences.
using Key = unsigned long long;
struct Entry { int col; float weight; };

__device__ int idx() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ double dot3(double3 a, double3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
__device__ double3 cross3(double3 a, double3 b) {
    return make_double3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
__device__ double affine(const double *m, double3 v) {
    return m[0]*v.x + m[1]*v.y + m[2]*v.z + m[3];
}

extern "C" __global__ void project(int n, const double3 *vertices, const double *m,
                                   double3 *h, float4 *basis) {
    int i = idx();
    if (i >= n) return;
    double3 p = vertices[i];
    h[i] = make_double3(affine(m,p), affine(m+4,p), affine(m+8,p));
    double3 d = make_double3(m[12]-p.x, m[13]-p.y, m[14]-p.z);
    double s = rsqrt(fmax(1e-24, dot3(d,d)));
    basis[i] = make_float4(1, d.x*s, d.y*s, d.z*s);
}

__device__ int bound(double x, int size) {
    return int(fmax(0.0, fmin(double(size), x)));
}

// Each warp traverses one triangle's bounding rectangle. Inverse depth in
// the high bits, then inverted face ID, make one atomic a complete z-test.
extern "C" __global__ void raster(int count, const int3 *faces, const double3 *h,
                                  int width, int height, const unsigned char *mask, Key *z) {
    int f = idx() >> 5;
    if (f >= count) return;
    int3 t = faces[f];
    double3 a = h[t.x], b = h[t.y], c = h[t.z];
    if (fmax(a.z,fmax(b.z,c.z)) < 1e-6) return;
    // A triangle crossing the camera plane otherwise scans the whole image.
    // Reject on homogeneous side planes before any perspective division.
    if (fmax(a.x, fmax(b.x,c.x)) < 0. || fmax(a.y, fmax(b.y,c.y)) < 0. ||
        fmin(a.x-width*a.z, fmin(b.x-width*b.z,c.x-width*c.z)) > 0. ||
        fmin(a.y-height*a.z, fmin(b.y-height*b.z,c.y-height*c.z)) > 0.) return;
    int x0 = 0, y0 = 0, x1 = width, y1 = height;
    if (fmin(a.z,fmin(b.z,c.z)) >= 1e-6) {
        double ax=a.x/a.z, bx=b.x/b.z, cx=c.x/c.z;
        double ay=a.y/a.z, by=b.y/b.z, cy=c.y/c.z;
        x0 = bound(floor(fmin(ax,fmin(bx,cx))), width);
        y0 = bound(floor(fmin(ay,fmin(by,cy))), height);
        x1 = bound(ceil(fmax(ax,fmax(bx,cx))), width);
        y1 = bound(ceil(fmax(ay,fmax(by,cy))), height);
    }
    int w = x1 - x0, area = w * (y1-y0);
    if (!area) return;
    double3 e0 = cross3(b,c), e1 = cross3(c,a), e2 = cross3(a,b);
    double det = dot3(a,e0);
    if (fabs(det) <= 1e-12) return;
    double s = 1.0 / det;
    for (int k = threadIdx.x & 31; k < area; k += 32) {
        int x = x0 + k%w, y = y0 + k/w, pixel = y*width+x;
        if (mask && !mask[pixel]) continue;
        double3 p = make_double3(x+0.5,y+0.5,1);
        double u = dot3(e0,p)*s, v = dot3(e1,p)*s, q = dot3(e2,p)*s;
        double iz = u + v + q;
        // These are inverse-depth weights. Bound round-off in normalized
        // barycentric units so shared edges survive a change of world scale.
        if (fmin(u,fmin(v,q)) >= -1e-12 - 1e-9*iz && iz > 0 && iz <= 1e6) {
            Key key = (Key(__float_as_uint(float(iz))) << 32) | ~unsigned(f);
            atomicMax(&z[pixel], key);
        }
    }
}

__device__ double3 barycentric(int pixel, int width, int3 tri, const double3 *h) {
    double3 p = make_double3(pixel%width+0.5, pixel/width+0.5, 1);
    double3 a = h[tri.x], b = h[tri.y], c = h[tri.z];
    double u = dot3(cross3(b,c),p), v = dot3(cross3(c,a),p), w = dot3(cross3(a,b),p);
    double r = 1.0/(u+v+w);
    return make_double3(u*r, v*r, w*r);
}

extern "C" __global__ void read_hits(int count, int width, const int3 *faces, const double3 *h,
                                     const Key *z, const long long *pixels,
                                     int *face, double3 *weights) {
    int i = idx();
    if (i >= count) return;
    int pixel = pixels[i];
    int f = int(~unsigned(z[pixel]));
    face[i] = f;
    weights[i] = barycentric(pixel, width, faces[f], h);
}

__device__ void scatter(float4 *dest, float w, float3 rgb) {
    atomicAdd(&dest->x, w*rgb.x);
    atomicAdd(&dest->y, w*rgb.y);
    atomicAdd(&dest->z, w*rgb.z);
}

__device__ void insert(Entry *rows, int i, int j, float w, float3 residual, float4 *rhs) {
    rows[i] = {j,w};
    scatter(rhs+j, w, residual);
    atomicAdd(&rhs[j].w, w*w);
}

extern "C" __global__ void assemble(int count, int width, const int3 *faces, const double3 *h,
                                    const Key *z, const long long *pixels, const float4 *basis,
                                    const float3 *image, int terms, int nbase, int res,
                                    int stride, int offset, Entry *rows, float3 *target,
                                    int *face, float4 *rhs, const float3 *prior) {
    int i = idx();
    if (i >= count) return;
    int pixel = pixels[i], f = int(~unsigned(z[pixel]));
    int3 tri = faces[f];
    double3 b = barycentric(pixel, width, tri, h);
    int row = offset+i;
    float3 t = image[pixel];
    target[row] = t;
    face[row] = f;
    // Linearize around the input surface color, or neutral gray for bare geometry.
    float3 r = make_float3(t.x-0.5f, t.y-0.5f, t.z-0.5f);
    if (prior) {
        r = t;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            float3 color = prior[j == 0 ? tri.x : j == 1 ? tri.y : tri.z];
            float w = j == 0 ? b.x : j == 1 ? b.y : b.z;
            r.x -= w*color.x; r.y -= w*color.y; r.z -= w*color.z;
        }
    }
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        int v = (k==0 ? tri.x : k==1 ? tri.y : tri.z);
        float w = (k==0 ? b.x : k==1 ? b.y : b.z);
        int col = v*terms, address = row + k*terms*stride;
        insert(rows, address, col, w, r, rhs);
        if (terms == 4) {
            float4 d = basis[v];
            insert(rows, address+stride, col+1, w*d.y, r, rhs);
            insert(rows, address+2*stride, col+2, w*d.z, r, rhs);
            insert(rows, address+3*stride, col+3, w*d.w, r, rhs);
        }
    }
    if (res > 0) {
        double u = b.y*(res-1), v = b.z*(res-1);
        int x = min(res-2, max(0,int(floor(u)))), y = min(res-2, max(0,int(floor(v))));
        float du = u-x, dv = v-y;
        int col = nbase + f*res*res + y*res + x, address = row+3*terms*stride;
        insert(rows, address, col, (1-du)*(1-dv), r, rhs);
        insert(rows, address+stride, col+1, du*(1-dv), r, rhs);
        insert(rows, address+2*stride, col+res, (1-du)*dv, r, rhs);
        insert(rows, address+3*stride, col+res+1, du*dv, r, rhs);
    }
}

__device__ float3 gather(int i, int stride, int k, const Entry *rows, const float4 *x) {
    float3 y = make_float3(0,0,0);
    for (int j = 0; j < k; j++) {
        Entry e = rows[i+j*stride];
        float4 v = x[e.col];
        y.x += e.weight*v.x;
        y.y += e.weight*v.y;
        y.z += e.weight*v.z;
    }
    return y;
}

extern "C" __global__ void normal(int samples, int stride, int k, const Entry *rows,
                                   const float4 *direction, float4 *action) {
    int i = idx();
    if (i >= samples) return;
    float3 rgb = gather(i, stride, k, rows, direction);
    for (int j = 0; j < k; j++) {
        Entry e = rows[i+j*stride];
        scatter(action+e.col, e.weight, rgb);
    }
}

extern "C" __global__ void score(int samples, int stride, int k, const Entry *rows,
                                  const float4 *x, const int *face, const float3 *target, float *sse) {
    int i = idx();
    if (i >= samples) return;
    float3 rgb = gather(i, stride, k, rows, x);
    float3 t = target[i];
    float a = rgb.x-t.x, b = rgb.y-t.y, c = rgb.z-t.z;
    atomicAdd(&sse[face[i]], a*a + b*b + c*c);
}

// Each statistic holds the independent CG scalars for the three channels.
// RZ0 is constant, RZ is the current r^T M^-1 r, PAP the step denominator.
enum {RZ0=0, RZ=1, PAP=2, NEXT=3};

__device__ void accumulate(double4 *sum, float3 v) {
    for (int i = 16; i; i >>= 1) {
        v.x += __shfl_down_sync(0xffffffffu, v.x, i);
        v.y += __shfl_down_sync(0xffffffffu, v.y, i);
        v.z += __shfl_down_sync(0xffffffffu, v.z, i);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&sum->x, double(v.x));
        atomicAdd(&sum->y, double(v.y));
        atomicAdd(&sum->z, double(v.z));
    }
}

__device__ float penalty(int i, int nbase, int terms) {
    return i >= nbase ? 0.15f : (i%terms ? 2.f : 0.02f);
}
__device__ float3 product(float4 a, float4 b) {
    return make_float3(a.x*b.x, a.y*b.y, a.z*b.z);
}

extern "C" __global__ void initialize(int n, int nbase, int terms, float4 *r, float4 *x,
                                       float4 *direction, double4 *stats, const float3 *colors) {
    int i = idx();
    float3 dot = make_float3(0,0,0);
    if (i < n) {
        float3 prior = make_float3(0,0,0);
        if (i<nbase && i%terms==0)
            prior = colors ? colors[i/terms] : make_float3(0.5f,0.5f,0.5f);
        x[i] = make_float4(prior.x, prior.y, prior.z, 0);
        float4 v = r[i];
        // Keep the inverse diagonal in the fourth lane throughout PCG.
        v.w = 1.f/(v.w + penalty(i,nbase,terms));
        r[i] = v;
        float4 d = make_float4(v.x*v.w, v.y*v.w, v.z*v.w, 0);
        direction[i] = d;
        dot = product(v,d);
    }
    accumulate(stats+RZ0, dot);
    accumulate(stats+RZ, dot);
}

extern "C" __global__ void regularize(int n, int nbase, int terms, const float4 *direction,
                                       float4 *action, double4 *stats) {
    int i = idx();
    float3 dot = make_float3(0,0,0);
    if (i < n) {
        float4 d = direction[i], a = action[i];
        float p = penalty(i,nbase,terms);
        a.x += p*d.x; a.y += p*d.y; a.z += p*d.z;
        action[i] = a;
        dot = product(d,a);
    }
    accumulate(stats+PAP, dot);
}

__device__ float step(double rz, double initial, double pap) {
    return (rz > fmax(1e-20,initial*1e-12) && pap > 0) ? float(rz/pap) : 0.f;
}

extern "C" __global__ void advance(int n, float4 *x, float4 *r, const float4 *direction,
                                    const float4 *action, double4 *stats) {
    int i = idx();
    float3 dot = make_float3(0,0,0);
    if (i < n) {
        double4 rz = stats[RZ], initial = stats[RZ0], pap = stats[PAP];
        float sx = step(rz.x,initial.x,pap.x), sy = step(rz.y,initial.y,pap.y);
        float sz = step(rz.z,initial.z,pap.z);
        float4 v = x[i], b = r[i], d = direction[i], a = action[i];
        v.x += sx*d.x; v.y += sy*d.y; v.z += sz*d.z;
        b.x -= sx*a.x; b.y -= sy*a.y; b.z -= sz*a.z;
        x[i] = v;
        r[i] = b;
        dot = make_float3(b.x*b.x*b.w,b.y*b.y*b.w,b.z*b.z*b.w);
    }
    accumulate(stats+NEXT, dot);
}

extern "C" __global__ void conjugate(int n, const float4 *r, float4 *direction,
                                      float4 *action, const double4 *stats) {
    int i = idx();
    if (i >= n) return;
    float4 v = r[i], d = direction[i];
    double4 next = stats[NEXT], old = stats[RZ];
    d.x = v.x*v.w + d.x*float(next.x/fmax(old.x,1e-30));
    d.y = v.y*v.w + d.y*float(next.y/fmax(old.y,1e-30));
    d.z = v.z*v.w + d.z*float(next.z/fmax(old.z,1e-30));
    direction[i] = d;
    action[i] = make_float4(0,0,0,0);
}

extern "C" __global__ void rotate(double4 *stats) {
    if (idx() != 0) return;
    stats[RZ] = stats[NEXT];
    stats[NEXT] = stats[PAP] = make_double4(0,0,0,0);
}
