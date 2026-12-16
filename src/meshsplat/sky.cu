// Thread order follows Morton-sorted vertices. A fixed binary heap lets a
// miss skip a whole subtree without a private stack on every GPU thread.
__device__ inline float3 sub3(float3 a, float3 b) {
    return make_float3(a.x-b.x, a.y-b.y, a.z-b.z);
}
__device__ inline float dot3(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
__device__ inline float3 cross3(float3 a, float3 b) {
    return make_float3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
__device__ inline bool slab(float origin, float dir, float low, float high,
                            float &nearT, float &farT) {
    if (dir == 0.f) return origin >= low && origin <= high;
    float a = (low-origin) / dir, b = (high-origin) / dir;
    nearT = fmaxf(nearT, fminf(a,b));
    farT = fminf(farT, fmaxf(a,b));
    return nearT <= farT;
}
__device__ inline bool box(float3 o, float3 d, float3 lo, float3 hi) {
    float nearT = 0.f, farT = 3.4e38f;
    return lo.x <= hi.x && slab(o.x,d.x,lo.x,hi.x,nearT,farT)
        && slab(o.y,d.y,lo.y,hi.y,nearT,farT)
        && slab(o.z,d.z,lo.z,hi.z,nearT,farT);
}
__device__ inline bool hit(float3 o, float3 d, float3 a, float3 b, float3 c) {
    float3 e = sub3(b,a), h = sub3(c,a), u = cross3(d,h);
    float det = dot3(e,u);
    if (fabsf(det) <= 1.e-8f * sqrtf(dot3(e,e) * dot3(h,h))) return false;
    float3 s = sub3(o,a);
    float x = dot3(s,u)/det;
    if (x < 0.f || x > 1.f) return false;
    float3 t = cross3(s,e);
    float y = dot3(t,d)/det;
    return y >= 0.f && x+y <= 1.f && dot3(t,h)/det > 0.f;
}
__device__ inline bool same_vertex(float3 a, float3 b) {
    return a.x==b.x && a.y==b.y && a.z==b.z;
}
__device__ inline bool blocked(int id, float3 o, float3 d, int nfaces, int first,
                                const float3 *vertices, const int3 *faces,
                                const float3 *bounds) {
    int node = 1;
    while (node) {
        if (box(o,d,bounds[node*2],bounds[node*2+1])) {
            if (node < first) {
                node *= 2;
                continue;
            }
            int start = (node-first)*4;
            for (int k=start; k<start+4 && k<nfaces; ++k) {
                int3 f = faces[k];
                if (f.x==id || f.y==id || f.z==id) continue;
                const float3 a=vertices[f.x], b=vertices[f.y], c=vertices[f.z];
                if (hit(o,d,a,b,c)) {
                    // Chart seams and quantization can duplicate the origin.
                    const float3 p=vertices[id];
                    if (!same_vertex(p,a) && !same_vertex(p,b) && !same_vertex(p,c)) return true;
                }
            }
        }
        // Ascend through finished right subtrees, then take the next sibling.
        while (node & 1) node >>= 1;
        if (node) ++node;
    }
    return false;
}
extern "C" __global__ void visible(int base, int count, int col, int samples,
                                  int nfaces, int first, const float3 *vertices,
                                  const int3 *faces, const int *order, const float3 *bounds,
                                  const float3 *origins, const float3 *dirs, unsigned char *out) {
    int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t>=count) return;
    int id = order[base+t];
    float3 o = origins[id];
    unsigned char mask = 0;
    for (int j=0; j<8 && 8*col+j<samples; ++j) {
        if (!blocked(id,o,dirs[8*col+j],nfaces,first,vertices,faces,bounds))
            mask |= 1u << j;
    }
    out[(long long)id*((samples+7)/8) + col] = mask;
}
