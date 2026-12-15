// One thread block visits one visible UV tile. A texel belongs to exactly
// one tile, so only depth tests and the per-camera observation total are atomic.
struct Camera {
    int width, height, cell, cols, rows;
    float pitch, focal;
    float3 center;
    float projection[9];
};

__device__ float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ bool project(const Camera& c, float3 point, float3& delta,
                        float& u, float& v, float& z) {
    delta = make_float3(c.center.x - point.x, c.center.y - point.y, c.center.z - point.z);
    const float* p = c.projection;
    z = -(p[6]*delta.x + p[7]*delta.y + p[8]*delta.z);
    if (z <= 1e-8f) return false;
    u = -(p[0]*delta.x + p[1]*delta.y + p[2]*delta.z);
    v = -(p[3]*delta.x + p[4]*delta.y + p[5]*delta.z);
    if (u < 0.5f*z || v < 0.5f*z || u >= (c.width-0.5f)*z || v >= (c.height-0.5f)*z)
        return false;
    u = fminf(u / z, c.width - 0.501f);
    v = fminf(v / z, c.height - 0.501f);
    return true;
}

extern "C" __global__ void project_depth(
        const Camera* params, const int2* ranges, const float3* points, float* depth) {
    const Camera& c = *params;
    int2 tile = ranges[blockIdx.x];
    for (int i = threadIdx.x; i < tile.y; i += blockDim.x) {
        float u, v, z;
        float3 delta;
        if (!project(c, points[tile.x + i], delta, u, v, z)) continue;
        int pixel = (int)(v / c.cell) * c.cols + (int)(u / c.cell);
        // IEEE-754 positive floats are monotonically ordered as unsigned ints.
        atomicMin((unsigned int*)(depth + pixel), __float_as_uint(z));
    }
}

extern "C" __global__ void fuse_color(
        const Camera* params, const int2* ranges, const float3* points,
        const float3* normals, const float* base, const float* depth,
        const float* image, const unsigned char* mask, float* accum,
        float* weights, unsigned int* counts, unsigned int* accepted) {
    const Camera& c = *params;
    int2 tile = ranges[blockIdx.x];
    unsigned int hits = 0;
    for (int i = threadIdx.x; i < tile.y; i += blockDim.x) {
        int id = tile.x + i;
        float u, v, z;
        float3 delta;
        if (!project(c, points[id], delta, u, v, z)) continue;
        int x = (int)(u / c.cell), y = (int)(v / c.cell);
        float nearest = z;
        for (int row = max(0, y - 1); row <= min(c.rows - 1, y + 1); ++row)
            for (int col = max(0, x - 1); col <= min(c.cols - 1, x + 1); ++col)
                nearest = fminf(nearest, depth[row * c.cols + col]);
        if (z - nearest > fmaxf(2 * c.pitch, 3 * c.cell * z / c.focal)) continue;

        int px = (int)(u - 0.5f), py = (int)(v - 0.5f);
        int a = py * c.width + px, b = a + c.width;
        if (mask && !(mask[a] && mask[b] && mask[a+1] && mask[b+1])) continue;
        float inv_dist = rsqrtf(dot3(delta, delta));
        float cos_angle = dot3(delta, normals[id]) * inv_dist;
        if (cos_angle <= 0.08f) continue;
        float du = u - 0.5f - px, dv = v - 0.5f - py;
        float rgb[3], diff = 0;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            float top = image[3*a+k]*(1-du) + image[3*(a+1)+k]*du;
            float bot = image[3*b+k]*(1-du) + image[3*(b+1)+k]*du;
            rgb[k] = top * (1-dv) + bot * dv;
            diff += fabsf(rgb[k] - base[3*id+k]);
        }
        float edge = fminf(fminf(u, c.width-u), fminf(v, c.height-v));
        float border = fminf(1.f, edge / (0.12f * min(c.width, c.height)));
        float strength = cos_angle * fminf(4.f, c.pitch * c.focal * inv_dist);
        float quality = strength * strength * border;
        diff /= 0.66f;
        float w = quality * quality / (1 + diff * diff);
        #pragma unroll
        for (int k = 0; k < 3; ++k) accum[3*id+k] += rgb[k] * w;
        weights[id] += w;
        counts[id] += 1;
        ++hits;
    }
    for (int step = 16; step; step /= 2)
        hits += __shfl_down_sync(0xffffffffu, hits, step);
    if ((threadIdx.x & 31) == 0 && hits) atomicAdd(accepted, hits);
}
