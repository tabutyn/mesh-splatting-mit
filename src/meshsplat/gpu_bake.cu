// A thread owns one shared surface sample. The opaque rasterizer stores
// inverse camera depth as the high 32 bits of each winning pixel key.
extern "C" __global__ void fuse_color(
        int n, int width, int height, const float* params, const float3* points,
        const float3* normals, const float* base, const unsigned long long* depth,
        const float* image, const unsigned char* mask, float* accum,
        float* weights, unsigned int* counts, unsigned int* accepted) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    float pitch = params[0], focal = params[1];
    const float* p = params + 5;
    float3 point = points[id];
    float dx = params[2]-point.x, dy = params[3]-point.y, dz = params[4]-point.z;
    float z = -(p[6]*dx + p[7]*dy + p[8]*dz);
    if (z < 1e-6f) return;
    float u = -(p[0]*dx + p[1]*dy + p[2]*dz) / z;
    float v = -(p[3]*dx + p[4]*dy + p[5]*dz) / z;
    if (u < 0.5f || v < 0.5f || u >= width-0.5f || v >= height-0.5f) return;

    int px = (int)(u - 0.5f), py = (int)(v - 0.5f);
    int a = py * width + px, b = a + width;
    if (mask && !(mask[a] && mask[b] && mask[a+1] && mask[b+1])) return;
    float inv_dist = rsqrtf(dx*dx + dy*dy + dz*dz);
    float3 normal = normals[id];
    float cos_angle = (dx*normal.x + dy*normal.y + dz*normal.z) * inv_dist;
    if (cos_angle <= 0.08f) return;
    // Require geometric support in the bilinear footprint. Reject a footprint
    // crossing a closer surface, allowing for the local subpixel depth slope.
    unsigned long long nearest = max(max(depth[a], depth[b]), max(depth[a+1], depth[b+1]));
    if (!nearest) return;
    float nearest_z = 1.0f / __uint_as_float((unsigned)(nearest >> 32));
    float tolerance = 1.5f * z / (focal * fmaxf(0.15f, cos_angle));
    if (z - nearest_z > tolerance) return;

    float du = u - 0.5f - px, dv = v - 0.5f - py;
    float rgb[3], diff = 0;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float top = image[3*a+k]*(1-du) + image[3*(a+1)+k]*du;
        float bot = image[3*b+k]*(1-du) + image[3*(b+1)+k]*du;
        rgb[k] = top * (1-dv) + bot * dv;
        diff += fabsf(rgb[k] - base[3*id+k]);
    }
    float edge = fminf(fminf(u, width-u), fminf(v, height-v));
    float border = fminf(1.f, edge / (0.12f * min(width, height)));
    float strength = cos_angle * fminf(4.f, pitch * focal * inv_dist);
    float quality = strength * strength * border;
    diff /= 0.66f;
    float w = quality * quality / (1 + diff * diff);
    #pragma unroll
    for (int k = 0; k < 3; ++k) accum[3*id+k] += rgb[k] * w;
    weights[id] += w;
    counts[id] += 1;
    unsigned active = __activemask();
    if ((threadIdx.x & 31) == __ffs(active)-1) atomicAdd(accepted, __popc(active));
}
