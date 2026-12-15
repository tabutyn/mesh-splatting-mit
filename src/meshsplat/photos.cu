// One thread owns a complete chart sample. No reduction or atomics can
// change the order of the four visibility tests or the channel sums.
using Key = unsigned long long;

// Half-sample symmetric boundary used by scipy.ndimage's default "reflect".
__device__ int reflected(int i, int n) {
    while (i < 0 || i >= n)
        i = i < 0 ? -1-i : n-1-(i-n);
    return i;
}

__device__ float intensity(uchar3 rgb) {
    return float(rgb.x + rgb.y + rgb.z) / 3.f;
}

// Evaluate only at the visible face centers. The two Laplace axes and
// both passes of the separable box filter each write a float in SciPy.
// Keep these rounding points even though the intermediate sums are double.
extern "C" __global__ void focus_samples(
        int count, int width, int height, const int *centers,
        const uchar3 *rgb, const unsigned char *mask, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int cx = centers[i] % width, cy = centers[i] / width;
    double signal = 0., support = 0.;
    for (int dx = -3; dx <= 3; ++dx) {
        int x = reflected(cx+dx, width);
        double column = 0.;
        int valid = 0;
        for (int dy = -3; dy <= 3; ++dy) {
            int y = reflected(cy+dy, height);
            int p = y*width + x;
            // Binary erosion uses a cross with zeros beyond the image.
            // The box filter reflects this *eroded* mask, not the input.
            if (mask && (x == 0 || y == 0 || x == width-1 || y == height-1 ||
                         !mask[p] || !mask[p-1] || !mask[p+1] ||
                         !mask[p-width] || !mask[p+width])) continue;
            double center = intensity(rgb[p]);
            double north = intensity(rgb[y ? p-width : p]);
            double south = intensity(rgb[y+1 < height ? p+width : p]);
            double west = intensity(rgb[x ? p-1 : p]);
            double east = intensity(rgb[x+1 < width ? p+1 : p]);
            float vertical = float(north + south - 2.*center);
            float horizontal = float(west + east - 2.*center);
            column += fabsf(vertical + horizontal);
            ++valid;
        }
        signal += float(column / 7.);
        support += float(valid / 7.);
    }
    float contrast = float(signal / 7.);
    out[i] = mask ? contrast / fmaxf(float(support / 7.), .25f) : contrast;
}

__device__ float interpolate(double3 w, double a, double b, double c) {
    return float(w.x*a + w.y*b + w.z*c);
}

__device__ unsigned char channel(float sum, float weight) {
    int rounded = __float2int_rn(sum / fmaxf(weight, 1e-7f));
    return (unsigned char)min(255, max(0, rounded));
}

extern "C" __global__ void capture_samples(
        int count, int samples, int width, int height, float tolerance,
        const double3 *corners, const double3 *weights, const Key *hits,
        const uchar3 *rgb, const unsigned char *mask, uchar4 *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const double3 *p = corners + 3*(i / samples);
    double3 w = weights[i % samples];
    float z = interpolate(w, p[0].z, p[1].z, p[2].z);
    if (!(z > 1e-6f) || !isfinite(z)) {
        out[i] = make_uchar4(0, 0, 0, 0);
        return;
    }
    float u = interpolate(w, p[0].x, p[1].x, p[2].x) / z - .5f;
    float v = interpolate(w, p[0].y, p[1].y, p[2].y) / z - .5f;
    // Beyond the one-tap margin every in-frame weight is zero. Check
    // before converting to integers, even for near-plane projections.
    if (!(u > -1.f && v > -1.f && u < width && v < height)) {
        out[i] = make_uchar4(0, 0, 0, 0);
        return;
    }
    int x = __float2int_rd(u), y = __float2int_rd(v);
    // NumPy subtracts int32 from float32 in double precision, then casts
    // the product once to float32 before the accumulation.
    double du = double(u)-x, dv = double(v)-y;
    float total = 0.f, r = 0.f, g = 0.f, b = 0.f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        int a = tap & 1, d = tap >> 1;
        int px = x+a, py = y+d;
        if ((unsigned)px >= (unsigned)width || (unsigned)py >= (unsigned)height) continue;
        int pixel = py*width + px;
        if (mask && !mask[pixel]) continue;
        float inverse = __uint_as_float((unsigned)(hits[pixel] >> 32));
        if (!(inverse > 0.f)) continue;
        float visible = 1.f / inverse;
        if (!(visible > 0.f && fabsf(z-visible) <= tolerance*z)) continue;
        float weight = float((a ? du : 1.-du) * (d ? dv : 1.-dv));
        uchar3 color = rgb[pixel];
        total += weight;
        r += color.x * weight;
        g += color.y * weight;
        b += color.z * weight;
    }
    out[i] = make_uchar4(channel(r, total), channel(g, total),
                         channel(b, total), total > .45f);
}
