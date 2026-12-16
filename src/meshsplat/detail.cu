// Match local tangent patches in two baselines. The matching score is invariant
// to a constant brightness change. A masked tap invalidates the entire patch.
typedef unsigned char Byte;
typedef long long Index;

struct Camera {
    float3 center, row0, row1, row2;
    float focal;
};
struct Image {
    Index first, width, height, start, dw, dh;
};

__device__ float3 add(float3 a, float3 b) {
    return make_float3(a.x+b.x, a.y+b.y, a.z+b.z);
}
__device__ float3 sub(float3 a, float3 b) {
    return make_float3(a.x-b.x, a.y-b.y, a.z-b.z);
}
__device__ float3 mul(float3 v, float t) {
    return make_float3(v.x*t, v.y*t, v.z*t);
}
__device__ float dot3(float3 a, float3 b) {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
__device__ float3 unit(float3 d) {
    return mul(d, rsqrtf(fmaxf(dot3(d,d), 1.e-38f)));
}
__device__ float3 cross3(float3 a, float3 b) {
    return make_float3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
__device__ float3 project(const Camera& cam, float3 d) {
    return make_float3(dot3(d,cam.row0), dot3(d,cam.row1), dot3(d,cam.row2));
}

__device__ bool inside(float3 h, const Image& img) {
    return h.z>0 && h.x>3*h.z && h.y>3*h.z &&
           h.x<(img.width-3)*h.z && h.y<(img.height-3)*h.z;
}

__device__ bool visible(float3 h, const Image& img, const Byte *luma, const float *depth) {
    float u = h.x/h.z, v = h.y/h.z;
    int x = int(u*img.dw/img.width), y = int(v*img.dh/img.height);
    float z = depth[img.start+y*img.dw+x];
    return z>0 && fabsf(z-h.z)<=.02f*h.z && luma[img.first+int(v)*img.width+int(u)];
}

// Cache one visibility byte per camera and edge before ranking. Otherwise
// every additional slot in the shortlist would page in every image again.
extern "C" __global__ void cache_visibility(
    int n, const float3 *edges, const Camera *cams, const Image *layout,
    const Byte *luma, const float *depth, int candidates, const int *indices, Byte *mask) {
    int i = blockIdx.x*blockDim.x + threadIdx.x, k = blockIdx.y;
    if (i >= n || k >= candidates) return;
    int id = indices[k];
    const Camera& c = cams[id];
    const Image& img = layout[id];
    float3 m = mul(add(edges[2*i],edges[2*i+1]),.5f);
    float3 h = project(c,sub(m,c.center));
    mask[k*n+i] = inside(h,img) && visible(h,img,luma,depth);
}

extern "C" __global__ void select_views(
    int n, const float3 *edges, const float3 *normals, const Camera *cams, const Image *layout,
    const Byte *luma, const float *depth, int candidates, const int *indices, int *chosen,
    Byte *code, const Byte *mask, int width, const int *exclude) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    code[i] = 0;
    float3 a = edges[2*i], b = edges[2*i+1], m = mul(add(a,b), .5f);
    float3 normal = normals[i];
    float3 blocked = make_float3(0.f,0.f,0.f);
    if (exclude && exclude[i]>=0) blocked = unit(sub(m,cams[exclude[i]].center));
    for (int j=0; j<width; ++j) {
        if (j && chosen[width*i+j-1]<0) break;
        float3 ref;
        if (j) ref = unit(sub(m,cams[chosen[width*i]].center));
        int winner = -1;
        float top = 0;
        for (int k=0; k<candidates; ++k) {
            if (mask && !mask[k*n+i]) continue;
            int id = indices[k];
            const Camera& c = cams[id];
            const Image& img = layout[id];
            float3 d = sub(m,c.center);
            float3 h = project(c,d);
            if (!mask && !inside(h,img)) continue;
            float3 dir = unit(d);
            if (exclude && dot3(dir,blocked)>=.9975f) continue;
            float cosine = -dot3(dir,normal);
            if (cosine <= .24f) continue;
            float score = cosine*cosine*c.focal/h.z;
            if (j) {
                float angle = dot3(dir,ref);
                if (angle<=.70f || angle>=.9975f) continue;
                score *= fminf(1.f,(1.f-angle)*25.f)*fminf(1.f,(angle-.70f)*5.f);
            }
            if (score <= top) continue;
            bool distinct = true;
            for (int k0=1; k0<j && distinct; ++k0) {
                float3 old = unit(sub(m,cams[chosen[width*i+k0]].center));
                distinct = dot3(dir,old)<.9985f;
            }
            if (!distinct) continue;
            if (!mask && !visible(h,img,luma,depth)) continue;
            winner = id;
            top = score;
        }
        if (winner < 0) break;
        chosen[width*i+j] = winner;
    }
    if (chosen[width*i+2] < 0) return;
    code[i] = 1;
    const Camera& c = cams[chosen[width*i]];
    float3 e = sub(b,a);
    float length = sqrtf(dot3(e,e));
    if (length*c.focal < 2.f*dot3(sub(m,c.center),c.row2) ||
        fabsf(dot3(unit(e),normal)) >= .65f) return;
    code[i] = 2;
}

__device__ float luma_at(const Byte *pixels, const Image& img, float3 p) {
    if (p.z <= 0) return 0.f;
    float u = p.x/p.z - .5f, v = p.y/p.z - .5f;
    if (!(u>=0 && v>=0 && u<img.width-1 && v<img.height-1)) return 0.f;
    int x = int(u), y = int(v);
    const Byte *q = pixels + img.first + y*img.width + x;
    int a = q[0], b = q[1], c = q[img.width], d = q[img.width+1];
    if (!a || !b || !c || !d) return 0.f;
    float top = a + (u-x)*(b-a);
    return top + (v-y)*(c+(u-x)*(d-c)-top);
}

extern "C" __global__ void measure(
    int n, const float3 *edges, const float3 *normals, const Camera *cams, const Image *layout,
    const Byte *luma, const float *depth, const int *chosen, const Byte *code, float *out,
    int width, int first_col, int end_col) {
    int lane = blockIdx.x*blockDim.x+threadIdx.x;
    int stride = 3*(end_col-first_col);
    if (lane >= n*stride) return;
    int i = lane/stride;
    if (code[i]!=2) return;
    int col = first_col+(lane%stride)/3;
    int first = chosen[width*i], second = chosen[width*i+col];
    if (second<0) return;
    int t = 3*((width-1)*i+col-1)+lane%3;
    const Camera& ref = cams[first];
    const Camera& other = cams[second];
    float3 a = edges[2*i], b = edges[2*i+1], m = mul(add(a,b),.5f), e = sub(b,a);
    float spacing = 1.5f*dot3(sub(m,ref.center),ref.row2)/ref.focal;
    float3 normal = normals[i], u = unit(cross3(normal,e)), v = cross3(normal,u);
    float3 anchor = t%3==0 ? a : (t%3==1 ? m : b);
    float3 center = sub(anchor,ref.center);
    float step = .18f*sqrtf(dot3(e,e))/fminf(-1.e-10f,dot3(center,normal));
    // Each patch sample lies on a primary ray. Translation along the normal
    // changes the source homography by one scalar multiple of that ray.
    float3 base = project(other,center);
    float3 du = mul(project(other,u),spacing), dv = mul(project(other,v),spacing);
    float3 shift = project(other,sub(ref.center,other.center));
    const int dx[13]={0,-1,0,1,-2,-1,0,1,2,-1,0,1,0};
    const int dy[13]={-2,-1,-1,-1,0,0,0,0,0,1,1,1,2};
    float primary[13];
    float avg = 0.f;
    #pragma unroll
    for (int s=0; s<13; ++s) {
        float3 r = add(center, mul(add(mul(u,dx[s]), mul(v,dy[s])),spacing));
        float g = luma_at(luma,layout[first],project(ref,r));
        if (g==0.f) return;
        primary[s] = g;
        avg += g;
    }
    avg *= 1.f/13;
    float energy = 0;
    #pragma unroll
    for (int s=0; s<13; ++s) {
        primary[s] -= avg;
        energy += primary[s]*primary[s];
    }
    if (energy <= 13*2.5f*2.5f) return;
    // Sample again around the coarse maximum. This matters when the
    // projection moves by several pixels over one coarse depth interval.
    auto correlation = [&](float delta) {
        float k = 1.f+delta*step, cov = 0.f, total = 0.f, square = 0.f;
        bool valid = true;
        #pragma unroll
        for (int s=0; s<13; ++s) {
            float3 r = add(base, add(mul(du,dx[s]),mul(dv,dy[s])));
            float g = luma_at(luma,layout[second],add(mul(r,k),shift));
            valid &= g>0;
            // Center at the primary mean to avoid cancellation on bright surfaces.
            g -= avg;
            total += g;
            square += g*g;
            cov += primary[s]*g;
        }
        float variance = square-total*total*(1.f/13);
        float rho = valid && variance>13*2.5f*2.5f ? cov*rsqrtf(energy*variance) : -2.f;
        return rho;
    };
    float score[9], peak = -2.f;
    int best = 0;
    #pragma unroll 1
    for (int h=0; h<9; ++h) {
        float rho = correlation(h-4);
        score[h] = rho;
        if (rho>peak) { peak=rho; best=h; }
    }
    if (best==0 || best==8 || peak<=.71f) return;
    float left=score[best-1], right=score[best+1], curve=2*peak-left-right;
    if (left<=-1.1f || right<=-1.1f || curve<=.002f) return;
    float alt = -2.f;
    #pragma unroll
    for (int j=0; j<9; ++j) if (abs(best-j)>1) alt=fmaxf(alt,score[j]);
    if (alt<=-1.1f || peak-alt<=.003f) return;
    float correction = fminf(.5f,fmaxf(-.5f,.5f*(right-left)/curve));
    float delta = best-4+correction;
    left = correlation(delta-1.f/3);
    peak = correlation(delta);
    right = correlation(delta+1.f/3);
    curve = 2*peak-left-right;
    if (left>-1.1f && right>-1.1f && peak>.71f && curve>.00025f) {
        delta += fminf(1.f,fmaxf(-1.f,.5f*(right-left)/curve))/3;
    }
    out[t] = .18f*delta;
}
