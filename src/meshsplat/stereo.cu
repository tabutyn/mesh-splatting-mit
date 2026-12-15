// Masked, calibrated multiview plane sweep. Blocks cover 16x16 image patches
// with a two-pixel shared-memory halo, one block layer per depth hypothesis.
__device__ float sample(const float *image, int3 shape, float x, float y) {
    if (!(x >= 0 && y >= 0 && x < shape.y-1 && y < shape.z-1)) return -2.f;
    int i = int(x), j = int(y);
    const float *q = image + shape.x + j*shape.y + i;
    float a = q[0], b = q[1], c = q[shape.y], d = q[shape.y+1];
    if (fminf(fminf(a,b), fminf(c,d)) < -1) return -2.f;
    float u = x-i, v = y-j;
    float top = a + u*(b-a);
    return top + v*(c + u*(d-c) - top);
}

__device__ float transform(const float *a, float x, float y, float inv) {
    return a[0]*x + a[1]*y + a[2] + a[3]*inv;
}

extern "C" __global__ void sweep(const float *ref, int width, int height,
                                  const float *images, const int3 *shapes,
                                  const float *params, int cameras, float start,
                                  float step, float *volume) {
    __shared__ float r[400], s[400];
    int x0 = blockIdx.x*16, y0 = blockIdx.y*16;
    int x = x0+threadIdx.x, y = y0+threadIdx.y;
    int lane = threadIdx.y*16+threadIdx.x;
    int center = (threadIdx.y+2)*20 + threadIdx.x+2;
    float inv = start + step*blockIdx.z;
    bool active = false;
    for (int k=lane; k<400; k+=256) {
        int xx=x0+k%20-2, yy=y0+k/20-2;
        float a = (unsigned(xx)<width && unsigned(yy)<height) ? ref[yy*width+xx] : -2.f;
        r[k]=a;
        active |= (a > -1.f);
    }
    int output = (blockIdx.z*height+y)*width+x;
    if (!__syncthreads_or(active)) {
        if (x<width && y<height) volume[output]=3.f;
        return;
    }

    float first=3.f, second=3.f;
    for (int v=0; v<cameras; v++) {
        const float *a = params+12*v;
        int3 shape = shapes[v];
        for (int k=lane; k<400; k+=256) {
            float xx=x0+k%20-1.5f, yy=y0+k/20-1.5f;
            float w = transform(a+8,xx,yy,inv);
            float value=-2.f;
            if (r[k]>-1.f && w>1.e-8f) {
                float u=transform(a,xx,yy,inv)/w - 0.5f;
                float t=transform(a+4,xx,yy,inv)/w - 0.5f;
                value = sample(images,shape,u,t);
            }
            s[k] = value;
        }
        __syncthreads();
        if (s[center]>-1.f) {
            float n=0, p=0, q=0, pp=0, qq=0, pq=0;
            #pragma unroll
            for (int dy=-2; dy<=2; dy++) {
                #pragma unroll
                for (int dx=-2; dx<=2; dx++) {
                    int k=center+dy*20+dx;
                    float b=s[k], c=r[k];
                    bool valid=b>-1.f;
                    b=valid ? b : 0.f;
                    c=valid ? c : 0.f;
                    n += valid;
                    p += c; q += b;
                    pp += c*c; qq += b*b; pq += c*b;
                }
            }
            float inv_n=1.f/n;
            float vr=pp-p*p*inv_n, vs=qq-q*q*inv_n;
            if (n>=12 && vr>n*1.6e-5f && vs>n*1.6e-5f) {
                float rho=(pq-p*q*inv_n)*rsqrtf(vr*vs);
                float cost=fmaxf(0.f,1.f-rho)+fminf(0.25f,fabsf(p-q)*inv_n*1.5f);
                second=fminf(second,fmaxf(first,cost));
                first=fminf(first,cost);
            }
        }
        __syncthreads();
    }
    if (x<width && y<height) {
        volume[output] = second<3.f ? 0.6f*first+0.4f*second : first+(cameras>1 ? 0.15f : 0.f);
    }
}

extern "C" __global__ void resolve(const float *volume, int count, int planes,
                                    float start, float step, float *depth, float *confidence) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=count) return;
    depth[i]=0.f; confidence[i]=0.f;
    int best=0;
    float low=3.f;
    for (int p=0; p<planes; p++) {
        float value=volume[p*count+i];
        if (value<low) { low=value; best=p; }
    }
    if (low>=0.8f) return;
    float other=3.f;
    int guard=max(2,planes/24);
    for (int p=0; p<planes; p++) {
        if (abs(p-best)>guard) other=fminf(other,volume[p*count+i]);
    }
    if (other>=3.f) return;
    float left=volume[max(0,best-1)*count+i], right=volume[min(planes-1,best+1)*count+i];
    bool interior = best>0 && best<planes-1 && left<3.f && right<3.f;
    float offset=0.f;
    if (interior) {
        float curve=fmaxf(1.e-6f,left+right-2*low);
        offset=fminf(.5f, fmaxf(-.5f, 0.5f*(left-right)/curve));
    }
    float q=fminf(1.f,(0.8f-low)/0.65f);
    float margin=fminf(1.f,(other-low)/(0.06f+0.18f*low));
    float conf=q*margin*(interior ? 1.f : 0.25f);
    if (conf>=0.01f) {
        confidence[i]=conf;
        depth[i]=1.f/(start+step*(best+offset));
    }
}
