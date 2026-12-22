#include <metal_stdlib>
using namespace metal;

// Stable forms of -log(tanh(x/2)) at either end of the finite input range.
inline float phi(float x) {
    x=clamp(x,1e-11f,28.f);
    float z=x*x;
    float a=exp(-x);
    float low=log((2.f+z*(1.f/6.f+z*(-1.f/360.f+z/15120.f)))/x);
    float middle=log((1.f+a)/max(1.f-a,1.e-7f));
    float high=2.f*a*(1.f+a*a/3.f);
    return x<0.5f ? low : (x>4.f ? high : middle);
}

// One SIMD group processes one full packet in the CPU graph's original row order.
// The host verifies each check has 32 to 64 edges. No row repeats an edge.
kernel void layered(device float *post [[buffer(0)]], device float *msg [[buffer(1)]],
                    device const uint *start [[buffer(2)]], device const uint *to [[buffer(3)]],
                    device uint *done [[buffer(4)]], constant uint4& cfg [[buffer(5)]],
                    uint threadID [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint p=threadID/32;
    if (p>=cfg.x) return;
    post+=p*6120;
    msg+=p*cfg.z;
    bool good=false;
    for (uint iter=0;iter<cfg.w;iter++) {
        for (uint c=0;c<cfg.y;c++) {
            uint k=start[c]+lane;
            bool both=k+32<start[c+1];
            uint i=to[k], j=both?to[k+32]:0;
            float a=post[i]-msg[k], b=both ? post[j]-msg[k+32] : 0.f;
            float x=phi(abs(a)), y=both ? phi(abs(b)) : 0.f;
            uint parity=simd_sum(uint(a<0.f)+uint(b<0.f)) & 1u;
            // Keep one greatest term separate so subtracting it does not cancel small terms.
            float big=simd_max(max(x,y));
            uint win=simd_min(max(x,y)==big ? uint(lane) : 32u);
            bool chosenX=lane==win && x>=y;
            bool chosenY=lane==win && y>x;
            float rest=simd_sum((chosenX ? 0.f:x)+(chosenY ? 0.f:y));
            float u=phi(chosenX ? rest : (rest-x)+big);
            float v=phi(chosenY ? rest : (rest-y)+big);
            u=(parity ^ uint(a<0.f)) ? -u : u;
            v=(parity ^ uint(b<0.f)) ? -v : v;
            post[i]=a+u;
            msg[k]=u;
            if (both) { post[j]=b+v; msg[k+32]=v; }
            simdgroup_barrier(mem_flags::mem_device);
        }
        good=true;
        for(uint c=0;c<cfg.y;c++) {
            uint k=start[c]+lane;
            uint sign=uint(post[to[k]]<0.f);
            if(k+32<start[c+1]) sign+=uint(post[to[k+32]]<0.f);
            if(simd_sum(sign)&1u){good=false;break;}
        }
        if(good) break;
    }
    if (lane==0) done[p]=uint(good);
}
