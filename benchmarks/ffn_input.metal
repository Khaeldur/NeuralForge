#include <metal_stdlib>
using namespace metal;

// The fixed kernel needs only 256 positions. The control appends QKV weights.
constant uint dim = 768;

// One tile per group. Read contiguous channels, write contiguous positions.
kernel void gather16(device const ushort *ids [[buffer(0)]],
                     device ushort *dst [[buffer(1)]],
                     device const ushort *table [[buffer(2)]],
                     constant uint &strideANE [[buffer(4)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup ushort tile[16][17];
    uint d = group.x*16, t = group.y*16;
    tile[tid.y][tid.x] = table[uint(ids[t+tid.y])*dim + d+tid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dst[(d+tid.y)*strideANE + t+tid.x] = tile[tid.x][tid.y];
}

// One group per token. This path does not require the normalized table.
kernel void normalize32(device const ushort *ids [[buffer(0)]],
                        device half *dst [[buffer(1)]],
                        device const float *embed [[buffer(2)]],
                        device const float *weight [[buffer(3)]],
                        constant uint &strideANE [[buffer(4)]],
                        uint t [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]],
                        uint simdID [[simdgroup_index_in_threadgroup]],
                        uint simdLane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    float x[3], ss = 0.0f;
    for (uint j=0; j<3; j++) {
        x[j] = embed[uint(ids[t])*dim + lane + 256*j];
        ss += x[j]*x[j];
    }
    float total = simd_sum(ss);
    if (!simdLane) partial[simdID] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = simd_sum(simdLane < 8 ? partial[simdLane] : 0.0f);
    float scale = rsqrt(total/float(dim) + 1e-5f);
    for (uint j=0; j<3; j++) {
        uint d = lane + 256*j;
        dst[d*strideANE+t] = half(x[j]*scale*weight[d]);
    }
}
