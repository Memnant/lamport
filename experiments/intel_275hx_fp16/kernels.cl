// OpenCL C 1.2. The two projection kernels consume the same row-major FP16 weights.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__kernel void stamp(__global uint *buf, uint salt) {
    uint i = get_global_id(0);
    buf[i] = (i ^ salt) * 2654435761u + (i >> 3);
}

// Exactly 32 coalesced reads per lane. The checksums are unsigned, modulo 2^32.
__kernel void stream(__global const uint4 *src, __global uint4 *out) {
    uint i = get_global_id(0), stride = get_global_size(0);
    uint4 s = 0;
    for (uint r = 0; r < 32; ++r) s += src[i + r * stride];
    out[i] = s;
}

__kernel void decode(__global const half *a, __global const half8 *w,
                     __global half8 *c, uint k, uint nx) {
    // 16 adjacent eight-column vectors, 8 partial sums over K.
    uint j = get_global_id(0), row = get_group_id(1);
    uint x = get_local_id(0), y = get_local_id(1);
    __local half8 partial[8][16];
    half8 v = 0;
    for (uint t = y; t < k; t += 8)
        v = fma((half8)(a[row*k+t]), w[t*nx+j], v);
    partial[y][x] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!y) {
        for (uint t = 1; t < 8; ++t) v += partial[t][x];
        c[row*nx+j] = v;
    }
}

__kernel void wide(__global const half *a, __global const half8 *w,
                   __global half8 *c, uint k, uint nx) {
    // One work item accumulates a 4x8 tile.
    uint j = get_global_id(0), row = get_global_id(1) * 4;
    half8 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint t = 0; t < k; ++t) {
        half8 b = w[t*nx+j];
        a0 = fma((half8)(a[(row+0)*k+t]), b, a0);
        a1 = fma((half8)(a[(row+1)*k+t]), b, a1);
        a2 = fma((half8)(a[(row+2)*k+t]), b, a2);
        a3 = fma((half8)(a[(row+3)*k+t]), b, a3);
    }
    c[row*nx+j] = a0;
    c[(row+1)*nx+j] = a1;
    c[(row+2)*nx+j] = a2;
    c[(row+3)*nx+j] = a3;
}

// Single query, one work-group per query head. Adjacent heads share K and V.
__kernel void attend(__global const half *q, __global const half *key,
                     __global const half *val, __global half *out, uint length) {
    uint h = get_group_id(0), lane = get_local_id(0);
    uint base = (h / 2) * length * 128;
    __local float scores[1024], tmp[128];
    float mx = -INFINITY;
    for (uint t = lane; t < length; t += 128) {
        float s = 0;
        for (uint i = 0; i < 128; i += 4) {
            float4 a = convert_float4(vload4(0, q + h*128 + i));
            float4 b = convert_float4(vload4(0, key + base + t*128 + i));
            s += dot(a, b);
        }
        s *= rsqrt(128.0f);
        scores[t] = s;
        mx = fmax(mx, s);
    }
    tmp[lane] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint d = 64; d > 0; d /= 2) {
        if (lane < d) tmp[lane] = fmax(tmp[lane], tmp[lane+d]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    mx = tmp[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0;
    for (uint t = lane; t < length; t += 128) {
        float e = exp(scores[t] - mx);
        scores[t] = e;
        sum += e;
    }
    tmp[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint d = 64; d > 0; d /= 2) {
        if (lane < d) tmp[lane] += tmp[lane+d];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float pv = 0;
    for (uint t = 0; t < length; ++t)
        pv += scores[t] * convert_float(val[base + t*128 + lane]);
    out[h*128 + lane] = convert_half_rte(pv / tmp[0]);
}
