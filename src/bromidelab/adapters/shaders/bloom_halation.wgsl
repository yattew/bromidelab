// WebGPU WGSL compute shader for Triple-Scale MTF Highlight Bloom
// and Dual-Stage Emulsion Backscatter Halation delta computation.
// Matches CPU apply_bloom_and_halation(img, spec, edits, ref_width) - img
// in bromidelab.pipeline.kernels.
// Uses storage buffers only (zero optional WebGPU features).

struct BloomParams {
    // (full_w, full_h, src_w, src_h)
    dims: vec4<u32>,
    // (dst_w, dst_h, radius, flags)
    out_dims: vec4<u32>,
    // (bloom_amt_scaled, t_low, hal_amt_scaled, 0.0)
    p0: vec4<f32>,
    // (weight_r, weight_g, weight_b, 0.0)
    p1: vec4<f32>,
    // 1D Gaussian half-kernel weights w[0..23] (radius <= 23)
    weights: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<uniform> params: BloomParams;

fn sanitize_finite(v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    let exp_bits = bits & 0x7f800000u;
    if (exp_bits == 0x7f800000u) {
        let mant = bits & 0x007fffffu;
        if (mant != 0u) {
            return 0.0; // NaN -> 0
        }
        return select(64.0, 0.0, (bits & 0x80000000u) != 0u); // +Inf -> 64, -Inf -> 0
    }
    return v;
}

fn luma_rec2020(c: vec3<f32>) -> f32 {
    return 0.2627 * c.x + 0.6780 * c.y + 0.0593 * c.z;
}

// Matches cv2.BORDER_REFLECT (fedcba|abcdefgh|hgfedcb)
fn reflect_idx(i: i32, n: i32) -> i32 {
    if (n <= 1) {
        return 0;
    }
    var x = i;
    while (x < 0 || x >= n) {
        if (x < 0) {
            x = -x - 1;
        } else {
            x = 2 * n - 1 - x;
        }
    }
    return x;
}

// Matches cv2.BORDER_REFLECT_101 (gfedcb|abcdefgh|gfedcba)
fn reflect101_idx(i: i32, n: i32) -> i32 {
    if (n <= 1) {
        return 0;
    }
    var x = i;
    if (x < 0) {
        x = -x;
    }
    if (x >= n) {
        x = 2 * n - 2 - x;
    }
    return clamp(x, 0, n - 1);
}

fn kernel_weight(k: u32) -> f32 {
    let v = params.weights[k >> 2u];
    let lane = k & 3u;
    if (lane == 0u) {
        return v.x;
    }
    if (lane == 1u) {
        return v.y;
    }
    if (lane == 2u) {
        return v.z;
    }
    return v.w;
}

// ============================================================================
// Pass: bloom_extract_pass
// Reads packed RGB input, computes highlight-weighted src_b, clears acc & out.
// ============================================================================
@group(0) @binding(1) var<storage, read> be_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> be_work: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> be_acc: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> be_out: array<f32>;

@compute @workgroup_size(16, 16)
fn bloom_extract_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let base = idx * 3u;
    let rgb = max(
        vec3<f32>(
            sanitize_finite(be_in[base + 0u]),
            sanitize_finite(be_in[base + 1u]),
            sanitize_finite(be_in[base + 2u]),
        ),
        vec3<f32>(0.0),
    );
    let y = luma_rec2020(rgb);
    let t = clamp((y - 0.26) / 0.75, 0.0, 1.0);
    let w_bloom = t * t * (3.0 - 2.0 * t);
    be_work[idx] = vec4<f32>(rgb * w_bloom, 0.0);
    be_acc[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    be_out[base + 0u] = 0.0;
    be_out[base + 1u] = 0.0;
    be_out[base + 2u] = 0.0;
}

// ============================================================================
// Separable 1D Gaussian blur + area downsample + bilinear upsample accum
// ============================================================================
@group(0) @binding(1) var<storage, read> bl_src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> bl_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn add_direct_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let wt = vec4<f32>(params.p1.xyz, 0.0);
    bl_dst[idx] = bl_dst[idx] + bl_src[idx] * wt;
}

@compute @workgroup_size(16, 16)
fn blur_h_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.z;
    let h = params.dims.w;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let wi = i32(w);
    let row = gid.y * w;
    let x = i32(gid.x);
    let r = i32(params.out_dims.z);

    var acc = bl_src[row + gid.x] * kernel_weight(0u);
    for (var k: i32 = 1; k <= r; k = k + 1) {
        let wk = kernel_weight(u32(k));
        let xl = u32(reflect_idx(x - k, wi));
        let xr = u32(reflect_idx(x + k, wi));
        acc = acc + (bl_src[row + xl] + bl_src[row + xr]) * wk;
    }
    bl_dst[row + gid.x] = acc;
}

@compute @workgroup_size(16, 16)
fn blur_v_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.z;
    let h = params.dims.w;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let hi = i32(h);
    let x = gid.x;
    let y = i32(gid.y);
    let r = i32(params.out_dims.z);

    var acc = bl_src[gid.y * w + x] * kernel_weight(0u);
    for (var k: i32 = 1; k <= r; k = k + 1) {
        let wk = kernel_weight(u32(k));
        let yu = u32(reflect_idx(y - k, hi));
        let yd = u32(reflect_idx(y + k, hi));
        acc = acc + (bl_src[yu * w + x] + bl_src[yd * w + x]) * wk;
    }
    bl_dst[gid.y * w + x] = acc;
}

@compute @workgroup_size(16, 16)
fn blur_v_accum_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.z;
    let h = params.dims.w;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let hi = i32(h);
    let x = gid.x;
    let y = i32(gid.y);
    let r = i32(params.out_dims.z);
    let idx = gid.y * w + x;

    var acc = bl_src[idx] * kernel_weight(0u);
    for (var k: i32 = 1; k <= r; k = k + 1) {
        let wk = kernel_weight(u32(k));
        let yu = u32(reflect_idx(y - k, hi));
        let yd = u32(reflect_idx(y + k, hi));
        acc = acc + (bl_src[yu * w + x] + bl_src[yd * w + x]) * wk;
    }
    let wt = vec4<f32>(params.p1.xyz, 0.0);
    bl_dst[idx] = bl_dst[idx] + acc * wt;
}

@compute @workgroup_size(16, 16)
fn downsample_area_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sw = params.dims.z;
    let sh = params.dims.w;
    let dw = params.out_dims.x;
    let dh = params.out_dims.y;
    if (gid.x >= dw || gid.y >= dh) {
        return;
    }
    let x0_f = (f32(gid.x) * f32(sw)) / f32(dw);
    let x1_f = (f32(gid.x + 1u) * f32(sw)) / f32(dw);
    let y0_f = (f32(gid.y) * f32(sh)) / f32(dh);
    let y1_f = (f32(gid.y + 1u) * f32(sh)) / f32(dh);

    let x0 = i32(floor(x0_f));
    let x1 = min(i32(sw), max(x0 + 1, i32(ceil(x1_f))));
    let y0 = i32(floor(y0_f));
    let y1 = min(i32(sh), max(y0 + 1, i32(ceil(y1_f))));

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var wsum = 0.0;
    for (var sy: i32 = y0; sy < y1; sy = sy + 1) {
        let wy = max(0.0, min(f32(sy + 1), y1_f) - max(f32(sy), y0_f));
        let row = u32(sy) * sw;
        for (var sx: i32 = x0; sx < x1; sx = sx + 1) {
            let wx = max(0.0, min(f32(sx + 1), x1_f) - max(f32(sx), x0_f));
            let wt = wx * wy;
            acc = acc + bl_src[row + u32(sx)] * wt;
            wsum = wsum + wt;
        }
    }
    bl_dst[gid.y * dw + gid.x] = acc / max(wsum, 1e-6);
}

@compute @workgroup_size(16, 16)
fn upsample_accum_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dw = params.out_dims.x;
    let dh = params.out_dims.y;
    if (gid.x >= dw || gid.y >= dh) {
        return;
    }
    let sw = params.dims.z;
    let sh = params.dims.w;

    // Match cv2.resize(..., INTER_LINEAR) pixel-center mapping.
    let sx_f = clamp((f32(gid.x) + 0.5) * (f32(sw) / f32(dw)) - 0.5, 0.0, f32(sw - 1u));
    let sy_f = clamp((f32(gid.y) + 0.5) * (f32(sh) / f32(dh)) - 0.5, 0.0, f32(sh - 1u));

    let sx0 = clamp(i32(floor(sx_f)), 0, i32(sw) - 1);
    let sy0 = clamp(i32(floor(sy_f)), 0, i32(sh) - 1);
    let sx1 = min(sx0 + 1, i32(sw) - 1);
    let sy1 = min(sy0 + 1, i32(sh) - 1);
    let fx = clamp(sx_f - floor(sx_f), 0.0, 1.0);
    let fy = clamp(sy_f - floor(sy_f), 0.0, 1.0);

    let r0 = u32(sy0) * sw;
    let r1 = u32(sy1) * sw;
    let c00 = bl_src[r0 + u32(sx0)];
    let c10 = bl_src[r0 + u32(sx1)];
    let c01 = bl_src[r1 + u32(sx0)];
    let c11 = bl_src[r1 + u32(sx1)];
    let sampled = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);

    let idx = gid.y * dw + gid.x;
    let wt = vec4<f32>(params.p1.xyz, 0.0);
    bl_dst[idx] = bl_dst[idx] + sampled * wt;
}

// ============================================================================
// Pass: bloom_finalize_pass
// Writes bloom_delta = veil * (bloom_amt * 0.72) / (1.0 + 0.35 * in) to b_out.
// ============================================================================
@group(0) @binding(1) var<storage, read> bf_in: array<f32>;
@group(0) @binding(2) var<storage, read> bf_acc: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> bf_out: array<f32>;

@compute @workgroup_size(16, 16)
fn bloom_finalize_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let base = idx * 3u;
    let rgb = max(
        vec3<f32>(
            sanitize_finite(bf_in[base + 0u]),
            sanitize_finite(bf_in[base + 1u]),
            sanitize_finite(bf_in[base + 2u]),
        ),
        vec3<f32>(0.0),
    );
    let veil = bf_acc[idx].xyz;
    let roll = vec3<f32>(1.0) / max(vec3<f32>(1.0) + 0.35 * rgb, vec3<f32>(1e-4));
    let delta = veil * params.p0.x * roll;
    bf_out[base + 0u] = delta.x;
    bf_out[base + 1u] = delta.y;
    bf_out[base + 2u] = delta.z;
}

// ============================================================================
// Pass: hal_luma_pass
// Computes luma y2 of (in + bloom_delta). If flags == 1, clears out first.
// ============================================================================
@group(0) @binding(1) var<storage, read> hl_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> hl_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> hl_y: array<f32>;

@compute @workgroup_size(16, 16)
fn hal_luma_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let base = idx * 3u;
    var rgb = vec3<f32>(
        sanitize_finite(hl_in[base + 0u]),
        sanitize_finite(hl_in[base + 1u]),
        sanitize_finite(hl_in[base + 2u]),
    );
    if (params.out_dims.w != 0u) {
        hl_out[base + 0u] = 0.0;
        hl_out[base + 1u] = 0.0;
        hl_out[base + 2u] = 0.0;
    } else {
        rgb = rgb + vec3<f32>(
            hl_out[base + 0u],
            hl_out[base + 1u],
            hl_out[base + 2u],
        );
    }
    hl_y[idx] = luma_rec2020(rgb);
}

// ============================================================================
// Pass: hal_extract_pass
// Computes Sobel edge-boosted halation energy from y2 & (in + bloom_delta).
// Clears acc buffer for multi-scale halation accumulation.
// ============================================================================
@group(0) @binding(1) var<storage, read> he_in: array<f32>;
@group(0) @binding(2) var<storage, read> he_out: array<f32>;
@group(0) @binding(3) var<storage, read> he_y: array<f32>;
@group(0) @binding(4) var<storage, read_write> he_work: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> he_acc: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn hal_extract_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let wi = i32(w);
    let hi = i32(h);
    let x = i32(gid.x);
    let y = i32(gid.y);

    let xm = u32(reflect101_idx(x - 1, wi));
    let x0 = gid.x;
    let xp = u32(reflect101_idx(x + 1, wi));
    let ym = u32(reflect101_idx(y - 1, hi));
    let y0 = gid.y;
    let yp = u32(reflect101_idx(y + 1, hi));

    let tl = he_y[ym * w + xm];
    let t  = he_y[ym * w + x0];
    let tr = he_y[ym * w + xp];
    let l  = he_y[y0 * w + xm];
    let r  = he_y[y0 * w + xp];
    let bl = he_y[yp * w + xm];
    let b  = he_y[yp * w + x0];
    let br = he_y[yp * w + xp];

    let gx = ((tr + 2.0 * r + br) - (tl + 2.0 * l + bl)) * 0.125;
    let gy = ((bl + 2.0 * b + br) - (tl + 2.0 * t + tr)) * 0.125;
    let edge_boost = 1.0 + 1.5 * clamp(sqrt(gx * gx + gy * gy) * 1.8, 0.0, 1.0);

    let idx = y0 * w + x0;
    let y2 = he_y[idx];
    let excess = max(0.0, y2 - params.p0.y);

    let base = idx * 3u;
    let rgb = max(
        vec3<f32>(
            sanitize_finite(he_in[base + 0u]) + he_out[base + 0u],
            sanitize_finite(he_in[base + 1u]) + he_out[base + 1u],
            sanitize_finite(he_in[base + 2u]) + he_out[base + 2u],
        ),
        vec3<f32>(0.0),
    );
    let energy = (excess * edge_boost) * (rgb / max(y2, 0.05));
    he_work[idx] = vec4<f32>(energy, 0.0);
    he_acc[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

// ============================================================================
// Pass: hal_finalize_pass
// Adds halation delta = halo * (hal_amt * 1.25) to b_out.
// ============================================================================
@group(0) @binding(1) var<storage, read> hf_acc: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> hf_out: array<f32>;

@compute @workgroup_size(16, 16)
fn hal_finalize_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let base = idx * 3u;
    let delta = hf_acc[idx].xyz * params.p0.z;
    hf_out[base + 0u] = hf_out[base + 0u] + delta.x;
    hf_out[base + 1u] = hf_out[base + 1u] + delta.y;
    hf_out[base + 2u] = hf_out[base + 2u] + delta.z;
}
