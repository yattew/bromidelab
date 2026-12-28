// WebGPU WGSL compute shader for 4-scale opponent-chroma Garrote wavelet denoising.
// Matches CPU _apply_opponent_chroma_wavelets in bromidelab.adapters.denoiser.
// Uses storage buffers only (no optional WebGPU features).

struct WaveletParams {
    // (full_w, full_h, src_w, src_h)
    dims: vec4<u32>,
    // (dst_w, dst_h, radius, ds)
    out_dims: vec4<u32>,
    // (reserved, reserved, reserved, reserved)
    flags: vec4<u32>,
    // (chroma_s, luma_w, blend_w, inv_gamma)
    p0: vec4<f32>,
    // (thr_scale_1, thr_scale_2, gamma, 0.0)
    p1: vec4<f32>,
    // 1D Gaussian half-kernel weights w[0..19] (radius <= 18)
    weights: array<vec4<f32>, 5>,
};

@group(0) @binding(0) var<uniform> params: WaveletParams;

fn sanitize_pos(v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    let exp_bits = bits & 0x7f800000u;
    if (exp_bits == 0x7f800000u) {
        let mant = bits & 0x007fffffu;
        if (mant != 0u) {
            return 0.0; // NaN -> 0
        }
        return select(64.0, 0.0, (bits & 0x80000000u) != 0u); // +Inf -> 64, -Inf -> 0
    }
    return max(v, 0.0);
}

fn luma_rec2020(c: vec3<f32>) -> f32 {
    return 0.2627 * c.x + 0.6780 * c.y + 0.0593 * c.z;
}

fn smoothstep_scalar(lo: f32, hi: f32, x: f32) -> f32 {
    let t = clamp((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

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

fn shrink_pair(
    cur: vec2<f32>,
    nxt: vec2<f32>,
    aux: vec4<f32>,
    chroma_s: f32,
    thr_scale: vec2<f32>,
) -> vec2<f32> {
    let band = cur - nxt;
    let shadow_boost = aux.z;
    let edge_protect = aux.w;
    let thr = thr_scale * shadow_boost;
    let shrink_ratio = clamp(vec2<f32>(1.0) - (thr * thr) / (band * band + vec2<f32>(1e-8)), vec2<f32>(0.0), vec2<f32>(1.0));
    let keep = clamp(
        vec2<f32>(1.0) - vec2<f32>(chroma_s * edge_protect) * (vec2<f32>(1.0) - shrink_ratio),
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    return band * keep;
}

// ============================================================================
// Pass 0: prep_pass
// ============================================================================
@group(0) @binding(1) var<storage, read> prep_raw: array<f32>;
@group(0) @binding(2) var<storage, read> prep_oidn: array<f32>;
@group(0) @binding(3) var<storage, read_write> prep_aux: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> prep_c_cur: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> prep_c_acc: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> prep_lclean: array<vec2<f32>>;

@compute @workgroup_size(16, 16)
fn prep_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let base = idx * 3u;

    let raw = vec3<f32>(
        sanitize_pos(prep_raw[base + 0u]),
        sanitize_pos(prep_raw[base + 1u]),
        sanitize_pos(prep_raw[base + 2u]),
    );
    let oidn = vec3<f32>(
        sanitize_pos(prep_oidn[base + 0u]),
        sanitize_pos(prep_oidn[base + 1u]),
        sanitize_pos(prep_oidn[base + 2u]),
    );

    let y_raw = max(luma_rec2020(raw), 1e-6);
    let y_cln = max(luma_rec2020(oidn), 1e-6);
    let luma_w = params.p0.y;
    let blend_w = params.p0.z;
    let inv_gamma = params.p0.w;

    let y_target = (1.0 - luma_w) * y_raw + luma_w * y_cln;
    // Normalize raw chroma to smooth OIDN luminance and blend clean OIDN BEFORE wavelets so
    // OIDN's high-ISO chroma clouds get suppressed without polluting OIDN with noisy y_raw/y_cln.
    let raw_gain = y_cln / max(y_raw, y_cln * 0.5);
    let raw_norm = raw * raw_gain;
    let raw_c = max(raw_norm + vec3<f32>(y_cln - luma_rec2020(raw_norm)), vec3<f32>(0.0));
    let src_c = mix(raw_c, oidn, blend_w);
    let base_c = pow(src_c + vec3<f32>(1e-4), vec3<f32>(inv_gamma));

    let yp = luma_rec2020(base_c);
    let c1 = base_c.x - yp;
    let c2 = base_c.z - yp;
    let shadow_boost = 1.0 + 0.85 * (1.0 - smoothstep_scalar(0.08, 0.36, yp));
    let l_clean = pow(clamp(y_cln, 0.0, 2.5), inv_gamma);

    prep_aux[idx] = vec4<f32>(yp, y_target, shadow_boost, 1.0);
    prep_c_cur[idx] = vec2<f32>(c1, c2);
    prep_c_acc[idx] = vec2<f32>(0.0, 0.0);
    prep_lclean[idx] = vec2<f32>(l_clean, 0.0);
}

// ============================================================================
// Pass 1: edge_protect_pass (3x3 Sobel on prep_lclean.x -> aux.w)
// ============================================================================
@group(0) @binding(1) var<storage, read> edge_lclean: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> edge_aux: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn edge_protect_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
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

    let tl = edge_lclean[ym * w + xm].x;
    let t  = edge_lclean[ym * w + x0].x;
    let tr = edge_lclean[ym * w + xp].x;
    let l  = edge_lclean[y0 * w + xm].x;
    let r  = edge_lclean[y0 * w + xp].x;
    let bl = edge_lclean[yp * w + xm].x;
    let b  = edge_lclean[yp * w + x0].x;
    let br = edge_lclean[yp * w + xp].x;

    let gx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
    let gy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
    let edge_grad = sqrt(gx * gx + gy * gy);
    let edge_protect = clamp(1.0 - edge_grad / 0.25, 0.45, 1.0);

    let idx = y0 * w + x0;
    var a = edge_aux[idx];
    a.w = edge_protect;
    edge_aux[idx] = a;
}

// ============================================================================
// Separable 1D blur passes + area downsample (vec2<f32> packed c1, c2)
// ============================================================================
@group(0) @binding(1) var<storage, read> bl_src: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> bl_dst: array<vec2<f32>>;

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

    var acc = vec2<f32>(0.0, 0.0);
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

// ============================================================================
// Fused vertical blur + Garrote shrinkage (ds == 1) & bilinear upsample shrink
// ============================================================================
@group(0) @binding(1) var<storage, read> sk_tmp: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> sk_aux: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> sk_c_cur: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> sk_c_acc: array<vec2<f32>>;

@compute @workgroup_size(16, 16)
fn blur_v_shrink_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let hi = i32(h);
    let x = gid.x;
    let y = i32(gid.y);
    let r = i32(params.out_dims.z);
    let idx = gid.y * w + x;

    var nxt = sk_tmp[idx] * kernel_weight(0u);
    for (var k: i32 = 1; k <= r; k = k + 1) {
        let wk = kernel_weight(u32(k));
        let yu = u32(reflect_idx(y - k, hi));
        let yd = u32(reflect_idx(y + k, hi));
        nxt = nxt + (sk_tmp[yu * w + x] + sk_tmp[yd * w + x]) * wk;
    }

    let cur = sk_c_cur[idx];
    let aux = sk_aux[idx];
    let contrib = shrink_pair(cur, nxt, aux, params.p0.x, params.p1.xy);
    sk_c_acc[idx] = sk_c_acc[idx] + contrib;
    sk_c_cur[idx] = nxt;
}

@compute @workgroup_size(16, 16)
fn shrink_upsample_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let sw = params.dims.z;
    let sh = params.dims.w;
    let idx = gid.y * w + gid.x;

    // Match cv2.resize(..., INTER_LINEAR) pixel-center mapping.
    let sx_f = clamp((f32(gid.x) + 0.5) * (f32(sw) / f32(w)) - 0.5, 0.0, f32(sw - 1u));
    let sy_f = clamp((f32(gid.y) + 0.5) * (f32(sh) / f32(h)) - 0.5, 0.0, f32(sh - 1u));

    let sx0 = clamp(i32(floor(sx_f)), 0, i32(sw) - 1);
    let sy0 = clamp(i32(floor(sy_f)), 0, i32(sh) - 1);
    let sx1 = min(sx0 + 1, i32(sw) - 1);
    let sy1 = min(sy0 + 1, i32(sh) - 1);
    let fx = clamp(sx_f - floor(sx_f), 0.0, 1.0);
    let fy = clamp(sy_f - floor(sy_f), 0.0, 1.0);

    let r0 = u32(sy0) * sw;
    let r1 = u32(sy1) * sw;
    let c00 = sk_tmp[r0 + u32(sx0)];
    let c10 = sk_tmp[r0 + u32(sx1)];
    let c01 = sk_tmp[r1 + u32(sx0)];
    let c11 = sk_tmp[r1 + u32(sx1)];
    let nxt = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);

    let cur = sk_c_cur[idx];
    let aux = sk_aux[idx];
    let contrib = shrink_pair(cur, nxt, aux, params.p0.x, params.p1.xy);
    sk_c_acc[idx] = sk_c_acc[idx] + contrib;
    sk_c_cur[idx] = nxt;
}

// ============================================================================
// Final pass: recombine_pass (overwrites b_oidn in place)
// ============================================================================
@group(0) @binding(1) var<storage, read> rc_aux: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> rc_c_cur: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> rc_c_acc: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> rc_out: array<f32>;

@compute @workgroup_size(16, 16)
fn recombine_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let aux = rc_aux[idx];
    let yp = aux.x;
    let y_target = aux.y;
    let c_clean = rc_c_acc[idx] + rc_c_cur[idx];

    let rp = yp + c_clean.x;
    let bp = yp + c_clean.y;
    let gp = (yp - 0.2627 * rp - 0.0593 * bp) / 0.6780;

    let gamma = params.p1.z;
    let clean_c = max(pow(max(vec3<f32>(rp, gp, bp), vec3<f32>(0.0)), vec3<f32>(gamma)) - vec3<f32>(1e-4), vec3<f32>(0.0));
    let base = idx * 3u;
    let y_out = max(luma_rec2020(clean_c), 1e-6);
    let out_rgb = max(clean_c * (y_target / y_out), vec3<f32>(0.0));

    rc_out[base + 0u] = out_rgb.x;
    rc_out[base + 1u] = out_rgb.y;
    rc_out[base + 2u] = out_rgb.z;
}
