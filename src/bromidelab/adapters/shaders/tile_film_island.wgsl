// Cross-platform WebGPU compute shaders for BromideLab fused tile Island C.
// Uses storage buffers with explicit bilinear/trilinear interpolation so no
// optional GPU features (e.g. float32-filterable) are required on Metal/Vulkan/DX12.

struct ToneParams {
    wb_gains: vec4<f32>,      // xyz = RGB WB/EV gains, w = veil_scale
    tone_coeff: vec4<f32>,    // x = hi_log, y = sh_log, z = wh_log, w = sh_upper
    dehaze_cfg: vec4<f32>,    // x = dehaze_d, y = strength (pos) or mist (neg), z = active_mask bits, w = unused
    tile_dims: vec4<u32>,     // x = out_w, y = out_h, z = in_w, w = in_h
    tile_offsets: vec4<u32>,  // x = trim_x0, y = trim_y0, z = sx0, w = sy0
    frame_dims: vec4<u32>,    // x = full_w, y = full_h, z = veil_w, w = veil_h
};

struct BlurParams {
    dims: vec4<u32>,          // x = w, y = h, z = radius (<= 15), w = unused
    weights: array<vec4<f32>, 4>, // 16 scalar Gaussian weights packed into 4 vec4
};

struct SharpParams {
    cfg0: vec4<f32>,          // x = thr, y = damp_f, z = acuity_scale, w = out_blend
    dims: vec4<u32>,          // x = sw, y = sh, z = tw, w = th
    offsets: vec4<u32>,       // x = cx0, y = cy0, z = unused, w = unused
};

struct OpticsParams {
    tile_dims: vec4<u32>,     // x = tw, y = th, z = x0, w = y0
    frame_dims: vec4<u32>,    // x = full_w, y = full_h, z = bh_w, w = bh_h
};

struct FilmParams {
    mix_r: vec4<f32>,         // xyz = row 0 of mix matrix
    mix_g: vec4<f32>,         // xyz = row 1 of mix matrix
    mix_b: vec4<f32>,         // xyz = row 2 of mix matrix
    dims: vec4<u32>,          // x = tw, y = th, z = has_mix, w = unused
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn smoothstep_clamped(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = max(edge1 - edge0, 1e-6);
    let t = clamp((x - edge0) / denom, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn reflect_index(idx: i32, size: i32) -> u32 {
    // Matches OpenCV cv2.BORDER_REFLECT: fedcba|abcdefgh|hgfedcb
    if (size <= 1) {
        return 0u;
    }
    var i = idx;
    if (i < 0) {
        i = -i - 1;
    } else if (i >= size) {
        i = 2 * size - 1 - i;
    }
    return u32(clamp(i, 0, size - 1));
}

fn sample_bilinear_veil(
    cw: u32,
    ch: u32,
    full_x: f32,
    full_y: f32,
    full_w: u32,
    full_h: u32,
) -> f32 {
    let u = clamp((full_x + 0.5) * (f32(cw) / f32(full_w)) - 0.5, 0.0, f32(cw - 1u));
    let v = clamp((full_y + 0.5) * (f32(ch) / f32(full_h)) - 0.5, 0.0, f32(ch - 1u));
    let x0 = u32(floor(u));
    let y0 = u32(floor(v));
    let x1 = min(x0 + 1u, cw - 1u);
    let y1 = min(y0 + 1u, ch - 1u);
    let fx = u - f32(x0);
    let fy = v - f32(y0);

    let v00 = b_veil[y0 * cw + x0];
    let v10 = b_veil[y0 * cw + x1];
    let v01 = b_veil[y1 * cw + x0];
    let v11 = b_veil[y1 * cw + x1];
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

fn sample_bilinear_tmap(
    cw: u32,
    ch: u32,
    full_x: f32,
    full_y: f32,
    full_w: u32,
    full_h: u32,
) -> f32 {
    let u = clamp((full_x + 0.5) * (f32(cw) / f32(full_w)) - 0.5, 0.0, f32(cw - 1u));
    let v = clamp((full_y + 0.5) * (f32(ch) / f32(full_h)) - 0.5, 0.0, f32(ch - 1u));
    let x0 = u32(floor(u));
    let y0 = u32(floor(v));
    let x1 = min(x0 + 1u, cw - 1u);
    let y1 = min(y0 + 1u, ch - 1u);
    let fx = u - f32(x0);
    let fy = v - f32(y0);

    let v00 = b_tmap[y0 * cw + x0];
    let v10 = b_tmap[y0 * cw + x1];
    let v01 = b_tmap[y1 * cw + x0];
    let v11 = b_tmap[y1 * cw + x1];
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

fn sample_bilinear_bh_delta(
    cw: u32,
    ch: u32,
    full_x: f32,
    full_y: f32,
    full_w: u32,
    full_h: u32,
) -> vec3<f32> {
    let u = clamp((full_x + 0.5) * (f32(cw) / f32(full_w)) - 0.5, 0.0, f32(cw - 1u));
    let v = clamp((full_y + 0.5) * (f32(ch) / f32(full_h)) - 0.5, 0.0, f32(ch - 1u));
    let x0 = u32(floor(u));
    let y0 = u32(floor(v));
    let x1 = min(x0 + 1u, cw - 1u);
    let y1 = min(y0 + 1u, ch - 1u);
    let fx = u - f32(x0);
    let fy = v - f32(y0);

    let i00 = (y0 * cw + x0) * 3u;
    let i10 = (y0 * cw + x1) * 3u;
    let i01 = (y1 * cw + x0) * 3u;
    let i11 = (y1 * cw + x1) * 3u;

    let c00 = vec3<f32>(b_bh_delta[i00], b_bh_delta[i00 + 1u], b_bh_delta[i00 + 2u]);
    let c10 = vec3<f32>(b_bh_delta[i10], b_bh_delta[i10 + 1u], b_bh_delta[i10 + 2u]);
    let c01 = vec3<f32>(b_bh_delta[i01], b_bh_delta[i01 + 1u], b_bh_delta[i01 + 2u]);
    let c11 = vec3<f32>(b_bh_delta[i11], b_bh_delta[i11 + 1u], b_bh_delta[i11 + 2u]);
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

fn kernel_weight(params: BlurParams, tap: u32) -> f32 {
    let vi = tap >> 2u;
    let ci = tap & 3u;
    return params.weights[vi][ci];
}

// ---------------------------------------------------------------------------
// Pass 1: WB/EV + Tone Recovery + Optional Dehaze (+ optional halo trim)
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> u_tone: ToneParams;
@group(0) @binding(1) var<storage, read> b_in_rgb: array<f32>;
@group(0) @binding(2) var<storage, read> b_veil: array<f32>;
@group(0) @binding(3) var<storage, read> b_tmap: array<f32>;
@group(0) @binding(4) var<storage, read_write> b_tone_out: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn tone_dehaze_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_w = u_tone.tile_dims.x;
    let out_h = u_tone.tile_dims.y;
    if (gid.x >= out_w || gid.y >= out_h) {
        return;
    }

    let in_w = u_tone.tile_dims.z;
    let in_x = gid.x + u_tone.tile_offsets.x;
    let in_y = gid.y + u_tone.tile_offsets.y;
    let in_idx = (in_y * in_w + in_x) * 3u;
    var rgb = vec3<f32>(b_in_rgb[in_idx], b_in_rgb[in_idx + 1u], b_in_rgb[in_idx + 2u]);

    // WB / EV linear gains
    rgb = rgb * u_tone.wb_gains.xyz;

    // Bit flags in dehaze_cfg.z: bit 0 = has_hi, bit 1 = has_sh, bit 2 = has_wh, bit 3 = has_dehaze
    let flags = u32(u_tone.dehaze_cfg.z + 0.5);
    if ((flags & 7u) != 0u) {
        let y_lin = 0.2627 * rgb.r + 0.6780 * rgb.g + 0.0593 * rgb.b;
        var scale_log = 0.0;
        if ((flags & 1u) != 0u) {
            scale_log += u_tone.tone_coeff.x * smoothstep_clamped(0.14, 0.90, y_lin);
        }
        if ((flags & 2u) != 0u) {
            let w_sh = 1.0 - smoothstep_clamped(0.008, u_tone.tone_coeff.w, y_lin);
            scale_log += u_tone.tone_coeff.y * w_sh;
        }
        if ((flags & 4u) != 0u) {
            scale_log += u_tone.tone_coeff.z * smoothstep_clamped(0.38, 1.45, y_lin);
        }
        rgb = rgb * exp2(scale_log);
    }

    if ((flags & 8u) != 0u) {
        let d = u_tone.dehaze_cfg.x;
        if (d > 0.0) {
            let full_x = f32(u_tone.tile_offsets.z + in_x);
            let full_y = f32(u_tone.tile_offsets.w + in_y);
            let vw = u_tone.frame_dims.z;
            let vh = u_tone.frame_dims.w;
            let fw = u_tone.frame_dims.x;
            let fh = u_tone.frame_dims.y;
            let vscale = max(0.0, u_tone.wb_gains.w);
            let veil = sample_bilinear_veil(vw, vh, full_x, full_y, fw, fh) * vscale;
            let t_guide = clamp(
                sample_bilinear_tmap(vw, vh, full_x, full_y, fw, fh) * vscale,
                0.0,
                1.0,
            );
            let strength = u_tone.dehaze_cfg.y;
            let airlight = clamp(veil * 0.85, 0.0, 0.45);
            let t_val = max(0.28, 1.0 - strength * t_guide);
            rgb = max(vec3<f32>(0.0), (rgb - vec3<f32>(strength * airlight)) / t_val);
        } else {
            let mist = u_tone.dehaze_cfg.y;
            rgb = rgb * (1.0 - mist * 0.45) + vec3<f32>(mist * 0.25);
        }
    }

    b_tone_out[gid.y * out_w + gid.x] = vec4<f32>(rgb, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 2: Capture Sharpening (exact 4-iter damped RL + micro-acutance)
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> u_sharp_i: SharpParams;
@group(0) @binding(1) var<storage, read> b_sh_rgb_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> b_sh_y: array<f32>;
@group(0) @binding(3) var<storage, read_write> b_sh_guide: array<f32>;
@group(0) @binding(4) var<storage, read_write> b_sh_est_init: array<f32>;

@compute @workgroup_size(16, 16)
fn sharp_init_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sw = u_sharp_i.dims.x;
    let sh = u_sharp_i.dims.y;
    if (gid.x >= sw || gid.y >= sh) {
        return;
    }
    let idx = gid.y * sw + gid.x;
    var rgb = b_sh_rgb_in[idx].xyz;
    // Match CPU nan_to_num(nan=0.0, posinf=64.0, neginf=0.0)
    if (rgb.r != rgb.r) { rgb.r = 0.0; }
    if (rgb.g != rgb.g) { rgb.g = 0.0; }
    if (rgb.b != rgb.b) { rgb.b = 0.0; }
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(64.0));
    let y_lin = max(0.2627 * rgb.r + 0.6780 * rgb.g + 0.0593 * rgb.b, 1e-5);
    b_sh_y[idx] = y_lin;
    b_sh_est_init[idx] = y_lin;
    b_sh_guide[idx] = sqrt(y_lin + 0.0018);
}

@group(0) @binding(0) var<uniform> u_blur: BlurParams;
@group(0) @binding(1) var<storage, read> b_blur_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> b_blur_out: array<f32>;

var<workgroup> wg_h_tile: array<f32, 160>;
var<workgroup> wg_v_tile: array<f32, 736>;
// Shared SRAM for single-dispatch separable 2D blur with r <= 4 (24x24 = 576, 24x16 = 384 -> 3.8 KB total).
var<workgroup> wg_2d_src: array<f32, 576>;
var<workgroup> wg_2d_tmp: array<f32, 384>;

@compute @workgroup_size(16, 16)
fn sep_blur_2d_r4_pass(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = u_blur.dims.x;
    let h = u_blur.dims.y;
    let r = i32(u_blur.dims.z);
    let wi = i32(w);
    let hi = i32(h);
    let side = 16 + 2 * r;
    let base_x = i32(wid.x) * 16;
    let base_y = i32(wid.y) * 16;
    let tid = i32(lid.y * 16u + lid.x);
    let total = side * side;
    for (var i = tid; i < total; i = i + 256) {
        let ry = i / side;
        let rx = i - ry * side;
        let gx = reflect_index(base_x + rx - r, wi);
        let gy = reflect_index(base_y + ry - r, hi);
        wg_2d_src[u32(i)] = b_blur_in[gy * w + gx];
    }
    workgroupBarrier();

    // Horizontal pass into wg_2d_tmp (side rows x 16 cols)
    let w0 = kernel_weight(u_blur, 0u);
    let cx = i32(lid.x) + r;
    for (var ry = i32(lid.y); ry < side; ry = ry + 16) {
        let row_off = ry * side;
        var acc = wg_2d_src[u32(row_off + cx)] * w0;
        for (var k = 1; k <= r; k = k + 1) {
            let wt = kernel_weight(u_blur, u32(k));
            acc += (wg_2d_src[u32(row_off + cx - k)] + wg_2d_src[u32(row_off + cx + k)]) * wt;
        }
        wg_2d_tmp[u32(ry * 16 + i32(lid.x))] = acc;
    }
    workgroupBarrier();

    let gx = base_x + i32(lid.x);
    let gy = base_y + i32(lid.y);
    if (gx >= wi || gy >= hi) {
        return;
    }
    let cy = i32(lid.y) + r;
    var v_acc = wg_2d_tmp[u32(cy * 16 + i32(lid.x))] * w0;
    for (var k = 1; k <= r; k = k + 1) {
        let wt = kernel_weight(u_blur, u32(k));
        v_acc += (wg_2d_tmp[u32((cy - k) * 16 + i32(lid.x))] + wg_2d_tmp[u32((cy + k) * 16 + i32(lid.x))]) * wt;
    }
    b_blur_out[u32(gy) * w + u32(gx)] = v_acc;
}

@compute @workgroup_size(16, 16)
fn rl_2d_ratio_pass(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = u_rlvr.dims.x;
    let h = u_rlvr.dims.y;
    let r = i32(u_rlvr.dims.z);
    let wi = i32(w);
    let hi = i32(h);
    let side = 16 + 2 * r;
    let base_x = i32(wid.x) * 16;
    let base_y = i32(wid.y) * 16;
    let tid = i32(lid.y * 16u + lid.x);
    let total = side * side;
    for (var i = tid; i < total; i = i + 256) {
        let ry = i / side;
        let rx = i - ry * side;
        let gx = reflect_index(base_x + rx - r, wi);
        let gy = reflect_index(base_y + ry - r, hi);
        wg_2d_src[u32(i)] = b_rlvr_tmp[gy * w + gx];
    }
    workgroupBarrier();

    let w0 = kernel_weight(u_rlvr, 0u);
    let cx = i32(lid.x) + r;
    for (var ry = i32(lid.y); ry < side; ry = ry + 16) {
        let row_off = ry * side;
        var acc = wg_2d_src[u32(row_off + cx)] * w0;
        for (var k = 1; k <= r; k = k + 1) {
            let wt = kernel_weight(u_rlvr, u32(k));
            acc += (wg_2d_src[u32(row_off + cx - k)] + wg_2d_src[u32(row_off + cx + k)]) * wt;
        }
        wg_2d_tmp[u32(ry * 16 + i32(lid.x))] = acc;
    }
    workgroupBarrier();

    let gx = base_x + i32(lid.x);
    let gy = base_y + i32(lid.y);
    if (gx >= wi || gy >= hi) {
        return;
    }
    let cy = i32(lid.y) + r;
    var conv = wg_2d_tmp[u32(cy * 16 + i32(lid.x))] * w0;
    for (var k = 1; k <= r; k = k + 1) {
        let wt = kernel_weight(u_rlvr, u32(k));
        conv += (wg_2d_tmp[u32((cy - k) * 16 + i32(lid.x))] + wg_2d_tmp[u32((cy + k) * 16 + i32(lid.x))]) * wt;
    }
    let idx = u32(gy) * w + u32(gx);
    b_rlvr_rel[idx] = b_rlvr_y[idx] / max(conv, u_rlvr_sp.cfg0.y);
}

@compute @workgroup_size(16, 16)
fn rl_2d_update_pass(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = u_rlvu.dims.x;
    let h = u_rlvu.dims.y;
    let r = i32(u_rlvu.dims.z);
    let wi = i32(w);
    let hi = i32(h);
    let side = 16 + 2 * r;
    let base_x = i32(wid.x) * 16;
    let base_y = i32(wid.y) * 16;
    let tid = i32(lid.y * 16u + lid.x);
    let total = side * side;
    for (var i = tid; i < total; i = i + 256) {
        let ry = i / side;
        let rx = i - ry * side;
        let gx = reflect_index(base_x + rx - r, wi);
        let gy = reflect_index(base_y + ry - r, hi);
        wg_2d_src[u32(i)] = b_rlvu_tmp[gy * w + gx];
    }
    workgroupBarrier();

    let w0 = kernel_weight(u_rlvu, 0u);
    let cx = i32(lid.x) + r;
    for (var ry = i32(lid.y); ry < side; ry = ry + 16) {
        let row_off = ry * side;
        var acc = wg_2d_src[u32(row_off + cx)] * w0;
        for (var k = 1; k <= r; k = k + 1) {
            let wt = kernel_weight(u_rlvu, u32(k));
            acc += (wg_2d_src[u32(row_off + cx - k)] + wg_2d_src[u32(row_off + cx + k)]) * wt;
        }
        wg_2d_tmp[u32(ry * 16 + i32(lid.x))] = acc;
    }
    workgroupBarrier();

    let gx = base_x + i32(lid.x);
    let gy = base_y + i32(lid.y);
    if (gx >= wi || gy >= hi) {
        return;
    }
    let cy = i32(lid.y) + r;
    var err_val = wg_2d_tmp[u32(cy * 16 + i32(lid.x))] * w0;
    for (var k = 1; k <= r; k = k + 1) {
        let wt = kernel_weight(u_rlvu, u32(k));
        err_val += (wg_2d_tmp[u32((cy - k) * 16 + i32(lid.x))] + wg_2d_tmp[u32((cy + k) * 16 + i32(lid.x))]) * wt;
    }
    let idx = u32(gy) * w + u32(gx);
    let err = clamp(err_val, 0.86, 1.16);
    let factor = 1.0 + b_rlvu_mask[idx] * (err - 1.0);
    b_rlvu_est[idx] = max(b_rlvu_est[idx] * factor, 1e-5);
}

@compute @workgroup_size(128, 1)
fn sep_blur_h_pass(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = u_blur.dims.x;
    let h = u_blur.dims.y;
    let r = i32(u_blur.dims.z);
    let wi = i32(w);
    let y = wid.y;
    let row = y * w;
    let base_x = i32(wid.x) * 128;
    let lx = i32(lid.x);
    let valid_row = y < h;

    // Load 128 + 2*r floats coalesced into workgroup SRAM (max r=15 -> 158 <= 160).
    let tile_w = 128 + 2 * r;
    if (valid_row) {
        let sx = reflect_index(base_x + lx - r, wi);
        wg_h_tile[lid.x] = b_blur_in[row + sx];
        if (lx + 128 < tile_w) {
            let sx2 = reflect_index(base_x + lx + 128 - r, wi);
            wg_h_tile[lid.x + 128u] = b_blur_in[row + sx2];
        }
    }
    workgroupBarrier();

    let gx = u32(base_x + lx);
    if (!valid_row || gx >= w) {
        return;
    }
    let center = lx + r;
    var acc = wg_h_tile[u32(center)] * kernel_weight(u_blur, 0u);
    for (var k = 1; k <= r; k = k + 1) {
        let wt = kernel_weight(u_blur, u32(k));
        acc += (wg_h_tile[u32(center - k)] + wg_h_tile[u32(center + k)]) * wt;
    }
    b_blur_out[row + gx] = acc;
}

@compute @workgroup_size(16, 16)
fn sep_blur_v_pass(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = u_blur.dims.x;
    let h = u_blur.dims.y;
    let r = i32(u_blur.dims.z);
    let wi = i32(w);
    let hi = i32(h);
    let base_x = i32(wid.x) * 16;
    let base_y = i32(wid.y) * 16;
    let gx = base_x + i32(lid.x);
    let sx = u32(clamp(gx, 0, max(0, wi - 1)));
    let tile_h = 16 + 2 * r;
    for (var ry = i32(lid.y); ry < tile_h; ry = ry + 16) {
        let sy = reflect_index(base_y + ry - r, hi);
        wg_v_tile[u32(ry) * 16u + lid.x] = b_blur_in[sy * w + sx];
    }
    workgroupBarrier();

    let gy = base_y + i32(lid.y);
    if (gx >= wi || gy >= hi) {
        return;
    }
    let cy = i32(lid.y) + r;
    var acc = wg_v_tile[u32(cy) * 16u + lid.x] * kernel_weight(u_blur, 0u);
    for (var k = 1; k <= r; k = k + 1) {
        let wt = kernel_weight(u_blur, u32(k));
        let top = wg_v_tile[u32(cy - k) * 16u + lid.x];
        let bot = wg_v_tile[u32(cy + k) * 16u + lid.x];
        acc += (top + bot) * wt;
    }
    b_blur_out[u32(gy) * w + u32(gx)] = acc;
}

@group(0) @binding(0) var<uniform> u_sharp_m: SharpParams;
@group(0) @binding(1) var<storage, read> b_m_b1: array<f32>;
@group(0) @binding(2) var<storage, read> b_m_b2: array<f32>;
@group(0) @binding(3) var<storage, read_write> b_m_out: array<f32>;

@compute @workgroup_size(16, 16)
fn sharp_mask_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sw = u_sharp_m.dims.x;
    let sh = u_sharp_m.dims.y;
    if (gid.x >= sw || gid.y >= sh) {
        return;
    }
    let idx = gid.y * sw + gid.x;
    let s = abs(b_m_b1[idx] - b_m_b2[idx]);
    let thr = u_sharp_m.cfg0.x;
    b_m_out[idx] = clamp((s - thr) / (thr * 1.5), 0.0, 1.0);
}

@group(0) @binding(0) var<uniform> u_sharp_r: SharpParams;
@group(0) @binding(1) var<storage, read> b_r_y: array<f32>;
@group(0) @binding(2) var<storage, read> b_r_conv: array<f32>;
@group(0) @binding(3) var<storage, read_write> b_r_rel: array<f32>;

@compute @workgroup_size(16, 16)
fn rl_ratio_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sw = u_sharp_r.dims.x;
    let sh = u_sharp_r.dims.y;
    if (gid.x >= sw || gid.y >= sh) {
        return;
    }
    let idx = gid.y * sw + gid.x;
    b_r_rel[idx] = b_r_y[idx] / max(b_r_conv[idx], u_sharp_r.cfg0.y);
}

@group(0) @binding(0) var<uniform> u_sharp_u: SharpParams;
@group(0) @binding(1) var<storage, read> b_u_err: array<f32>;
@group(0) @binding(2) var<storage, read> b_u_mask: array<f32>;
@group(0) @binding(3) var<storage, read_write> b_u_est: array<f32>;

@compute @workgroup_size(16, 16)
fn rl_update_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sw = u_sharp_u.dims.x;
    let sh = u_sharp_u.dims.y;
    if (gid.x >= sw || gid.y >= sh) {
        return;
    }
    let idx = gid.y * sw + gid.x;
    let err = clamp(b_u_err[idx], 0.86, 1.16);
    let factor = 1.0 + b_u_mask[idx] * (err - 1.0);
    b_u_est[idx] = max(b_u_est[idx] * factor, 1e-5);
}

@group(0) @binding(0) var<uniform> u_rlvr: BlurParams;
@group(0) @binding(1) var<storage, read> b_rlvr_tmp: array<f32>;
@group(0) @binding(2) var<storage, read> b_rlvr_y: array<f32>;
@group(0) @binding(3) var<storage, read_write> b_rlvr_rel: array<f32>;
@group(0) @binding(4) var<uniform> u_rlvr_sp: SharpParams;

@compute @workgroup_size(16, 16)
fn rl_v_ratio_pass(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = u_rlvr.dims.x;
    let h = u_rlvr.dims.y;
    let r = i32(u_rlvr.dims.z);
    let wi = i32(w);
    let hi = i32(h);
    let base_x = i32(wid.x) * 16;
    let base_y = i32(wid.y) * 16;
    let gx = base_x + i32(lid.x);
    let sx = u32(clamp(gx, 0, max(0, wi - 1)));
    let tile_h = 16 + 2 * r;
    for (var ry = i32(lid.y); ry < tile_h; ry = ry + 16) {
        let sy = reflect_index(base_y + ry - r, hi);
        wg_v_tile[u32(ry) * 16u + lid.x] = b_rlvr_tmp[sy * w + sx];
    }
    workgroupBarrier();

    let gy = base_y + i32(lid.y);
    if (gx >= wi || gy >= hi) {
        return;
    }
    let cy = i32(lid.y) + r;
    var conv = wg_v_tile[u32(cy) * 16u + lid.x] * kernel_weight(u_rlvr, 0u);
    for (var k = 1; k <= r; k = k + 1) {
        let wt = kernel_weight(u_rlvr, u32(k));
        conv += (wg_v_tile[u32(cy - k) * 16u + lid.x] + wg_v_tile[u32(cy + k) * 16u + lid.x]) * wt;
    }
    let idx = u32(gy) * w + u32(gx);
    b_rlvr_rel[idx] = b_rlvr_y[idx] / max(conv, u_rlvr_sp.cfg0.y);
}

@group(0) @binding(0) var<uniform> u_rlvu: BlurParams;
@group(0) @binding(1) var<storage, read> b_rlvu_tmp: array<f32>;
@group(0) @binding(2) var<storage, read> b_rlvu_mask: array<f32>;
@group(0) @binding(3) var<storage, read_write> b_rlvu_est: array<f32>;

@compute @workgroup_size(16, 16)
fn rl_v_update_pass(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = u_rlvu.dims.x;
    let h = u_rlvu.dims.y;
    let r = i32(u_rlvu.dims.z);
    let wi = i32(w);
    let hi = i32(h);
    let base_x = i32(wid.x) * 16;
    let base_y = i32(wid.y) * 16;
    let gx = base_x + i32(lid.x);
    let sx = u32(clamp(gx, 0, max(0, wi - 1)));
    let tile_h = 16 + 2 * r;
    for (var ry = i32(lid.y); ry < tile_h; ry = ry + 16) {
        let sy = reflect_index(base_y + ry - r, hi);
        wg_v_tile[u32(ry) * 16u + lid.x] = b_rlvu_tmp[sy * w + sx];
    }
    workgroupBarrier();

    let gy = base_y + i32(lid.y);
    if (gx >= wi || gy >= hi) {
        return;
    }
    let cy = i32(lid.y) + r;
    var err_val = wg_v_tile[u32(cy) * 16u + lid.x] * kernel_weight(u_rlvu, 0u);
    for (var k = 1; k <= r; k = k + 1) {
        let wt = kernel_weight(u_rlvu, u32(k));
        err_val += (wg_v_tile[u32(cy - k) * 16u + lid.x] + wg_v_tile[u32(cy + k) * 16u + lid.x]) * wt;
    }
    let idx = u32(gy) * w + u32(gx);
    let err = clamp(err_val, 0.86, 1.16);
    let factor = 1.0 + b_rlvu_mask[idx] * (err - 1.0);
    b_rlvu_est[idx] = max(b_rlvu_est[idx] * factor, 1e-5);
}

@group(0) @binding(0) var<uniform> u_sharp_s: SharpParams;
@group(0) @binding(1) var<storage, read> b_s_est: array<f32>;
@group(0) @binding(2) var<storage, read_write> b_s_estg: array<f32>;

@compute @workgroup_size(16, 16)
fn sharp_est_sqrt_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sw = u_sharp_s.dims.x;
    let sh = u_sharp_s.dims.y;
    if (gid.x >= sw || gid.y >= sh) {
        return;
    }
    let idx = gid.y * sw + gid.x;
    b_s_estg[idx] = sqrt(b_s_est[idx] + 0.0018);
}

@group(0) @binding(0) var<uniform> u_sharp_f: SharpParams;
@group(0) @binding(1) var<storage, read> b_f_rgb_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b_f_y: array<f32>;
@group(0) @binding(3) var<storage, read> b_f_mask: array<f32>;
@group(0) @binding(4) var<storage, read> b_f_estg: array<f32>;
@group(0) @binding(5) var<storage, read> b_f_estg_blur: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_f_out: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn sharp_finish_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u_sharp_f.dims.z;
    let th = u_sharp_f.dims.w;
    if (gid.x >= tw || gid.y >= th) {
        return;
    }
    let sw = u_sharp_f.dims.x;
    let sx = gid.x + u_sharp_f.offsets.x;
    let sy = gid.y + u_sharp_f.offsets.y;
    let sidx = sy * sw + sx;

    let y_lin = b_f_y[sidx];
    let mask = b_f_mask[sidx];
    let est_g = b_f_estg[sidx];
    let fine = est_g - b_f_estg_blur[sidx];
    let acuity = clamp(fine * mask * u_sharp_f.cfg0.z, -0.07, 0.065);
    let eg_a = est_g + acuity;
    let y_acuity = max(eg_a * eg_a - 0.0018, 1e-5);
    let y_out = y_lin + u_sharp_f.cfg0.w * mask * (y_acuity - y_lin);
    let y_final = clamp(y_out, y_lin * 0.55, y_lin * 1.55);
    let dy = y_final - y_lin;

    var rgb = b_f_rgb_in[sidx].xyz;
    if (rgb.r != rgb.r) { rgb.r = 0.0; }
    if (rgb.g != rgb.g) { rgb.g = 0.0; }
    if (rgb.b != rgb.b) { rgb.b = 0.0; }
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(64.0));
    b_f_out[gid.y * tw + gid.x] = vec4<f32>(max(rgb + vec3<f32>(dy), vec3<f32>(0.0)), 1.0);
}

// ---------------------------------------------------------------------------
// Pass 3: Apply coarse Bloom/Halation delta onto lin_core -> post_optics
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> u_opt: OpticsParams;
@group(0) @binding(1) var<storage, read> b_opt_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b_bh_delta: array<f32>;
@group(0) @binding(3) var<storage, read_write> b_opt_out: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn optics_apply_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u_opt.tile_dims.x;
    let th = u_opt.tile_dims.y;
    if (gid.x >= tw || gid.y >= th) {
        return;
    }
    let idx = gid.y * tw + gid.x;
    let base = b_opt_in[idx].xyz;
    let full_x = f32(u_opt.tile_dims.z + gid.x);
    let full_y = f32(u_opt.tile_dims.w + gid.y);
    let delta = sample_bilinear_bh_delta(
        u_opt.frame_dims.z,
        u_opt.frame_dims.w,
        full_x,
        full_y,
        u_opt.frame_dims.x,
        u_opt.frame_dims.y,
    );
    b_opt_out[idx] = vec4<f32>(max(base + delta, vec3<f32>(0.0)), 1.0);
}

// ---------------------------------------------------------------------------
// Pass 4: Rec.2020 -> sRGB (+ mix) -> 1D sqrt-shaper -> 17^3 3D LUT -> RGBA8
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> u_film: FilmParams;
@group(0) @binding(1) var<storage, read> b_film_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b_lut1d: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b_lut3d: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> b_out_rgba: array<u32>;

fn lut1d_sample(x: f32, ch: u32) -> f32 {
    let pos = clamp(x, 0.0, 32.0);
    let u = sqrt(pos / (pos + 0.5));
    let fi = u * 4095.0;
    let i0 = min(u32(floor(fi)), 4095u);
    let i1 = min(i0 + 1u, 4095u);
    let frac = fi - f32(i0);
    return mix(b_lut1d[i0][ch], b_lut1d[i1][ch], frac);
}

fn lut3d_idx(r: u32, g: u32, b: u32) -> u32 {
    // Matches Pillow Color3DLUT ordering: B-major, G-mid, R-inner.
    return (b * 17u + g) * 17u + r;
}

fn lut3d_sample(rgb: vec3<f32>) -> vec3<f32> {
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 16.0;
    let i0 = min(vec3<u32>(floor(c)), vec3<u32>(15u));
    let i1 = i0 + vec3<u32>(1u);
    let f = c - vec3<f32>(i0);

    let c000 = b_lut3d[lut3d_idx(i0.r, i0.g, i0.b)].xyz;
    let c100 = b_lut3d[lut3d_idx(i1.r, i0.g, i0.b)].xyz;
    let c010 = b_lut3d[lut3d_idx(i0.r, i1.g, i0.b)].xyz;
    let c110 = b_lut3d[lut3d_idx(i1.r, i1.g, i0.b)].xyz;
    let c001 = b_lut3d[lut3d_idx(i0.r, i0.g, i1.b)].xyz;
    let c101 = b_lut3d[lut3d_idx(i1.r, i0.g, i1.b)].xyz;
    let c011 = b_lut3d[lut3d_idx(i0.r, i1.g, i1.b)].xyz;
    let c111 = b_lut3d[lut3d_idx(i1.r, i1.g, i1.b)].xyz;

    let c00 = mix(c000, c100, f.r);
    let c10 = mix(c010, c110, f.r);
    let c01 = mix(c001, c101, f.r);
    let c11 = mix(c011, c111, f.r);
    let c0 = mix(c00, c10, f.g);
    let c1 = mix(c01, c11, f.g);
    return mix(c0, c1, f.b);
}

@compute @workgroup_size(16, 16)
fn film_lut_pack_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u_film.dims.x;
    let th = u_film.dims.y;
    if (gid.x >= tw || gid.y >= th) {
        return;
    }
    let idx = gid.y * tw + gid.x;
    var rec = b_film_in[idx].xyz;
    if (rec.r != rec.r) { rec.r = 0.0; }
    if (rec.g != rec.g) { rec.g = 0.0; }
    if (rec.b != rec.b) { rec.b = 0.0; }
    rec = clamp(rec, vec3<f32>(-64.0), vec3<f32>(64.0));

    // Exact _REC2020_TO_SRGB conversion
    var srgb = vec3<f32>(
        dot(vec3<f32>( 1.6604910, -0.5876411, -0.0728499), rec),
        dot(vec3<f32>(-0.1245505,  1.1328999, -0.0083494), rec),
        dot(vec3<f32>(-0.0181508, -0.1005789,  1.1187297), rec),
    );

    // Out-of-gamut luma-preserving soft clip
    let neg = min(srgb.r, min(srgb.g, srgb.b));
    if (neg < 0.0) {
        let luma_pos = max(0.2126 * srgb.r + 0.7152 * srgb.g + 0.0722 * srgb.b, 0.0);
        let denom = max(luma_pos - neg, 1e-6);
        let t = clamp(luma_pos / denom, 0.0, 1.0);
        srgb = vec3<f32>(luma_pos) + t * (srgb - vec3<f32>(luma_pos));
    }
    srgb = max(srgb, vec3<f32>(0.0));

    // Optional stock coupler cross-routing mix (e.g. LomoChrome Purple)
    if (u_film.dims.z != 0u) {
        srgb = vec3<f32>(
            dot(u_film.mix_r.xyz, srgb),
            dot(u_film.mix_g.xyz, srgb),
            dot(u_film.mix_b.xyz, srgb),
        );
        srgb = max(srgb, vec3<f32>(0.0));
    }

    // Fused 1D sqrt-shaper + 17^3 3D LUT
    let toned = clamp(
        vec3<f32>(
            lut1d_sample(srgb.r, 0u),
            lut1d_sample(srgb.g, 1u),
            lut1d_sample(srgb.b, 2u),
        ),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let graded = lut3d_sample(toned);

    // Quantize & pack BGRA8 (direct zero-copy input to OpenCV JPEG encoder)
    let rgb8 = vec3<u32>(clamp(graded * 255.0 + 0.5, vec3<f32>(0.0), vec3<f32>(255.0)));
    b_out_rgba[idx] = rgb8.b | (rgb8.g << 8u) | (rgb8.r << 16u) | 0xFF000000u;
}
