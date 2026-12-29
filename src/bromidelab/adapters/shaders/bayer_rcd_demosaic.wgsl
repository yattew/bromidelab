// Clean-room WebGPU compute shaders for Ratio Corrected Demosaicing (RCD)
// of 2x2 Bayer RAW sensor data into scene-linear Rec.2020 at Orientation=1.
//
// Implemented purely from the published mathematical formulation of Ratio
// Corrected Demosaicing (Luis Sanz Rodriguez). Uses storage buffers only with
// zero optional WebGPU features (no float32-filterable). Never passes storage
// buffer pointers as helper parameters (Naga restriction).

struct DemosaicParams {
    // x = tile_w, y = tile_h, z = out_w, w = out_h
    dims: vec4<u32>,
    // x = flip (LibRaw sizes.flip: 0,1,2,3,4,5,6,7), y = raw_u32_count
    // z = raw_pixels_even (1 if packed uint16-in-u32), w = flags_mask
    //   bit 0 (1u):  hotpixel filter
    //   bit 1 (2u):  G1/G2 green equilibration
    //   bit 2 (4u):  PDAF row-band suppression
    //   bit 3 (8u):  partial highlight clipping recovery
    //   bit 4 (16u): purple fringing / defringe suppression
    //   bit 5 (32u): radial lateral CA warp
    cfg: vec4<u32>,
    // 2x2 Bayer phase color codes: 0=R, 1=G, 2=B for (0,0), (1,0), (0,1), (1,1)
    cfa_pattern: vec4<u32>,
    // x = full_w, y = full_h, z = tile_x0, w = tile_y0
    tile_info: vec4<u32>,
    // x = copy_x0, y = copy_y0, z = copy_x1, w = copy_y1
    copy_rect: vec4<u32>,
    // Per 2x2 phase black level, inverse range (1 / (white - black)), normalized WB gain
    black_level: vec4<f32>,
    inv_range: vec4<f32>,
    wb_scale: vec4<f32>,
    // Per-phase saturation level in raw ADU units and pre-WB normalized units
    sat_raw: vec4<f32>,
    sat_norm: vec4<f32>,
    // x = hotpixel_rel_thresh, y = hotpixel_abs_thresh, z = green_eq_thresh, w = pdaf_strength
    isp_params: vec4<f32>,
    // x = ca_r_k, y = ca_b_k, z = defringe_strength, w = defringe_edge_thresh
    ca_params: vec4<f32>,
    // Exact 3x3 Camera RGB -> linear Rec.2020 matrix pre-multiplied by SCENE_LINEAR_SCALE;
    // mat_r.w holds scene_linear_scale upper clip matching LibRaw 16-bit Clip.
    mat_r: vec4<f32>,
    mat_g: vec4<f32>,
    mat_b: vec4<f32>,
};

const EPS: f32 = 1e-4;
const EPS_SQ: f32 = 1e-9;

@group(0) @binding(0) var<uniform> params: DemosaicParams;
@group(0) @binding(1) var<storage, read> b_raw_u32: array<u32>;
@group(0) @binding(2) var<storage, read_write> b_cfa: array<f32>;
@group(0) @binding(3) var<storage, read_write> b_vh: array<f32>;
@group(0) @binding(4) var<storage, read_write> b_green: array<f32>;
@group(0) @binding(5) var<storage, read_write> b_red: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_blue: array<f32>;
@group(0) @binding(7) var<storage, read_write> b_out_rgb: array<f32>;
@group(0) @binding(8) var<storage, read_write> b_flags: array<atomic<u32>>;

// Parity-preserving reflection helpers (2*(dim-1) is always even, so Bayer
// phase is preserved even on odd widths/heights; safe for dim >= 8, offset <= 4).
fn clamp_x(x: i32, w: u32) -> u32 {
    var rx = x;
    let max_x = i32(w) - 1;
    if (rx < 0) {
        rx = -rx;
    } else if (rx > max_x) {
        rx = 2 * max_x - rx;
    }
    return u32(clamp(rx, 0, max_x));
}

fn clamp_y(y: i32, h: u32) -> u32 {
    var ry = y;
    let max_y = i32(h) - 1;
    if (ry < 0) {
        ry = -ry;
    } else if (ry > max_y) {
        ry = 2 * max_y - ry;
    }
    return u32(clamp(ry, 0, max_y));
}

fn cfa_phase(x: u32, y: u32) -> u32 {
    return ((y & 1u) << 1u) | (x & 1u);
}

fn cfa_color(phase: u32) -> u32 {
    switch (phase) {
        case 0u: { return params.cfa_pattern.x; }
        case 1u: { return params.cfa_pattern.y; }
        case 2u: { return params.cfa_pattern.z; }
        default: { return params.cfa_pattern.w; }
    }
}

fn phase_f32(v: vec4<f32>, phase: u32) -> f32 {
    switch (phase) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn read_raw_u16(idx: u32) -> f32 {
    if (params.cfg.z == 1u) {
        let word = b_raw_u32[idx >> 1u];
        let shift = (idx & 1u) * 16u;
        return f32((word >> shift) & 0xffffu);
    }
    return f32(b_raw_u32[idx]);
}

fn is_raw_saturated(x: u32, y: u32) -> bool {
    let raw_val = read_raw_u16(y * params.dims.x + x);
    return raw_val >= phase_f32(params.sat_raw, cfa_phase(x, y));
}

// ---------------------------------------------------------------------------
// Pass 1: Subtract per-phase black level, normalize by (white - black), apply
// camera WB multipliers, and clip highlights to [0, 1] (matches LibRaw Clip).
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn norm_wb_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let raw_val = read_raw_u16(idx);
    let ph = cfa_phase(gid.x, gid.y);
    let bl = phase_f32(params.black_level, ph);
    let ir = phase_f32(params.inv_range, ph);
    let wb = phase_f32(params.wb_scale, ph);
    let norm = (raw_val - bl) * ir * wb;
    b_cfa[idx] = clamp(norm, -0.05, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 2: Compute directional horizontal vs vertical discrimination map
// `b_vh` in [0, 1] (0 -> prefer vertical, 1 -> prefer horizontal).
// Combines cross-channel odd-offset gradients with same-channel second
// derivatives across adjacent rows/columns for zipper-free edge locking.
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn rcd_vh_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let ry0 = clamp_y(yi, h);
    let ryu = clamp_y(yi - 1, h);
    let ryd = clamp_y(yi + 1, h);
    let ryu2 = clamp_y(yi - 2, h);
    let ryd2 = clamp_y(yi + 2, h);
    let ryu3 = clamp_y(yi - 3, h);
    let ryd3 = clamp_y(yi + 3, h);

    let y0 = ry0 * w;
    let yu = ryu * w;
    let yd = ryd * w;
    let yu2 = ryu2 * w;
    let yd2 = ryd2 * w;
    let yu3 = ryu3 * w;
    let yd3 = ryd3 * w;

    let x0 = clamp_x(xi, w);
    let xl = clamp_x(xi - 1, w);
    let xr = clamp_x(xi + 1, w);
    let xl2 = clamp_x(xi - 2, w);
    let xr2 = clamp_x(xi + 2, w);
    let xl3 = clamp_x(xi - 3, w);
    let xr3 = clamp_x(xi + 3, w);

    let m0 = b_cfa[y0 + x0];
    let c_l = b_cfa[y0 + xl];
    let c_r = b_cfa[y0 + xr];
    let c_l2 = b_cfa[y0 + xl2];
    let c_r2 = b_cfa[y0 + xr2];
    let c_l3 = b_cfa[y0 + xl3];
    let c_r3 = b_cfa[y0 + xr3];

    let c_u = b_cfa[yu + x0];
    let c_d = b_cfa[yd + x0];
    let c_u2 = b_cfa[yu2 + x0];
    let c_d2 = b_cfa[yd2 + x0];
    let c_u3 = b_cfa[yu3 + x0];
    let c_d3 = b_cfa[yd3 + x0];

    let c_ul = b_cfa[yu + xl];
    let c_ur = b_cfa[yu + xr];
    let c_dl = b_cfa[yd + xl];
    let c_dr = b_cfa[yd + xr];

    // Horizontal directional variation (center row + adjacent rows)
    let hc = c_l - c_r;
    let h2c = 2.0 * m0 - c_l2 - c_r2;
    let h3l = c_l - c_l3;
    let h3r = c_r - c_r3;
    let hu = c_ul - c_ur;
    let hd = c_dl - c_dr;
    let h2u = 2.0 * c_u - b_cfa[yu + xl2] - b_cfa[yu + xr2];
    let h2d = 2.0 * c_d - b_cfa[yd + xl2] - b_cfa[yd + xr2];
    let h_grad = hc * hc + h2c * h2c
        + 0.25 * (h3l * h3l + h3r * h3r)
        + 0.5 * (hu * hu + hd * hd + h2u * h2u + h2d * h2d);

    // Vertical directional variation (center col + adjacent cols)
    let vc = c_u - c_d;
    let v2c = 2.0 * m0 - c_u2 - c_d2;
    let v3u = c_u - c_u3;
    let v3d = c_d - c_d3;
    let vl = c_ul - c_dl;
    let vr = c_ur - c_dr;
    let v2l = 2.0 * c_l - b_cfa[yu2 + xl] - b_cfa[yd2 + xl];
    let v2r = 2.0 * c_r - b_cfa[yu2 + xr] - b_cfa[yd2 + xr];
    let v_grad = vc * vc + v2c * v2c
        + 0.25 * (v3u * v3u + v3d * v3d)
        + 0.5 * (vl * vl + vr * vr + v2l * v2l + v2r * v2r);

    // Smoothly normalized directional weight: high when vertical gradient dominates
    let wh = v_grad + EPS_SQ;
    let wv = h_grad + EPS_SQ;
    b_vh[y0 + x0] = clamp(wh / (wh + wv), 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 3: Ratio-corrected Green channel interpolation at R and B sites.
// Estimates directional color ratios (C/G) along N, S, E, W, weights opposing
// estimates by inverse squared directional gradients, and blends V vs H using
// a 3x3 smoothed `b_vh` weight.
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn rcd_green_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let ph = cfa_phase(gid.x, gid.y);
    let color = cfa_color(ph);
    let m0 = b_cfa[idx];
    if (color == 1u) {
        b_green[idx] = m0;
        return;
    }

    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let ry0 = clamp_y(yi, h);
    let ryu = clamp_y(yi - 1, h);
    let ryd = clamp_y(yi + 1, h);
    let ryu2 = clamp_y(yi - 2, h);
    let ryd2 = clamp_y(yi + 2, h);
    let ryu3 = clamp_y(yi - 3, h);
    let ryd3 = clamp_y(yi + 3, h);

    let y0 = ry0 * w;
    let yu = ryu * w;
    let yd = ryd * w;
    let yu2 = ryu2 * w;
    let yd2 = ryd2 * w;
    let yu3 = ryu3 * w;
    let yd3 = ryd3 * w;

    let x0 = clamp_x(xi, w);
    let xl = clamp_x(xi - 1, w);
    let xr = clamp_x(xi + 1, w);
    let xl2 = clamp_x(xi - 2, w);
    let xr2 = clamp_x(xi + 2, w);
    let xl3 = clamp_x(xi - 3, w);
    let xr3 = clamp_x(xi + 3, w);

    let g_n = b_cfa[yu + x0];
    let g_s = b_cfa[yd + x0];
    let g_w = b_cfa[y0 + xl];
    let g_e = b_cfa[y0 + xr];

    let c_n2 = b_cfa[yu2 + x0];
    let c_s2 = b_cfa[yd2 + x0];
    let c_w2 = b_cfa[y0 + xl2];
    let c_e2 = b_cfa[y0 + xr2];

    let g_n3 = b_cfa[yu3 + x0];
    let g_s3 = b_cfa[yd3 + x0];
    let g_w3 = b_cfa[y0 + xl3];
    let g_e3 = b_cfa[y0 + xr3];

    let c_ul = b_cfa[yu + xl];
    let c_ur = b_cfa[yu + xr];
    let c_dl = b_cfa[yd + xl];
    let c_dr = b_cfa[yd + xr];

    // Directional gradients including adjacent parallel edge terms
    let cross_v = 0.5 * (abs(c_ul - c_dl) + abs(c_ur - c_dr));
    let cross_h = 0.5 * (abs(c_ul - c_ur) + abs(c_dl - c_dr));

    let d_n = abs(m0 - c_n2) + abs(g_n - g_n3) + cross_v;
    let d_s = abs(m0 - c_s2) + abs(g_s - g_s3) + cross_v;
    let d_w = abs(m0 - c_w2) + abs(g_w - g_w3) + cross_h;
    let d_e = abs(m0 - c_e2) + abs(g_e - g_e3) + cross_h;

    let w_n = d_s * d_s + EPS_SQ;
    let w_s = d_n * d_n + EPS_SQ;
    let w_w = d_e * d_e + EPS_SQ;
    let w_e = d_w * d_w + EPS_SQ;

    // Ratio-corrected directional Green estimates with stabilizing epsilon.
    // Taper back toward color-difference whenever signal is dark/clipped or ratios
    // approach the clamp bounds so saturated reds/blues never leak fake green.
    let raw_r_n = (max(0.5 * (m0 + c_n2), 0.0) + EPS) / (max(g_n, 0.0) + EPS);
    let raw_r_s = (max(0.5 * (m0 + c_s2), 0.0) + EPS) / (max(g_s, 0.0) + EPS);
    let raw_r_w = (max(0.5 * (m0 + c_w2), 0.0) + EPS) / (max(g_w, 0.0) + EPS);
    let raw_r_e = (max(0.5 * (m0 + c_e2), 0.0) + EPS) / (max(g_e, 0.0) + EPS);

    let r_n = clamp(raw_r_n, 0.1, 10.0);
    let r_s = clamp(raw_r_s, 0.1, 10.0);
    let r_w = clamp(raw_r_w, 0.1, 10.0);
    let r_e = clamp(raw_r_e, 0.1, 10.0);

    let ratio_v = (w_n * r_n + w_s * r_s) / (w_n + w_s);
    let ratio_h = (w_w * r_w + w_e * r_e) / (w_w + w_e);

    let g_v_rat = (m0 + EPS) / ratio_v - EPS;
    let g_h_rat = (m0 + EPS) / ratio_h - EPS;

    // Color-difference directional estimates for low-signal / saturated / clipped stability
    let g_v_dif = (w_n * (g_n + 0.5 * (m0 - c_n2)) + w_s * (g_s + 0.5 * (m0 - c_s2))) / (w_n + w_s);
    let g_h_dif = (w_w * (g_w + 0.5 * (m0 - c_w2)) + w_e * (g_e + 0.5 * (m0 - c_e2))) / (w_w + w_e);

    let min_g_v = min(g_n, g_s);
    let min_g_h = min(g_w, g_e);
    let min_sig_v = min(m0, min_g_v);
    let min_sig_h = min(m0, min_g_h);
    let max_r_v = max(raw_r_n, raw_r_s);
    let min_r_v = min(raw_r_n, raw_r_s);
    let max_r_h = max(raw_r_w, raw_r_e);
    let min_r_h = min(raw_r_w, raw_r_e);

    let clip_ok = 1.0 - smoothstep(0.92, 0.995, m0);
    let sat_c = is_raw_saturated(x0, ry0);
    let sat_v = sat_c
        || is_raw_saturated(x0, ryu)
        || is_raw_saturated(x0, ryd)
        || is_raw_saturated(x0, ryu2)
        || is_raw_saturated(x0, ryd2);
    let sat_h = sat_c
        || is_raw_saturated(xl, ry0)
        || is_raw_saturated(xr, ry0)
        || is_raw_saturated(xl2, ry0)
        || is_raw_saturated(xr2, ry0);
    let clip_ok_v = select(clip_ok, 0.0, sat_v);
    let clip_ok_h = select(clip_ok, 0.0, sat_h);
    let rat_ok_v = smoothstep(0.12, 0.25, min_r_v) * (1.0 - smoothstep(5.0, 9.5, max_r_v));
    let rat_ok_h = smoothstep(0.12, 0.25, min_r_h) * (1.0 - smoothstep(5.0, 9.5, max_r_h));
    let ok_v = smoothstep(0.005, 0.06, min_sig_v) * clip_ok_v * rat_ok_v;
    let ok_h = smoothstep(0.005, 0.06, min_sig_h) * clip_ok_h * rat_ok_h;
    let g_v = mix(g_v_dif, g_v_rat, ok_v);
    let g_h = mix(g_h_dif, g_h_rat, ok_h);

    // 5-tap cross smoothed horizontal/vertical discriminator
    let vh = (
        4.0 * b_vh[y0 + x0]
        + b_vh[y0 + xl]
        + b_vh[y0 + xr]
        + b_vh[yu + x0]
        + b_vh[yd + x0]
    ) * 0.125;

    b_green[idx] = clamp(mix(g_v, g_h, vh), -0.05, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 4: Diagonal R/B interpolation at opposing B/R sites using PQ-diagonal
// gradient-weighted color differences (C - G).
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn rcd_diag_rb_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let color = cfa_color(cfa_phase(gid.x, gid.y));
    if (color == 1u) {
        return;
    }

    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let yu = clamp_y(yi - 1, h) * w;
    let yd = clamp_y(yi + 1, h) * w;
    let xl = clamp_x(xi - 1, w);
    let xr = clamp_x(xi + 1, w);

    let i_nw = yu + xl;
    let i_ne = yu + xr;
    let i_sw = yd + xl;
    let i_se = yd + xr;

    let c_nw = b_cfa[i_nw];
    let c_ne = b_cfa[i_ne];
    let c_sw = b_cfa[i_sw];
    let c_se = b_cfa[i_se];

    let g_c = b_green[idx];
    let g_nw = b_green[i_nw];
    let g_ne = b_green[i_ne];
    let g_sw = b_green[i_sw];
    let g_se = b_green[i_se];

    // P diagonal: NW <-> SE, Q diagonal: NE <-> SW
    let p_grad = abs(c_nw - c_se) + abs(g_nw - g_c) + abs(g_se - g_c) + abs(2.0 * g_c - g_nw - g_se);
    let q_grad = abs(c_ne - c_sw) + abs(g_ne - g_c) + abs(g_sw - g_c) + abs(2.0 * g_c - g_ne - g_sw);

    let wp = q_grad * q_grad + EPS_SQ;
    let wq = p_grad * p_grad + EPS_SQ;
    let pq_w = wp / (wp + wq);

    let diff_p = 0.5 * ((c_nw - g_nw) + (c_se - g_se));
    let diff_q = 0.5 * ((c_ne - g_ne) + (c_sw - g_sw));
    let interp = clamp(g_c + mix(diff_q, diff_p, pq_w), -0.05, 1.0);

    let native = b_cfa[idx];
    if (color == 0u) {
        b_red[idx] = native;
        b_blue[idx] = interp;
    } else {
        b_red[idx] = interp;
        b_blue[idx] = native;
    }
}

// ---------------------------------------------------------------------------
// Pass 5: Cardinal R/B interpolation at Green sites.
// Reads strictly from the 4 cardinal R/B neighbors (zero race with Pass 4
// writes because Bayer G sites only border R/B sites).
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn rcd_card_rb_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let color = cfa_color(cfa_phase(gid.x, gid.y));
    if (color != 1u) {
        return;
    }

    let xi = i32(gid.x);
    let yi = i32(gid.y);
    let y0 = clamp_y(yi, h) * w;
    let yu = clamp_y(yi - 1, h) * w;
    let yd = clamp_y(yi + 1, h) * w;
    let x0 = clamp_x(xi, w);
    let xl = clamp_x(xi - 1, w);
    let xr = clamp_x(xi + 1, w);

    let i_n = yu + x0;
    let i_s = yd + x0;
    let i_w = y0 + xl;
    let i_e = y0 + xr;

    let g_c = b_green[idx];
    let g_n = b_green[i_n];
    let g_s = b_green[i_s];
    let g_w = b_green[i_w];
    let g_e = b_green[i_e];

    let r_n = b_red[i_n];
    let r_s = b_red[i_s];
    let r_w = b_red[i_w];
    let r_e = b_red[i_e];

    let b_n = b_blue[i_n];
    let b_s = b_blue[i_s];
    let b_w = b_blue[i_w];
    let b_e = b_blue[i_e];

    let h_grad = abs(g_w - g_e) + abs(2.0 * g_c - g_w - g_e) + 0.5 * (abs(r_w - r_e) + abs(b_w - b_e));
    let v_grad = abs(g_n - g_s) + abs(2.0 * g_c - g_n - g_s) + 0.5 * (abs(r_n - r_s) + abs(b_n - b_s));

    let wh = v_grad * v_grad + EPS_SQ;
    let wv = h_grad * h_grad + EPS_SQ;
    let vh_rb = wh / (wh + wv);

    let r_diff_h = 0.5 * ((r_w - g_w) + (r_e - g_e));
    let r_diff_v = 0.5 * ((r_n - g_n) + (r_s - g_s));
    let b_diff_h = 0.5 * ((b_w - g_w) + (b_e - g_e));
    let b_diff_v = 0.5 * ((b_n - g_n) + (b_s - g_s));

    b_red[idx] = clamp(g_c + mix(r_diff_v, r_diff_h, vh_rb), -0.05, 1.0);
    b_blue[idx] = clamp(g_c + mix(b_diff_v, b_diff_h, vh_rb), -0.05, 1.0);
}
