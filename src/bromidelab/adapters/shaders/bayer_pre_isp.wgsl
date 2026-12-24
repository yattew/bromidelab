// Clean-room WebGPU compute shaders for pre-demosaic Bayer ISP passes:
//   1. Single-pixel hot/dead/stuck pixel suppression (hotpixel_pass)
//   2. Flat-region G1/G2 green equilibration and self-adapting PDAF row-band
//      suppression (green_eq_pdaf_pass)
//
// Concatenated after bayer_rcd_demosaic.wgsl inside a single WGSL shader
// module. Relies on shared declarations already provided there:
//   params (DemosaicParams), b_raw_u32, b_cfa, b_vh,
//   clamp_x, clamp_y, cfa_phase, cfa_color, EPS, EPS_SQ.
//
// Zero optional WebGPU features. Never passes storage buffer pointers as
// helper function parameters (Naga restriction).

// Branchless 8-element median via Batcher odd-even mergesort network (19 swaps).
fn pre_isp_median8(
    x0: f32, x1: f32, x2: f32, x3: f32,
    x4: f32, x5: f32, x6: f32, x7: f32,
) -> f32 {
    var v0 = min(x0, x1); var v1 = max(x0, x1);
    var v2 = min(x2, x3); var v3 = max(x2, x3);
    var v4 = min(x4, x5); var v5 = max(x4, x5);
    var v6 = min(x6, x7); var v7 = max(x6, x7);

    var t = min(v0, v2); v2 = max(v0, v2); v0 = t;
    t = min(v1, v3); v3 = max(v1, v3); v1 = t;
    t = min(v4, v6); v6 = max(v4, v6); v4 = t;
    t = min(v5, v7); v7 = max(v5, v7); v5 = t;

    t = min(v1, v2); v2 = max(v1, v2); v1 = t;
    t = min(v5, v6); v6 = max(v5, v6); v5 = t;

    t = min(v0, v4); v4 = max(v0, v4); v0 = t;
    t = min(v1, v5); v5 = max(v1, v5); v1 = t;
    t = min(v2, v6); v6 = max(v2, v6); v2 = t;
    t = min(v3, v7); v7 = max(v3, v7); v3 = t;

    t = min(v2, v4); v4 = max(v2, v4); v2 = t;
    t = min(v3, v5); v5 = max(v3, v5); v3 = t;

    t = min(v1, v2); v2 = max(v1, v2); v1 = t;
    t = min(v3, v4); v4 = max(v3, v4); v3 = t;
    t = min(v5, v6); v6 = max(v5, v6); v5 = t;

    return 0.5 * (v3 + v4);
}

// Step by delta keeping Bayer parity; if reflection lands on self, step opposite.
fn pre_step_x(x: i32, delta: i32, w: u32) -> u32 {
    let r = clamp_x(x + delta, w);
    if (r == u32(x)) {
        return clamp_x(x - delta, w);
    }
    return r;
}

fn pre_step_y(y: i32, delta: i32, h: u32) -> u32 {
    let r = clamp_y(y + delta, h);
    if (r == u32(y)) {
        return clamp_y(y - delta, h);
    }
    return r;
}

// ---------------------------------------------------------------------------
// Pass 1a: Single-pixel hot/dead/stuck pixel suppression.
// Reads b_cfa, writes b_vh (ping-pong scratch).
// Flag bit 0 (1u) in params.cfg.w enables suppression; otherwise copies.
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn hotpixel_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let m0 = b_cfa[idx];
    if ((params.cfg.w & 1u) == 0u) {
        b_vh[idx] = m0;
        return;
    }

    let x = i32(gid.x);
    let y = i32(gid.y);
    let xm2 = pre_step_x(x, -2, w);
    let xp2 = pre_step_x(x, 2, w);
    let ym2 = pre_step_y(y, -2, h);
    let yp2 = pre_step_y(y, 2, h);

    let n0 = b_cfa[ym2 * w + xm2];
    let n1 = b_cfa[ym2 * w + gid.x];
    let n2 = b_cfa[ym2 * w + xp2];
    let n3 = b_cfa[gid.y * w + xm2];
    let n4 = b_cfa[gid.y * w + xp2];
    let n5 = b_cfa[yp2 * w + xm2];
    let n6 = b_cfa[yp2 * w + gid.x];
    let n7 = b_cfa[yp2 * w + xp2];

    let n_min = min(min(min(n0, n1), min(n2, n3)), min(min(n4, n5), min(n6, n7)));
    let n_max = max(max(max(n0, n1), max(n2, n3)), max(max(n4, n5), max(n6, n7)));
    let n_avg = 0.125 * (n0 + n1 + n2 + n3 + n4 + n5 + n6 + n7);
    let n_med = pre_isp_median8(n0, n1, n2, n3, n4, n5, n6, n7);

    let base = max(abs(n_avg), 0.0);
    let tol = max(params.isp_params.y, base * params.isp_params.x);

    var out_val = m0;
    let is_hot = m0 > n_max + tol;
    let is_cold = m0 < n_min - tol;
    let is_dead = (m0 <= 0.0005) && (n_min > params.isp_params.y * 2.0);
    if (is_hot || is_cold || is_dead) {
        out_val = n_med;
    }

    b_vh[idx] = clamp(out_val, -0.05, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 1b: Flat-region G1/G2 green equilibration and self-adapting PDAF
// row-band suppression.
// Reads b_vh, writes b_cfa (ready for rcd_vh_pass).
// Flag bit 1 (2u): green equilibration. Flag bit 2 (4u): PDAF suppression.
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn green_eq_pdaf_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    var cur = b_vh[idx];
    if ((params.cfg.w & 6u) == 0u) {
        b_cfa[idx] = cur;
        return;
    }

    let x = i32(gid.x);
    let y = i32(gid.y);
    let ph = cfa_phase(gid.x, gid.y);

    // G1/G2 green equilibration on green sites in flat regions.
    if ((params.cfg.w & 2u) != 0u && cfa_color(ph) == 1u) {
        let xm2 = pre_step_x(x, -2, w);
        let xp2 = pre_step_x(x, 2, w);
        let ym2 = pre_step_y(y, -2, h);
        let yp2 = pre_step_y(y, 2, h);

        let xm1 = clamp_x(x - 1, w);
        let xp1 = clamp_x(x + 1, w);
        let ym1 = clamp_y(y - 1, h);
        let yp1 = clamp_y(y + 1, h);

        let s0 = b_vh[gid.y * w + xm2];
        let s1 = b_vh[gid.y * w + xp2];
        let s2 = b_vh[ym2 * w + gid.x];
        let s3 = b_vh[yp2 * w + gid.x];

        let o0 = b_vh[ym1 * w + xm1];
        let o1 = b_vh[ym1 * w + xp1];
        let o2 = b_vh[yp1 * w + xm1];
        let o3 = b_vh[yp1 * w + xp1];

        let g_same = 0.25 * (s0 + s1 + s2 + s3);
        let g_opp = 0.25 * (o0 + o1 + o2 + o3);
        let local_mean = 0.5 * (g_same + g_opp);

        if (local_mean > 0.01 && local_mean < 0.92 && cur < 0.95) {
            let flat_s = max(max(s0, s1), max(s2, s3)) - min(min(s0, s1), min(s2, s3));
            let flat_o = max(max(o0, o1), max(o2, o3)) - min(min(o0, o1), min(o2, o3));
            let diff = abs(g_same - g_opp);
            let diff_hi = max(params.isp_params.z * max(local_mean, 0.1), 0.008);
            let flat_lim = max(0.025, 0.08 * local_mean);
            let cur_dev = abs(cur - g_same);

            if (diff > 0.0015 && diff < diff_hi && flat_s < flat_lim && flat_o < flat_lim && cur_dev < flat_lim) {
                let w_diff_lo = smoothstep(0.0015, 0.0035, diff);
                let w_diff_hi = 1.0 - smoothstep(diff_hi * 0.75, diff_hi, diff);
                let w_flat_s = 1.0 - smoothstep(flat_lim * 0.5, flat_lim, flat_s);
                let w_flat_o = 1.0 - smoothstep(flat_lim * 0.5, flat_lim, flat_o);
                let w_cur = 1.0 - smoothstep(flat_lim * 0.5, flat_lim, cur_dev);
                let weight = w_diff_lo * w_diff_hi * w_flat_s * w_flat_o * w_cur;
                cur = mix(cur, cur + 0.5 * (g_opp - g_same), weight);
            }
        }
    }

    // Self-adapting PDAF row-band suppression.
    if ((params.cfg.w & 4u) != 0u && params.isp_params.w > 0.0) {
        let ym2 = pre_step_y(y, -2, h);
        let yp2 = pre_step_y(y, 2, h);
        let xm4 = clamp_x(x - 4, w);
        let xm2 = pre_step_x(x, -2, w);
        let xp2 = pre_step_x(x, 2, w);
        let xp4 = clamp_x(x + 4, w);

        let u0 = b_vh[ym2 * w + xm4];
        let u1 = b_vh[ym2 * w + xm2];
        let u2 = b_vh[ym2 * w + gid.x];
        let u3 = b_vh[ym2 * w + xp2];
        let u4 = b_vh[ym2 * w + xp4];

        let c0 = b_vh[gid.y * w + xm4];
        let c1 = b_vh[gid.y * w + xm2];
        let c3 = b_vh[gid.y * w + xp2];
        let c4 = b_vh[gid.y * w + xp4];

        let b0 = b_vh[yp2 * w + xm4];
        let b1 = b_vh[yp2 * w + xm2];
        let b2 = b_vh[yp2 * w + gid.x];
        let b3 = b_vh[yp2 * w + xp2];
        let b4 = b_vh[yp2 * w + xp4];

        let ref0 = 0.5 * (u0 + b0);
        let ref1 = 0.5 * (u1 + b1);
        let ref2 = 0.5 * (u2 + b2);
        let ref3 = 0.5 * (u3 + b3);
        let ref4 = 0.5 * (u4 + b4);

        let d0 = c0 - ref0;
        let d1 = c1 - ref1;
        let d2 = b_vh[idx] - ref2;
        let d3 = c3 - ref3;
        let d4 = c4 - ref4;

        let all_pos = (d0 > 0.0) && (d1 > 0.0) && (d2 > 0.0) && (d3 > 0.0) && (d4 > 0.0);
        let all_neg = (d0 < 0.0) && (d1 < 0.0) && (d2 < 0.0) && (d3 < 0.0) && (d4 < 0.0);

        if (all_pos || all_neg) {
            let a0 = abs(d0);
            let a1 = abs(d1);
            let a2 = abs(d2);
            let a3 = abs(d3);
            let a4 = abs(d4);
            let min_abs_d = min(min(min(a0, a1), min(a2, a3)), a4);
            let max_abs_d = max(max(max(a0, a1), max(a2, a3)), a4);

            let bg0 = abs(u0 - b0);
            let bg1 = abs(u1 - b1);
            let bg2 = abs(u2 - b2);
            let bg3 = abs(u3 - b3);
            let bg4 = abs(u4 - b4);
            let max_bg = max(max(max(bg0, bg1), max(bg2, bg3)), bg4);

            let rel = a2 / max(ref2, 0.02);
            let bg_lim = max(0.008, 0.10 * max(ref2, 0.015));

            if (ref2 >= 0.015 && min_abs_d > 0.45 * max_abs_d && rel >= 0.008 && rel <= 0.12 && max_bg < bg_lim) {
                let w_lo = smoothstep(0.008, 0.016, rel);
                let w_hi = 1.0 - smoothstep(0.08, 0.12, rel);
                let stripe_w = w_lo * w_hi;
                cur = mix(cur, ref2, clamp(params.isp_params.w, 0.0, 1.0) * stripe_w);
            }
        }
    }

    b_cfa[idx] = clamp(cur, -0.05, 1.0);
}
