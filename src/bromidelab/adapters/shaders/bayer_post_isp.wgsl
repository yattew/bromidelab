// Clean-room post-demosaic ISP pass for WebGPU compute (concatenated after
// `bayer_rcd_demosaic.wgsl` inside a single WGSL shader module).
//
// Implements:
//   - 3x3 median false-color suppression (FCS) on (R - G, B - G)
//   - Optional radial lateral chromatic aberration (CA) correction (bit 5)
//   - Optional edge-localized purple fringing / defringe suppression (bit 4)
//   - Optional partial highlight clipping recovery (bit 3)
//   - Camera RGB -> linear Rec.2020 matrix with upper clip
//   - Atomic non-finite error flag (`b_flags[0]`)
//   - Full-frame orientation (LibRaw sizes.flip) or unflipped tile-copy output
//
// Uses storage buffers only with zero optional WebGPU features. Never passes
// storage buffer pointers as helper parameters (Naga restriction).
// Total storage bindings used by this pass: 6
// (b_raw_u32, b_green, b_red, b_blue, b_out_rgb, b_flags).

fn sort2(a: f32, b: f32) -> vec2<f32> {
    return vec2<f32>(min(a, b), max(a, b));
}

// Branchless 19-comparator median-of-9 sorting network (value args only).
fn median9(
    p0: f32, p1: f32, p2: f32,
    p3: f32, p4: f32, p5: f32,
    p6: f32, p7: f32, p8: f32,
) -> f32 {
    var v0 = p0; var v1 = p1; var v2 = p2;
    var v3 = p3; var v4 = p4; var v5 = p5;
    var v6 = p6; var v7 = p7; var v8 = p8;
    var t: vec2<f32>;

    t = sort2(v1, v2); v1 = t.x; v2 = t.y;
    t = sort2(v4, v5); v4 = t.x; v5 = t.y;
    t = sort2(v7, v8); v7 = t.x; v8 = t.y;

    t = sort2(v0, v1); v0 = t.x; v1 = t.y;
    t = sort2(v3, v4); v3 = t.x; v4 = t.y;
    t = sort2(v6, v7); v6 = t.x; v7 = t.y;

    t = sort2(v1, v2); v1 = t.x; v2 = t.y;
    t = sort2(v4, v5); v4 = t.x; v5 = t.y;
    t = sort2(v7, v8); v7 = t.x; v8 = t.y;

    t = sort2(v0, v3); v0 = t.x; v3 = t.y;
    t = sort2(v5, v8); v5 = t.x; v8 = t.y;
    t = sort2(v4, v7); v4 = t.x; v7 = t.y;

    t = sort2(v3, v6); v3 = t.x; v6 = t.y;
    t = sort2(v1, v4); v1 = t.x; v4 = t.y;
    t = sort2(v2, v5); v2 = t.x; v5 = t.y;

    t = sort2(v4, v7); v4 = t.x; v7 = t.y;
    t = sort2(v4, v2); v4 = t.x; v2 = t.y;
    t = sort2(v6, v4); v6 = t.x; v4 = t.y;
    t = sort2(v4, v2); v4 = t.x; v2 = t.y;
    return v4;
}

// Inlined bilinear samplers against `b_red` / `b_blue` (no storage buffer
// pointer parameters, clamped strictly to [0..w-1, 0..h-1]).
fn bilinear_sample_red(fx: f32, fy: f32, w: u32, h: u32) -> f32 {
    let max_x = f32(w - 1u);
    let max_y = f32(h - 1u);
    let cx = clamp(fx, 0.0, max_x);
    let cy = clamp(fy, 0.0, max_y);
    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let tx = cx - f32(x0);
    let ty = cy - f32(y0);

    let row0 = y0 * w;
    let row1 = y1 * w;
    let v00 = b_red[row0 + x0];
    let v10 = b_red[row0 + x1];
    let v01 = b_red[row1 + x0];
    let v11 = b_red[row1 + x1];
    return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

fn bilinear_sample_blue(fx: f32, fy: f32, w: u32, h: u32) -> f32 {
    let max_x = f32(w - 1u);
    let max_y = f32(h - 1u);
    let cx = clamp(fx, 0.0, max_x);
    let cy = clamp(fy, 0.0, max_y);
    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let tx = cx - f32(x0);
    let ty = cy - f32(y0);

    let row0 = y0 * w;
    let row1 = y1 * w;
    let v00 = b_blue[row0 + x0];
    let v10 = b_blue[row0 + x1];
    let v01 = b_blue[row1 + x0];
    let v11 = b_blue[row1 + x1];
    return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

// ---------------------------------------------------------------------------
// Pass 6: Post-demosaic FCS, optional radial lateral CA correction, optional
// edge-localized purple fringing suppression, optional partial highlight
// clipping recovery, Camera RGB -> linear Rec.2020 matrix, atomic non-finite
// error flag, and orientation / tile-copy output.
// ---------------------------------------------------------------------------
@compute @workgroup_size(16, 16, 1)
fn cam_to_rec2020_orient_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = params.dims.x;
    let h = params.dims.y;
    let sx = gid.x;
    let sy = gid.y;
    if (
        sx < params.copy_rect.x
        || sx >= params.copy_rect.z
        || sy < params.copy_rect.y
        || sy >= params.copy_rect.w
    ) {
        return;
    }

    let xi = i32(sx);
    let yi = i32(sy);
    let x0 = clamp_x(xi, w);
    let xl = clamp_x(xi - 1, w);
    let xr = clamp_x(xi + 1, w);
    let y0 = clamp_y(yi, h) * w;
    let yu = clamp_y(yi - 1, h) * w;
    let yd = clamp_y(yi + 1, h) * w;

    let i0 = yu + xl; let i1 = yu + x0; let i2 = yu + xr;
    let i3 = y0 + xl; let i4 = y0 + x0; let i5 = y0 + xr;
    let i6 = yd + xl; let i7 = yd + x0; let i8 = yd + xr;

    let g0 = b_green[i0]; let g1 = b_green[i1]; let g2 = b_green[i2];
    let g3 = b_green[i3]; let g_c = b_green[i4]; let g5 = b_green[i5];
    let g6 = b_green[i6]; let g7 = b_green[i7]; let g8 = b_green[i8];

    let r0 = b_red[i0]; let r1 = b_red[i1]; let r2 = b_red[i2];
    let r3 = b_red[i3]; let r4 = b_red[i4]; let r5 = b_red[i5];
    let r6 = b_red[i6]; let r7 = b_red[i7]; let r8 = b_red[i8];

    let b0 = b_blue[i0]; let b1 = b_blue[i1]; let b2 = b_blue[i2];
    let b3 = b_blue[i3]; let b4 = b_blue[i4]; let b5 = b_blue[i5];
    let b6 = b_blue[i6]; let b7 = b_blue[i7]; let b8 = b_blue[i8];

    var g_out = g_c;
    var r_c = 0.0;
    var b_c = 0.0;

    // Optional radial lateral CA warp (bit 5), skipped completely when
    // disabled or when both radial coefficients are near zero.
    // Preserves 3x3 median false-color suppression (FCS) by running median9 on
    // CA-warped (R_warp - G, B_warp - G) color differences.
    let ca_r_k = params.ca_params.x;
    let ca_b_k = params.ca_params.y;
    let ca_enabled = ((params.cfg.w & 32u) != 0u) && (abs(ca_r_k) > 1e-7 || abs(ca_b_k) > 1e-7);
    if (ca_enabled) {
        let full_w = f32(params.tile_info.x);
        let full_h = f32(params.tile_info.y);
        let gx = f32(params.tile_info.z + sx) - 0.5 * (full_w - 1.0);
        let gy = f32(params.tile_info.w + sy) - 0.5 * (full_h - 1.0);
        let inv_r_norm = 1.0 / (0.5 * max(full_w, max(full_h, 1.0)));
        let r2 = (gx * gx + gy * gy) * inv_r_norm * inv_r_norm;

        let scale_r = 1.0 + ca_r_k * r2;
        let scale_b = 1.0 + ca_b_k * r2;
        let dx_r_raw = gx * (scale_r - 1.0);
        let dy_r_raw = gy * (scale_r - 1.0);
        let s_r = min(1.0, 3.0 / max(length(vec2<f32>(dx_r_raw, dy_r_raw)), 1e-6));
        let dx_r = dx_r_raw * s_r;
        let dy_r = dy_r_raw * s_r;

        let dx_b_raw = gx * (scale_b - 1.0);
        let dy_b_raw = gy * (scale_b - 1.0);
        let s_b = min(1.0, 3.0 / max(length(vec2<f32>(dx_b_raw, dy_b_raw)), 1e-6));
        let dx_b = dx_b_raw * s_b;
        let dy_b = dy_b_raw * s_b;

        let sx_f = f32(sx);
        let sy_f = f32(sy);
        let r_base_x = sx_f + dx_r;
        let r_base_y = sy_f + dy_r;
        let b_base_x = sx_f + dx_b;
        let b_base_y = sy_f + dy_b;

        let rg_med_ca = median9(
            bilinear_sample_red(r_base_x - 1.0, r_base_y - 1.0, w, h) - g0,
            bilinear_sample_red(r_base_x,       r_base_y - 1.0, w, h) - g1,
            bilinear_sample_red(r_base_x + 1.0, r_base_y - 1.0, w, h) - g2,
            bilinear_sample_red(r_base_x - 1.0, r_base_y,       w, h) - g3,
            bilinear_sample_red(r_base_x,       r_base_y,       w, h) - g_c,
            bilinear_sample_red(r_base_x + 1.0, r_base_y,       w, h) - g5,
            bilinear_sample_red(r_base_x - 1.0, r_base_y + 1.0, w, h) - g6,
            bilinear_sample_red(r_base_x,       r_base_y + 1.0, w, h) - g7,
            bilinear_sample_red(r_base_x + 1.0, r_base_y + 1.0, w, h) - g8,
        );
        let bg_med_ca = median9(
            bilinear_sample_blue(b_base_x - 1.0, b_base_y - 1.0, w, h) - g0,
            bilinear_sample_blue(b_base_x,       b_base_y - 1.0, w, h) - g1,
            bilinear_sample_blue(b_base_x + 1.0, b_base_y - 1.0, w, h) - g2,
            bilinear_sample_blue(b_base_x - 1.0, b_base_y,       w, h) - g3,
            bilinear_sample_blue(b_base_x,       b_base_y,       w, h) - g_c,
            bilinear_sample_blue(b_base_x + 1.0, b_base_y,       w, h) - g5,
            bilinear_sample_blue(b_base_x - 1.0, b_base_y + 1.0, w, h) - g6,
            bilinear_sample_blue(b_base_x,       b_base_y + 1.0, w, h) - g7,
            bilinear_sample_blue(b_base_x + 1.0, b_base_y + 1.0, w, h) - g8,
        );
        r_c = clamp(g_c + rg_med_ca, 0.0, 1.0);
        b_c = clamp(g_c + bg_med_ca, 0.0, 1.0);
    } else {
        // 3x3 median false-color suppression (FCS) on (R - G, B - G).
        let rg_med = median9(
            r0 - g0, r1 - g1, r2 - g2,
            r3 - g3, r4 - g_c, r5 - g5,
            r6 - g6, r7 - g7, r8 - g8,
        );
        let bg_med = median9(
            b0 - g0, b1 - g1, b2 - g2,
            b3 - g3, b4 - g_c, b5 - g5,
            b6 - g6, b7 - g7, b8 - g8,
        );
        r_c = clamp(g_c + rg_med, 0.0, 1.0);
        b_c = clamp(g_c + bg_med, 0.0, 1.0);
    }

    // Optional partial highlight clipping recovery (bit 3).
    // Runs before defringe so clipped whites are normalized cleanly without
    // being dimmed by edge-fringe suppression.
    var n_sat: u32 = 0u;
    var eff_hi: f32 = 0.0;
    if ((params.cfg.w & 8u) != 0u) {
        let lum_max = clamp(max(r_c, max(g_out, b_c)), 0.0, 1.0);
        let lum_min = clamp(min(r_c, min(g_out, b_c)), 0.0, 1.0);
        let chroma_gap = lum_max - lum_min;
        let hi_gate = smoothstep(0.70, 0.92, lum_max);
        // Gate recovery on near-white neutrality so strongly saturated
        // 1/2-channel neon, amber, and sunset speculars keep their hue.
        let min_ch_w = smoothstep(0.45, 0.72, lum_min);
        let gap_w = 1.0 - smoothstep(0.22, 0.48, chroma_gap);
        eff_hi = hi_gate * min_ch_w * gap_w;
        if (eff_hi > 0.0) {
            let nx0 = xl;
            let nx1 = x0;
            let nx2 = xr;
            let ny0 = clamp_y(yi - 1, h);
            let ny1 = clamp_y(yi, h);
            let ny2 = clamp_y(yi + 1, h);

            var sat_r = false;
            var sat_g = false;
            var sat_b = false;

            // 3x3 neighborhood saturation check bucketed by CFA channel.
            let xs = array<u32, 3>(nx0, nx1, nx2);
            let ys = array<u32, 3>(ny0, ny1, ny2);
            for (var ry = 0u; ry < 3u; ry = ry + 1u) {
                let py = ys[ry];
                for (var rx = 0u; rx < 3u; rx = rx + 1u) {
                    let px = xs[rx];
                    if (is_raw_saturated(px, py)) {
                        let col = cfa_color(cfa_phase(px, py));
                        if (col == 0u) {
                            sat_r = true;
                        } else if (col == 1u) {
                            sat_g = true;
                        } else {
                            sat_b = true;
                        }
                    }
                }
            }

            n_sat = u32(sat_r) + u32(sat_g) + u32(sat_b);
            if (n_sat == 3u) {
                let m = lum_max;
                r_c = mix(r_c, m, eff_hi);
                g_out = mix(g_out, m, eff_hi);
                b_c = mix(b_c, m, eff_hi);
            } else if (
                n_sat == 2u
                || (n_sat == 1u && ((sat_r && r_c > 0.72) || (sat_g && g_out > 0.72) || (sat_b && b_c > 0.72)))
            ) {
                var unsat_sum = 0.0;
                var unsat_cnt = 0.0;
                if (!sat_r) { unsat_sum = unsat_sum + r_c; unsat_cnt = unsat_cnt + 1.0; }
                if (!sat_g) { unsat_sum = unsat_sum + g_out; unsat_cnt = unsat_cnt + 1.0; }
                if (!sat_b) { unsat_sum = unsat_sum + b_c; unsat_cnt = unsat_cnt + 1.0; }
                let unsat_avg = unsat_sum / max(unsat_cnt, 1.0);

                // Sony ARW case: G clips slightly below WB-scaled R/B (~0.94 vs 1.0).
                if (sat_g && r_c > g_out && b_c > g_out) {
                    let g_lift_w = smoothstep(0.75, 0.96, g_out) * eff_hi;
                    g_out = mix(g_out, 0.5 * (r_c + b_c), g_lift_w);
                }

                let hl_target = mix(unsat_avg, lum_max, select(0.55, 1.0, n_sat == 2u));
                let desat = smoothstep(0.72, 0.97, lum_max) * select(0.65, 0.95, n_sat == 2u) * eff_hi;

                if (sat_r) { r_c = mix(r_c, max(r_c, hl_target), eff_hi); }
                if (sat_g) { g_out = mix(g_out, max(g_out, hl_target), eff_hi); }
                if (sat_b) { b_c = mix(b_c, max(b_c, hl_target), eff_hi); }

                r_c = mix(r_c, hl_target, desat);
                g_out = mix(g_out, hl_target, desat);
                b_c = mix(b_c, hl_target, desat);
            }

            r_c = clamp(r_c, 0.0, 1.0);
            g_out = clamp(g_out, 0.0, 1.0);
            b_c = clamp(b_c, 0.0, 1.0);
        }
    }

    // Optional edge-localized purple fringing / defringe suppression (bit 4).
    // Skipped on pixels undergoing highlight recovery to avoid dimming whites.
    let defringe_strength = params.ca_params.z;
    let hl_recovered = (n_sat > 0u) && (eff_hi > 0.0);
    if ((params.cfg.w & 16u) != 0u && defringe_strength > 0.0 && !hl_recovered) {
        let purple = min(r_c - g_out, b_c - g_out);
        if (purple > 0.015) {
            let l0 = 0.25 * r0 + 0.5 * g0 + 0.25 * b0;
            let l1 = 0.25 * r1 + 0.5 * g1 + 0.25 * b1;
            let l2 = 0.25 * r2 + 0.5 * g2 + 0.25 * b2;
            let l3 = 0.25 * r3 + 0.5 * g3 + 0.25 * b3;
            let l4 = 0.25 * r4 + 0.5 * g_c + 0.25 * b4;
            let l5 = 0.25 * r5 + 0.5 * g5 + 0.25 * b5;
            let l6 = 0.25 * r6 + 0.5 * g6 + 0.25 * b6;
            let l7 = 0.25 * r7 + 0.5 * g7 + 0.25 * b7;
            let l8 = 0.25 * r8 + 0.5 * g8 + 0.25 * b8;

            let min_l = min(min(min(l0, l1), min(l2, l3)), min(min(l4, l5), min(min(l6, l7), l8)));
            let max_l = max(max(max(l0, l1), max(l2, l3)), max(max(l4, l5), max(max(l6, l7), l8)));
            let edge = max_l - min_l;
            let edge_thresh = max(params.ca_params.w, 1e-4);
            let edge_w = smoothstep(edge_thresh, edge_thresh * 4.0, edge);

            if (edge_w > 0.0) {
                let xl2 = clamp_x(xi - 2, w);
                let xr2 = clamp_x(xi + 2, w);
                let yu2 = clamp_y(yi - 2, h) * w;
                let yd2 = clamp_y(yi + 2, h) * w;

                let iw2 = y0 + xl2;
                let ie2 = y0 + xr2;
                let in2 = yu2 + x0;
                let is2 = yd2 + x0;

                let p_w = min(b_red[iw2] - b_green[iw2], b_blue[iw2] - b_green[iw2]);
                let p_e = min(b_red[ie2] - b_green[ie2], b_blue[ie2] - b_green[ie2]);
                let p_n = min(b_red[in2] - b_green[in2], b_blue[in2] - b_green[in2]);
                let p_s = min(b_red[is2] - b_green[is2], b_blue[is2] - b_green[is2]);
                // Axis-minimum of opposing pair maxima: catches 0/45/90-degree
                // narrow (1-2 px) fringes while preserving straight & corner edges
                // of solid purple/magenta objects (where both axes stay purple).
                let ctx_ref = max(min(max(p_w, p_e), max(p_n, p_s)), 0.0);

                let ctx_w = smoothstep(0.015, 0.06, purple - ctx_ref);
                let fringe_w = edge_w * ctx_w * smoothstep(0.015, 0.08, purple) * clamp(defringe_strength, 0.0, 1.0);
                let drop = purple * fringe_w;
                r_c = max(r_c - drop, g_out);
                b_c = max(b_c - drop, g_out);
            }
        }
    }

    let cam = vec3<f32>(r_c, g_out, b_c);
    let upper = params.mat_r.w;
    let r_lin = dot(params.mat_r.xyz, cam);
    let g_lin = dot(params.mat_g.xyz, cam);
    let b_lin = dot(params.mat_b.xyz, cam);

    // IEEE exponent-bit non-finite / runaway guard before clamp (defeats
    // clamp and fast-math x != x folding; zero contention on valid frames).
    let bad_r = ((bitcast<u32>(r_lin) & 0x7f800000u) == 0x7f800000u) || (abs(r_lin) > 1e20);
    let bad_g = ((bitcast<u32>(g_lin) & 0x7f800000u) == 0x7f800000u) || (abs(g_lin) > 1e20);
    let bad_b = ((bitcast<u32>(b_lin) & 0x7f800000u) == 0x7f800000u) || (abs(b_lin) > 1e20);
    if (bad_r || bad_g || bad_b) {
        atomicOr(&b_flags[0], 1u);
    }

    let rr = clamp(r_lin, 0.0, upper);
    let gg = clamp(g_lin, 0.0, upper);
    let bb = clamp(b_lin, 0.0, upper);

    let copy_w = params.copy_rect.z - params.copy_rect.x;
    let copy_h = params.copy_rect.w - params.copy_rect.y;
    let is_full_frame = (copy_w == params.tile_info.x)
        && (copy_h == params.tile_info.y)
        && (params.tile_info.z == 0u)
        && (params.tile_info.w == 0u);

    var dx: u32 = sx - params.copy_rect.x;
    var dy: u32 = sy - params.copy_rect.y;
    var out_stride: u32 = copy_w;
    if (is_full_frame) {
        out_stride = params.dims.z;
        let flip = params.cfg.x;
        switch (flip) {
            case 1u: { dx = w - 1u - sx; dy = sy; }
            case 2u: { dx = sx; dy = h - 1u - sy; }
            case 3u: { dx = w - 1u - sx; dy = h - 1u - sy; }
            case 4u: { dx = sy; dy = sx; }
            case 5u: { dx = sy; dy = w - 1u - sx; }
            case 6u: { dx = h - 1u - sy; dy = sx; }
            case 7u: { dx = h - 1u - sy; dy = w - 1u - sx; }
            default: { dx = sx; dy = sy; }
        }
    }

    let out_base = (dy * out_stride + dx) * 3u;
    b_out_rgb[out_base + 0u] = rr;
    b_out_rgb[out_base + 1u] = gg;
    b_out_rgb[out_base + 2u] = bb;
}
