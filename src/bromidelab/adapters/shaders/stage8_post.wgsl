// Stage 8 GPU post-processing compute shader:
//   1. Inverse affine warp (OpenCV INTER_CUBIC a = -0.75, BORDER_REPLICATE) or exact slice.
//   2. Post-crop radial optical vignette in display sRGB [0, 1] matching kernels.py:apply_vignette.
//   3. Packs output as uint8 RGBA (1 u32 per pixel) ready for direct CPU encode.

struct Stage8Params {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    out_y0: u32,
    strip_h: u32,
    src_y0: u32,
    flags: u32,          // bit 0: exact_slice (no cubic interp), bit 1: apply_vignette
    m00: f32,
    m01: f32,
    m02: f32,
    m10: f32,
    m11: f32,
    m12: f32,
    crop_x0: f32,
    crop_y0: f32,
    vx0: f32,
    vy0: f32,
    vx1: f32,
    vy1: f32,
    vig_amt: f32,
    vig_edge0: f32,
    vig_edge1: f32,
    _pad0: f32,
};

@group(0) @binding(0) var<uniform> params: Stage8Params;
@group(0) @binding(1) var<storage, read> src_bytes: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_rgba: array<u32>;

fn read_u8(byte_idx: u32) -> u32 {
    let word = src_bytes[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

fn sample_rgb_clamped(x: i32, y: i32) -> vec3<f32> {
    let max_x = i32(params.in_w) - 1;
    let max_y = i32(params.in_h) - 1;
    let cx = u32(clamp(x, 0, max_x));
    let cy = u32(clamp(y, 0, max_y));
    let base = (cy * params.in_w + cx) * 3u;
    return vec3<f32>(
        f32(read_u8(base)),
        f32(read_u8(base + 1u)),
        f32(read_u8(base + 2u)),
    );
}

fn cubic_weights(t: f32) -> vec4<f32> {
    let a = -0.75;
    let t1 = t + 1.0;
    let t2 = 1.0 - t;
    let t3 = 2.0 - t;
    let w0 = ((a * t1 - 5.0 * a) * t1 + 8.0 * a) * t1 - 4.0 * a;
    let w1 = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0;
    let w2 = ((a + 2.0) * t2 - (a + 3.0)) * t2 * t2 + 1.0;
    let w3 = ((a * t3 - 5.0 * a) * t3 + 8.0 * a) * t3 - 4.0 * a;
    return vec4<f32>(w0, w1, w2, w3);
}

fn sample_bicubic(ix: f32, iy: f32) -> vec3<f32> {
    let fx = floor(ix);
    let fy = floor(iy);
    let tx = ix - fx;
    let ty = iy - fy;
    let bx = i32(fx);
    let by = i32(fy);

    let wx = cubic_weights(tx);
    let wy = cubic_weights(ty);

    var acc = vec3<f32>(0.0);
    for (var j: i32 = 0; j < 4; j = j + 1) {
        let sy = by + j - 1;
        let row =
            sample_rgb_clamped(bx - 1, sy) * wx.x +
            sample_rgb_clamped(bx,     sy) * wx.y +
            sample_rgb_clamped(bx + 1, sy) * wx.z +
            sample_rgb_clamped(bx + 2, sy) * wx.w;
        acc = acc + row * wy[j];
    }
    return clamp(acc, vec3<f32>(0.0), vec3<f32>(255.0));
}

fn smoothstep_scalar(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = max(edge1 - edge0, 1e-6);
    let t = clamp((x - edge0) / denom, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

@compute @workgroup_size(16, 16, 1)
fn stage8_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let local_y = gid.y;
    if (ox >= params.out_w || local_y >= params.strip_h) {
        return;
    }
    let oy = params.out_y0 + local_y;
    if (oy >= params.out_h) {
        return;
    }

    var rgb255: vec3<f32>;
    if ((params.flags & 1u) != 0u) {
        let sx = i32(round(f32(ox) + params.crop_x0));
        let sy = i32(round(f32(oy) + params.crop_y0)) - i32(params.src_y0);
        rgb255 = sample_rgb_clamped(sx, sy);
    } else {
        let fx = f32(ox);
        let fy = f32(oy);
        let ix = params.m00 * fx + params.m01 * fy + params.m02;
        let iy = params.m10 * fx + params.m11 * fy + params.m12 - f32(params.src_y0);
        rgb255 = sample_bicubic(ix, iy);
    }

    var rgb_out: vec3<u32>;
    if ((params.flags & 2u) != 0u) {
        var img = rgb255 * (1.0 / 255.0);
        let u_x = select(0.0, f32(ox) / f32(params.out_w - 1u), params.out_w > 1u);
        let u_y = select(0.0, f32(oy) / f32(params.out_h - 1u), params.out_h > 1u);
        let xs = mix(params.vx0 * 2.0 - 1.0, params.vx1 * 2.0 - 1.0, u_x);
        let ys = mix(params.vy0 * 2.0 - 1.0, params.vy1 * 2.0 - 1.0, u_y);
        let r = sqrt(xs * xs + ys * ys) * 0.70710678;
        let mask = smoothstep_scalar(params.vig_edge0, params.vig_edge1, r);
        if (params.vig_amt < 0.0) {
            let gain = max(0.08, 1.0 + params.vig_amt * mask);
            img = clamp(img * gain, vec3<f32>(0.0), vec3<f32>(1.0));
        } else {
            img = clamp(img + params.vig_amt * mask * (vec3<f32>(1.0) - img), vec3<f32>(0.0), vec3<f32>(1.0));
        }
        rgb_out = vec3<u32>(clamp(floor(img * 255.0 + 0.5), vec3<f32>(0.0), vec3<f32>(255.0)));
    } else {
        rgb_out = vec3<u32>(clamp(floor(rgb255 + 0.5), vec3<f32>(0.0), vec3<f32>(255.0)));
    }

    let packed = rgb_out.x | (rgb_out.y << 8u) | (rgb_out.z << 16u) | (0xffu << 24u);
    dst_rgba[local_y * params.out_w + ox] = packed;
}
