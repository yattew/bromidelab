// Exact box/area-weighted RGB float32 downsample shader.
// Computes the overlapping source rectangle [sx0, sx1) x [sy0, sy1) per
// destination pixel with exact fractional edge coverage weights for both
// integer and non-integer downsample ratios.

struct DownsampleParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
};

@group(0) @binding(0) var<uniform> params: DownsampleParams;
@group(0) @binding(1) var<storage, read> src_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn area_downsample_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    if (ox >= params.dst_w || oy >= params.dst_h) {
        return;
    }

    let scale_x = f32(params.src_w) / f32(params.dst_w);
    let scale_y = f32(params.src_h) / f32(params.dst_h);

    let sx0 = f32(ox) * scale_x;
    let sx1 = f32(ox + 1u) * scale_x;
    let sy0 = f32(oy) * scale_y;
    let sy1 = f32(oy + 1u) * scale_y;

    let ix_start = min(params.src_w - 1u, u32(floor(sx0)));
    let ix_end = max(ix_start + 1u, min(params.src_w, u32(ceil(sx1))));
    let iy_start = min(params.src_h - 1u, u32(floor(sy0)));
    let iy_end = max(iy_start + 1u, min(params.src_h, u32(ceil(sy1))));

    var sum_r: f32 = 0.0;
    var sum_g: f32 = 0.0;
    var sum_b: f32 = 0.0;
    var wsum: f32 = 0.0;

    for (var iy: u32 = iy_start; iy < iy_end; iy = iy + 1u) {
        let wy = max(0.0, min(f32(iy + 1u), sy1) - max(f32(iy), sy0));
        let row_base = iy * params.src_w;
        for (var ix: u32 = ix_start; ix < ix_end; ix = ix + 1u) {
            let wx = max(0.0, min(f32(ix + 1u), sx1) - max(f32(ix), sx0));
            let w = wx * wy;
            if (w > 0.0) {
                let sidx = (row_base + ix) * 3u;
                sum_r = sum_r + src_buf[sidx] * w;
                sum_g = sum_g + src_buf[sidx + 1u] * w;
                sum_b = sum_b + src_buf[sidx + 2u] * w;
                wsum = wsum + w;
            }
        }
    }

    let inv_w = select(0.0, 1.0 / wsum, wsum > 1e-12);
    let didx = (oy * params.dst_w + ox) * 3u;
    dst_buf[didx] = sum_r * inv_w;
    dst_buf[didx + 1u] = sum_g * inv_w;
    dst_buf[didx + 2u] = sum_b * inv_w;
}
