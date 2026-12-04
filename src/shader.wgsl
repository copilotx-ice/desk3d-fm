// DESK // OS 3D — Linear HDR Cook-Torrance GGX PBR + Studio IBL + Steerable Pixar Lamp + Room Light Switch
// + Self-Healing Cutting Mat + See-Through Wire-Mesh Bin + Real Polaroid Photo Texture

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,     // xyz = eye, w = lamp_on (0..1)
    lamp_pos: vec4<f32>,    // xyz = bulb pos, w = room_light_on (0..1)
    lamp_dir: vec4<f32>,    // xyz = normalized spotlight aim direction, w = time
    bg_color: vec4<f32>,    // rgb = studio ambient backdrop, w = unused
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var polaroid_tex: texture_2d<f32>;
@group(0) @binding(4) var polaroid_samp: sampler;
@group(0) @binding(5) var digit_tex: texture_2d<f32>;
@group(0) @binding(6) var digit_samp: sampler;
@group(0) @binding(7) var icon_tex: texture_2d<f32>;
@group(0) @binding(8) var icon_samp: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) norm: vec3<f32>,
};

struct InstanceIn {
    @location(2) m0: vec4<f32>,
    @location(3) m1: vec4<f32>,
    @location(4) m2: vec4<f32>,
    @location(5) m3: vec4<f32>,
    @location(6) color: vec4<f32>,      // rgb + metallic
    @location(7) color2: vec4<f32>,     // rgb2 + roughness
    @location(8) emissive: vec4<f32>,   // rgb + clearcoat
    @location(9) extra: vec4<f32>,      // x = mat_type (0..9), y = seed
};

@vertex
fn vs_shadow(v: VertexIn, inst: InstanceIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let world_pos = model * vec4<f32>(v.pos, 1.0);
    return scene.light_view_proj * world_pos;
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_norm: vec3<f32>,
    @location(2) local_pos: vec3<f32>,
    @location(3) color_met: vec4<f32>,
    @location(4) color2_rough: vec4<f32>,
    @location(5) emissive_coat: vec4<f32>,
    @location(6) extra: vec4<f32>,
};

@vertex
fn vs_main(v: VertexIn, inst: InstanceIn) -> VsOut {
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let world_pos = (model * vec4<f32>(v.pos, 1.0)).xyz;

    let c0 = model[0].xyz;
    let c1 = model[1].xyz;
    let c2 = model[2].xyz;
    let n0 = cross(c1, c2);
    let n1 = cross(c2, c0);
    let n2 = cross(c0, c1);
    let det = dot(c0, n0);
    let inv_det = select(1.0, 1.0 / det, abs(det) > 1e-6);
    let norm_mat = mat3x3<f32>(n0 * inv_det, n1 * inv_det, n2 * inv_det);

    var out: VsOut;
    out.clip_pos = scene.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_norm = normalize(norm_mat * v.norm);
    out.local_pos = v.pos;
    out.color_met = inst.color;
    out.color2_rough = inst.color2;
    out.emissive_coat = inst.emissive;
    out.extra = inst.extra;
    return out;
}

const PI: f32 = 3.14159265;

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 4; i++) {
        val += amp * vnoise(p);
        p = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * p;
        amp *= 0.5;
    }
    return val;
}

// Analytical Studio Room HDR Environment Reflection (scales down smoothly when Wall Switch turns off global room light!)
fn sample_studio_ibl(dir: vec3<f32>, roughness: f32, room_on: f32, lamp_on: f32) -> vec3<f32> {
    let d = normalize(dir);
    let blur = roughness * roughness;
    let room_scale = mix(0.06, 1.0, room_on);

    let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    let floor_bounce = vec3<f32>(0.10, 0.075, 0.055) * room_scale;
    let wall_mid = vec3<f32>(0.12, 0.13, 0.16) * room_scale;
    let ceil_col = vec3<f32>(0.36, 0.40, 0.48) * room_scale;
    var env = mix(floor_bounce, wall_mid, smoothstep(0.25, 0.55, up));
    env = mix(env, ceil_col, smoothstep(0.55, 0.95, up));

    // North Window Softbox (controlled by Global Room Light switch)
    let win_dir = normalize(vec3<f32>(0.55, 0.62, 0.56));
    let win_dot = max(dot(d, win_dir), 0.0);
    let win_sharp = smoothstep(mix(0.86, 0.35, blur), 0.985, win_dot);
    env += vec3<f32>(0.90, 0.95, 1.05) * win_sharp * 1.65 * room_on * mix(1.0, 0.32, blur);

    // Pixar Lamp Reflection Hot-Spot (INDEPENDENT of room global light switch!)
    let lamp_ref_dir = normalize(vec3<f32>(-0.56, 0.54, 0.28));
    let lamp_dot = max(dot(d, lamp_ref_dir), 0.0);
    let lamp_sharp = smoothstep(mix(0.88, 0.38, blur), 0.99, lamp_dot);
    env += vec3<f32>(1.05, 0.97, 0.88) * lamp_sharp * 1.45 * lamp_on * mix(1.0, 0.35, blur);

    // Subtle warm under-shelf LED ambient bounce (ALWAYS independent of room global light switch!)
    let strip = exp(-pow((d.y - 0.55) * mix(4.2, 1.8, blur), 2.0)) * smoothstep(-0.3, 0.7, d.z);
    env += vec3<f32>(0.95, 0.80, 0.56) * strip * (0.22 + 0.32 * room_on);

    return env;
}

fn distribution_ggx(n_dot_h: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

fn geometry_schlick(n_dot_v: f32, rough: f32) -> f32 {
    let r = rough + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, rough: f32) -> f32 {
    return geometry_schlick(n_dot_v, rough) * geometry_schlick(n_dot_l, rough);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn eval_pbr_light(
    N: vec3<f32>,
    V: vec3<f32>,
    L: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    clearcoat: f32
) -> vec3<f32> {
    let n_dot_l = max(dot(N, L), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let H = normalize(V + L);
    let n_dot_v = max(dot(N, V), 0.001);
    let n_dot_h = max(dot(N, H), 0.0);
    let h_dot_v = max(dot(H, V), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let D = distribution_ggx(n_dot_h, roughness);
    let G = geometry_smith(n_dot_v, n_dot_l, roughness);
    let F = fresnel_schlick(h_dot_v, f0);

    let spec = (D * G * F) / max(4.0 * n_dot_v * n_dot_l, 0.001);
    let kd = (vec3<f32>(1.0) - F) * (1.0 - metallic);
    var out = (kd * albedo / PI + spec) * radiance * n_dot_l;

    if (clearcoat > 0.01) {
        let cc_d = distribution_ggx(n_dot_h, 0.13);
        let cc_f = 0.04 + 0.96 * pow(1.0 - h_dot_v, 5.0);
        let cc_spec = (cc_d * cc_f * clearcoat) / max(4.0 * n_dot_v * n_dot_l, 0.02);
        out += vec3<f32>(cc_spec * 0.42) * radiance * n_dot_l;
    }
    return out;
}

const POISSON16: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>(-0.9420162, -0.3990621), vec2<f32>( 0.9455860, -0.7689072),
    vec2<f32>(-0.0941841, -0.9293887), vec2<f32>( 0.3449593,  0.2938776),
    vec2<f32>(-0.9158858,  0.4577143), vec2<f32>(-0.8154423, -0.8791246),
    vec2<f32>(-0.3827754,  0.2767684), vec2<f32>( 0.9748439,  0.7564837),
    vec2<f32>( 0.4432332, -0.9751155), vec2<f32>( 0.5374298, -0.4737342),
    vec2<f32>(-0.2649691, -0.4189302), vec2<f32>( 0.7919751,  0.1909018),
    vec2<f32>(-0.2418884,  0.9970650), vec2<f32>(-0.8140995,  0.9143759),
    vec2<f32>( 0.1998412,  0.7864136), vec2<f32>( 0.1438316, -0.1410079),
);

fn sample_shadow_poisson(world_pos: vec3<f32>, N: vec3<f32>, L: vec3<f32>, frag_xy: vec2<f32>) -> f32 {
    let bias_pos = world_pos + N * 0.020;
    let lp = scene.light_view_proj * vec4<f32>(bias_pos, 1.0);
    let ndc = lp.xyz / max(lp.w, 0.0001);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    // textureSampleCompare must stay in uniform control flow. An early return here
    // makes the NVIDIA ICD (nvoglv64.dll) access-violate on Windows.
    let in_map = uv.x >= 0.01 && uv.x <= 0.99 && uv.y >= 0.01 && uv.y <= 0.99 && ndc.z <= 1.0 && ndc.z >= 0.0;

    let ign = fract(52.9829189 * fract(dot(frag_xy, vec2<f32>(0.06711056, 0.00583715))));
    let ang = ign * 6.2831853;
    let ca = cos(ang);
    let sa = sin(ang);
    let rot = mat2x2<f32>(ca, -sa, sa, ca);

    let radius = 2.6 / 1024.0;
    let slope_bias = max(0.0022 * (1.0 - dot(N, L)), 0.0007);
    let depth = clamp(ndc.z - slope_bias, 0.0, 1.0);
    let uv_safe = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));

    var sum: f32 = 0.0;
    // Four well-spaced taps keep the soft shadow while cutting fragment cost
    // substantially during full-screen movement and lamp steering.
    for (var i = 0; i < 4; i++) {
        let off = (rot * POISSON16[i]) * radius;
        sum += textureSampleCompare(shadow_map, shadow_sampler, uv_safe + off, depth);
    }
    return select(1.0, sum / 4.0, in_map);
}

fn compute_crevice_ao(wp: vec3<f32>, N: vec3<f32>) -> f32 {
    var ao = 1.0;
    let wall_d = max(wp.z - (-3.28), 0.0);
    let desk_d = abs(wp.y);
    ao *= 1.0 - 0.42 * exp(-wall_d * 2.8) * exp(-desk_d * 2.4);

    if (abs(wp.x) < 4.95 && wp.z < -2.05) {
        for (var s = 0; s < 3; s++) {
            let sy = 1.45 + f32(s) * 1.50;
            let above = max(wp.y - sy, 0.0);
            if (wp.y >= sy - 0.02 && wp.y < sy + 0.28) {
                ao *= mix(0.68, 1.0, smoothstep(0.0, 0.24, above));
            }
            let below = max((sy - 0.12) - wp.y, 0.0);
            if (wp.y <= sy - 0.11 && wp.y > sy - 0.55) {
                ao *= mix(0.60, 1.0, smoothstep(0.0, 0.42, below));
            }
        }
    }

    if (wp.y > 0.02 && wp.y < 0.22 && wp.z > -2.4 && N.y < 0.85) {
        ao *= mix(0.72, 1.0, smoothstep(0.02, 0.20, wp.y));
    }

    return clamp(ao, 0.32, 1.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var N = normalize(in.world_norm);
    let V = normalize(scene.cam_pos.xyz - in.world_pos);
    let lamp_on = scene.cam_pos.w;
    let room_on = scene.lamp_pos.w;

    var albedo = in.color_met.rgb;
    var metallic = in.color_met.a;
    var roughness = clamp(in.color2_rough.a, 0.06, 0.98);
    var clearcoat = in.emissive_coat.a;
    let mat_type = i32(round(in.extra.x));
    let seed = in.extra.y;

    // Derivatives and texture samples must run in uniform control flow.
    // fwidth under a material branch crashes NVIDIA's Windows ICD.
    let p = vec2<f32>(in.local_pos.x * 84.0, in.local_pos.z * 40.0);
    let fw = max(fwidth(p), vec2<f32>(0.02));
    let frame_fw = fwidth(in.local_pos.xy);

    // Photo window inside the polaroid card, in local -0.5..0.5 (card is 0.96 x 1.16,
    // print is a 0.82 square shifted up so the classic wide chin stays white).
    let pol_bmin = vec2<f32>(-0.427, -0.280);
    let pol_bmax = vec2<f32>(0.427, 0.427);
    let pol_uv = vec2<f32>(
        (in.local_pos.x - pol_bmin.x) / (pol_bmax.x - pol_bmin.x),
        (pol_bmax.y - in.local_pos.y) / (pol_bmax.y - pol_bmin.y),
    );


    // Split-flap leaf. extra.y = digit, extra.z = 0 top / 1 bottom / 2 falling back.
    let digit_i = clamp(floor(in.extra.y + 0.5), 0.0, 9.0);
    let flap_mode = in.extra.z;
    let u_local = clamp(in.local_pos.x + 0.5, 0.0, 1.0);
    let flap_u = select(u_local, 1.0 - u_local, flap_mode > 1.5);
    let v_top = 0.5 * (0.5 - in.local_pos.y);
    let v_bottom = 0.5 + 0.5 * (0.5 - in.local_pos.y);
    let v_back = 0.75 + 0.5 * in.local_pos.y;
    let flap_v = clamp(select(v_top, select(v_bottom, v_back, flap_mode > 1.5), flap_mode > 0.5), 0.0, 1.0);
    let digit_uv = vec2<f32>((flap_u + digit_i) / 10.0, flap_v);


    // File-icon card. extra.y = atlas slot, extra.w = face width/height.
    let icon_slot = clamp(floor(in.extra.y + 0.5), 0.0, 63.0);
    let icon_aspect = max(in.extra.w, 0.2);
    let icon_wide = step(1.0, icon_aspect);
    let icon_su = mix(in.local_pos.x, in.local_pos.x * icon_aspect, icon_wide);
    let icon_sv = mix(in.local_pos.y / icon_aspect, in.local_pos.y, icon_wide);
    let icon_uv = vec2<f32>(icon_su + 0.5, 0.5 - icon_sv);
    let icon_col = icon_slot - floor(icon_slot / 8.0) * 8.0;
    let icon_row = floor(icon_slot / 8.0);
    let icon_cell = (clamp(icon_uv, vec2<f32>(0.0), vec2<f32>(1.0)) + vec2<f32>(icon_col, icon_row)) / 8.0;

    let icon_in = step(0.0, icon_uv.x) * step(icon_uv.x, 1.0) * step(0.0, icon_uv.y) * step(icon_uv.y, 1.0);

    // 8 = REAL SEE-THROUGH WIRE-MESH METAL WASTEBASKET (discard diamond holes after sampling)
    var punch_hole = false;
    if (mat_type == 8) {
        // Keep top rolled rim (y > 0.435) and bottom base (y < -0.42) solid steel; perforate the body wall!
        if (in.local_pos.y > -0.42 && in.local_pos.y < 0.435) {
            let theta = atan2(in.local_pos.z, in.local_pos.x);
            let u = theta * 7.64; // ~48 crisp diamond mesh cells around the basket circumference
            let v = in.local_pos.y * 22.0;
            let d1 = abs(fract(u + v) - 0.5);
            let d2 = abs(fract(u - v) - 0.5);
            // Also keep 4 slender vertical stiffening ribs intact
            let rib = abs(fract(theta * (2.0 / PI)) - 0.5);
            if (min(d1, d2) > 0.145 && rib > 0.03) {
                punch_hole = true;
            }
        }
    }
    // 1 = True fBm Organic Timber Grain
    else if (mat_type == 1) {
        let uv = vec2<f32>(in.world_pos.x * 0.55 + seed * 3.1, (in.world_pos.z + in.world_pos.y * 0.4) * 2.2);
        let warp = fbm(uv * vec2<f32>(1.1, 0.6)) * 2.4;
        let ring = fract((uv.y * 2.4 + warp) * 0.9);
        let smooth_ring = smoothstep(0.0, 0.55, ring) * (1.0 - smoothstep(0.65, 1.0, ring));
        let fibers = fbm(vec2<f32>(in.world_pos.x * 16.0, in.world_pos.z * 3.5));
        let grain = clamp(mix(smooth_ring, fibers, 0.42), 0.0, 1.0);
        albedo = mix(in.color2_rough.rgb, albedo, grain);
        roughness = mix(0.24, 0.46, grain);
        let bump = (fibers - 0.5) * 0.055;
        N = normalize(N + vec3<f32>(bump * 0.4, 0.0, bump));
    }
    // 2 = Professional Self-Healing Architect Cutting Mat (OLFA / Tamiya style)
    else if (mat_type == 2) {
        let rubber = fbm(in.world_pos.xz * 34.0);
        let micro_cut = vnoise(vec2<f32>(in.world_pos.x * 55.0 + in.world_pos.z * 12.0, in.world_pos.z * 4.0));
        albedo *= (0.93 + rubber * 0.12 - micro_cut * 0.03);
        roughness = clamp(0.76 + (rubber - 0.5) * 0.14, 0.60, 0.92);
        N = normalize(N + vec3<f32>((rubber - 0.5) * 0.035, 0.0, (0.5 - rubber) * 0.035));

        if (N.y > 0.65) {
            let in_grid = abs(p.x) <= 38.0 && abs(p.y) <= 17.5;
            let ink_col = in.color2_rough.rgb;
            var ink = 0.0;

            let dx_frame = abs(abs(p.x) - 38.0);
            let dy_frame = abs(abs(p.y) - 17.5);
            let border_x = (1.0 - smoothstep(0.08, 0.08 + fw.x * 1.4, dx_frame)) * step(abs(p.y), 17.65);
            let border_y = (1.0 - smoothstep(0.08, 0.08 + fw.y * 1.4, dy_frame)) * step(abs(p.x), 38.15);
            ink = max(ink, max(border_x, border_y) * 0.85);

            if (in_grid) {
                let g1 = abs(fract(p + 0.5) - 0.5);
                let line1_x = 1.0 - smoothstep(0.028, 0.028 + fw.x * 1.2, g1.x);
                let line1_y = 1.0 - smoothstep(0.028, 0.028 + fw.y * 1.2, g1.y);
                ink = max(ink, max(line1_x, line1_y) * 0.24);

                let g5 = abs(fract(p / 5.0 + 0.5) - 0.5) * 5.0;
                let line5_x = 1.0 - smoothstep(0.055, 0.055 + fw.x * 1.3, g5.x);
                let line5_y = 1.0 - smoothstep(0.055, 0.055 + fw.y * 1.3, g5.y);
                ink = max(ink, max(line5_x, line5_y) * 0.56);

                let axis_x = 1.0 - smoothstep(0.06, 0.06 + fw.y * 1.2, abs(p.y));
                let axis_y = 1.0 - smoothstep(0.06, 0.06 + fw.x * 1.2, abs(p.x));
                ink = max(ink, max(axis_x, axis_y) * 0.42);

                let origin = vec2<f32>(0.0, 17.5);
                let rel = p - origin;
                let r_dist = length(rel);
                if (r_dist > 1.2 && r_dist < 30.0) {
                    let ang = abs(atan2(rel.x, -rel.y));
                    let d30 = abs(ang - 0.5235988) * r_dist;
                    let d45 = abs(ang - 0.7853982) * r_dist;
                    let d60 = abs(ang - 1.0471976) * r_dist;
                    let d_ray = min(d30, min(d45, d60));
                    let dash = step(0.35, fract(r_dist * 0.85));
                    let ray_line = (1.0 - smoothstep(0.045, 0.045 + length(fw) * 1.1, d_ray)) * dash;
                    ink = max(ink, ray_line * 0.46);
                }

                let arc_d = abs(r_dist - 12.0);
                let arc_line = 1.0 - smoothstep(0.045, 0.045 + length(fw) * 1.1, arc_d);
                ink = max(ink, arc_line * 0.34);

                let center_ring = abs(length(p) - 4.0);
                let ring_line = 1.0 - smoothstep(0.04, 0.04 + length(fw) * 1.1, center_ring);
                ink = max(ink, ring_line * 0.32);

                if (abs(p.y) > 16.45) {
                    let tick_u = abs(fract(p.x * 4.0 + 0.5) - 0.5) * 0.25;
                    let is_half = step(abs(fract(p.x * 2.0 + 0.5) - 0.5), 0.12);
                    let tick_len = mix(0.45, 0.78, is_half);
                    if (abs(p.y) > 17.5 - tick_len) {
                        let t_line = 1.0 - smoothstep(0.022, 0.022 + fw.x * 1.1, tick_u);
                        ink = max(ink, t_line * 0.65);
                    }
                }
                if (abs(p.x) > 36.95) {
                    let tick_v = abs(fract(p.y * 4.0 + 0.5) - 0.5) * 0.25;
                    let is_half = step(abs(fract(p.y * 2.0 + 0.5) - 0.5), 0.12);
                    let tick_len = mix(0.45, 0.78, is_half);
                    if (abs(p.x) > 38.0 - tick_len) {
                        let t_line = 1.0 - smoothstep(0.022, 0.022 + fw.y * 1.1, tick_v);
                        ink = max(ink, t_line * 0.65);
                    }
                }
            }
            albedo = mix(albedo, ink_col, clamp(ink, 0.0, 0.90));
        }
    }
    // 3 = Archival Printed Document Page
    else if (mat_type == 3 && N.y > 0.5) {
        let tooth = vnoise(in.world_pos.xz * 85.0) * 0.03;
        albedo -= vec3<f32>(tooth);
        let lx = in.local_pos.x + 0.5;
        let lz = in.local_pos.z + 0.5;
        if (lx > 0.12 && lx < 0.88 && lz > 0.13 && lz < 0.87) {
            let line = smoothstep(0.32, 0.55, sin(lz * 78.0));
            let title = step(lz, 0.23) * step(lx, 0.58 + 0.12 * fract(seed * 7.3));
            let row_id = floor(lz * 13.0);
            let row_end = 0.84 - 0.28 * fract(sin((row_id + seed * 11.0) * 43.17) * 98.1);
            let body = step(0.29, lz) * step(lx, row_end);
            let ink = max(title * 0.62, body * line * 0.36);
            albedo = mix(albedo, vec3<f32>(0.12, 0.14, 0.18), ink);
        }
    }
    // 4 = Procedural Framed Photo/Video Media Preview
    else if (mat_type == 4 && abs(N.z) > 0.45) {
        let u = in.local_pos.x + 0.5;
        let v = in.local_pos.y + 0.5;
        let hue_shift = fract(seed * 0.618);
        let top_col = mix(vec3<f32>(0.10, 0.22, 0.56), vec3<f32>(0.14, 0.44, 0.50), hue_shift);
        let bot_col = mix(vec3<f32>(0.98, 0.46, 0.32), vec3<f32>(0.72, 0.36, 0.84), hue_shift);
        let sky = mix(bot_col, top_col, smoothstep(0.16, 0.94, v));
        let sun = smoothstep(0.22, 0.12, length(vec2<f32>(u - 0.54, v - 0.52)));
        let ridge = step(v, 0.25 + 0.08 * sin(u * 6.5 + seed * 3.0) + 0.035 * cos(u * 19.0));
        albedo = mix(sky + vec3<f32>(1.15, 0.92, 0.62) * sun, vec3<f32>(0.05, 0.06, 0.10), ridge);
        // Soften the print against the frame so the rectangle is not a hard stair-step.
        let edge = 0.5 - max(abs(in.local_pos.x), abs(in.local_pos.y));
        let aa = max(max(frame_fw.x, frame_fw.y), 0.001);
        let inside = smoothstep(0.0, aa * 1.25, edge);
        albedo = mix(vec3<f32>(0.10, 0.11, 0.14), albedo, inside);
    }
    // 5 = Anodized Brushed Metal
    else if (mat_type == 5) {
        let brush = fbm(vec2<f32>(in.local_pos.x * 50.0, in.local_pos.y * 6.0));
        albedo *= (0.90 + brush * 0.18);
        roughness = clamp(roughness + (brush - 0.5) * 0.12, 0.12, 0.65);
    }
    // 6 = Bookbinding Linen / Pebbled Leather for Curved Book Spines
    else if (mat_type == 6) {
        let weave = fbm(in.world_pos.xy * 36.0 + vec2<f32>(seed, seed * 0.7));
        albedo *= (0.88 + weave * 0.22);
        roughness = clamp(roughness + (weave - 0.5) * 0.16, 0.35, 0.85);
        if (N.z > 0.55 && abs(in.local_pos.x) > 0.38 && abs(in.local_pos.x) < 0.44) {
            albedo *= 0.76;
        }
        N = normalize(N + vec3<f32>((weave - 0.5) * 0.04, (weave - 0.5) * 0.04, 0.0));
    }
    // 7 = Architectural Matte Micro-Plaster Studio Wall
    else if (mat_type == 7) {
        let plaster = fbm(in.world_pos.xy * 2.2) * 0.65 + fbm(in.world_pos.xy * 11.0) * 0.35;
        albedo *= (0.88 + plaster * 0.22);
        let vig = exp(-pow(in.world_pos.x * 0.11, 2.0) - pow((in.world_pos.y - 2.6) * 0.16, 2.0));
        albedo *= (0.62 + 0.45 * vig);
    }
    // 9 = Polaroid card: white margin + antialiased photo window on the front face.
    else if (mat_type == 9) {
        let on_front = in.local_pos.z > 0.45;
        let lp = in.local_pos.xy;
        let d = max(pol_bmin - lp, lp - pol_bmax);
        let outside = max(d.x, d.y);
        let aa = max(max(frame_fw.x, frame_fw.y), 0.001);
        let cover = (1.0 - smoothstep(-aa, aa, outside)) * select(0.0, 1.0, on_front);
        albedo = mix(albedo, textureSampleLevel(polaroid_tex, polaroid_samp, clamp(pol_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, cover);
        roughness = mix(roughness, 0.16, cover);
        clearcoat = mix(clearcoat, 0.9, cover);
    }
    // 10 = real OS file icon on the front of a desk card
    else if (mat_type == 10 && in.local_pos.z > 0.30) {
        let edge = max(max(frame_fw.x, frame_fw.y), 0.001);
        let inset = min(min(icon_uv.x, 1.0 - icon_uv.x), min(icon_uv.y, 1.0 - icon_uv.y));
        let cover = icon_in * smoothstep(0.0, edge * 1.4, inset + edge);
        albedo = mix(albedo, textureSampleLevel(icon_tex, icon_samp, icon_cell, 0.0).rgb, cover);
        roughness = mix(roughness, 0.42, cover);
        metallic = mix(metallic, 0.0, cover);
    }
    // 11 = split-flap leaf. The mesh is a one-sided card, so every drawn pixel is the printed face.
    else if (mat_type == 11) {
        albedo = textureSampleLevel(digit_tex, digit_samp, digit_uv, 0.0).rgb;
        roughness = 0.58;
        metallic = 0.0;
        clearcoat = 0.08;
        let hinge_edge = select(in.local_pos.y + 0.5, 0.5 - in.local_pos.y, flap_mode > 0.5 && flap_mode < 1.5);
        let crease = smoothstep(0.18, 0.0, hinge_edge);
        albedo *= mix(1.0, 0.62, crease);
        let tooth = vnoise(in.local_pos.xy * 28.0);
        albedo *= 0.94 + tooth * 0.08;
    }

    let ao = compute_crevice_ao(in.world_pos, N);

    // --- LIGHT 1: STEERABLE PIXAR LUXO JR. NATURAL-LIGHT SPOTLIGHT (Independent of Wall Switch!) ---
    let to_lamp = scene.lamp_pos.xyz - in.world_pos;
    let lamp_dist = length(to_lamp);
    let L_lamp = to_lamp / max(lamp_dist, 0.001);
    let lamp_aim = normalize(scene.lamp_dir.xyz);
    let spot_cos = dot(-L_lamp, lamp_aim);
    let spot_cone = smoothstep(0.42, 0.86, spot_cos);
    let lamp_atten = 1.0 / (1.0 + 0.032 * lamp_dist * lamp_dist);
    let shadow = sample_shadow_poisson(in.world_pos, N, L_lamp, in.clip_pos.xy);
    if (punch_hole) {
        discard;
    }
    // Clean high-CRI natural studio daylight-warm bulb (~4800K natural light!)
    let natural_bulb = vec3<f32>(1.0, 0.95, 0.88);
    let lamp_rad = natural_bulb * (7.2 * lamp_on) * spot_cone * lamp_atten * mix(0.12, 1.0, shadow);

    // --- LIGHT 2: GLOBAL ROOM OVERHEAD LIGHT (Controlled by the 3D Wall Switch on the right wall!) ---
    let L_studio = normalize(vec3<f32>(0.26, 0.76, 0.59));
    let studio_rad = vec3<f32>(0.96, 0.98, 1.02) * (1.85 * room_on) * mix(0.45, 1.0, shadow);

    // --- LIGHT 3: 3 UNDER-SHELF LINEAR WARM LED STRIPS (ALWAYS INDEPENDENT of Wall Switch!) ---
    var shelf_glow = vec3<f32>(0.0);
    if (in.world_pos.z < -0.6 && abs(in.world_pos.x) < 5.3) {
        let s1 = exp(-pow((in.world_pos.y - 1.32) * 1.45, 2.0));
        let s2 = exp(-pow((in.world_pos.y - 2.82) * 1.45, 2.0));
        let s3 = exp(-pow((in.world_pos.y - 4.32) * 1.45, 2.0));
        let z_fade = exp(-pow((in.world_pos.z + 2.65) * 0.90, 2.0));
        // Stays brightly radiant even when the global room light switch is turned OFF!
        let led_amt = (s1 + s2 + s3) * z_fade * 1.05;
        shelf_glow = albedo * vec3<f32>(1.04, 0.84, 0.58) * led_amt;
    }

    var color = eval_pbr_light(N, V, L_lamp,   lamp_rad,   albedo, metallic, roughness, clearcoat)
              + eval_pbr_light(N, V, L_studio, studio_rad, albedo, metallic, roughness, clearcoat)
              + shelf_glow;

    // --- REAL STUDIO HDR IBL (Smoothly dims when Wall Switch turns off Room Light!) ---
    let R = reflect(-V, N);
    let n_dot_v = max(dot(N, V), 0.001);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let F_ibl = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(1.0 - n_dot_v, 5.0);

    let irr = sample_studio_ibl(N, 0.92, room_on, lamp_on);
    let spec_env = sample_studio_ibl(R, roughness, room_on, lamp_on);
    let kd_ibl = (vec3<f32>(1.0) - F_ibl) * (1.0 - metallic);
    color += (kd_ibl * albedo * irr * 0.62 + F_ibl * spec_env * 0.85) * ao;

    if (clearcoat > 0.01) {
        let cc_f = 0.04 + 0.96 * pow(1.0 - n_dot_v, 5.0);
        color += sample_studio_ibl(R, 0.08, room_on, lamp_on) * cc_f * clearcoat * 0.55 * ao;
    }

    // Self-emissive HDR lights (Shelf LEDs, Pixar Bulb, Big-Digit Clock LEDs, Switch Pilot Dot)
    color += in.emissive_coat.rgb;

    let dist = length(scene.cam_pos.xyz - in.world_pos);
    let fog = 1.0 - exp(-pow(dist * 0.012, 2.0));
    let dark_bg = scene.bg_color.rgb * mix(0.18, 1.0, room_on);
    color = mix(color, dark_bg, clamp(fog, 0.0, 0.7));

    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
