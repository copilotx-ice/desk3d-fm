use bytemuck::{Pod, Zeroable};
use glam::Vec3;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub norm: [f32; 3],
}

impl Vertex {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

pub struct MeshData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

fn push_quad(verts: &mut Vec<Vertex>, idxs: &mut Vec<u32>, a: Vec3, b: Vec3, c: Vec3, d: Vec3) {
    let n = (b - a).cross(c - a).normalize_or_zero();
    let base = verts.len() as u32;
    for p in [a, b, c, d] {
        verts.push(Vertex {
            pos: p.to_array(),
            norm: n.to_array(),
        });
    }
    idxs.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn push_tri(verts: &mut Vec<Vertex>, idxs: &mut Vec<u32>, a: Vec3, b: Vec3, c: Vec3) {
    let n = (b - a).cross(c - a).normalize_or_zero();
    let base = verts.len() as u32;
    for p in [a, b, c] {
        verts.push(Vertex {
            pos: p.to_array(),
            norm: n.to_array(),
        });
    }
    idxs.extend_from_slice(&[base, base + 1, base + 2]);
}

/// High-craft chamfered/beveled unit box (-0.5..0.5).
pub fn make_beveled_box(bevel: f32) -> MeshData {
    let mut v = Vec::new();
    let mut i = Vec::new();
    let h = 0.5_f32;
    let b = bevel.clamp(0.01, 0.14);
    let m = h - b;

    push_quad(&mut v, &mut i, Vec3::new(-m, -m, h), Vec3::new(m, -m, h), Vec3::new(m, m, h), Vec3::new(-m, m, h));
    push_quad(&mut v, &mut i, Vec3::new(m, -m, -h), Vec3::new(-m, -m, -h), Vec3::new(-m, m, -h), Vec3::new(m, m, -h));
    push_quad(&mut v, &mut i, Vec3::new(h, -m, m), Vec3::new(h, -m, -m), Vec3::new(h, m, -m), Vec3::new(h, m, m));
    push_quad(&mut v, &mut i, Vec3::new(-h, -m, -m), Vec3::new(-h, -m, m), Vec3::new(-h, m, m), Vec3::new(-h, m, -m));
    push_quad(&mut v, &mut i, Vec3::new(-m, h, m), Vec3::new(m, h, m), Vec3::new(m, h, -m), Vec3::new(-m, h, -m));
    push_quad(&mut v, &mut i, Vec3::new(-m, -h, -m), Vec3::new(m, -h, -m), Vec3::new(m, -h, m), Vec3::new(-m, -h, m));

    // 12 beveled edges
    push_quad(&mut v, &mut i, Vec3::new(-m, m, h), Vec3::new(m, m, h), Vec3::new(m, h, m), Vec3::new(-m, h, m));
    push_quad(&mut v, &mut i, Vec3::new(m, m, -h), Vec3::new(-m, m, -h), Vec3::new(-m, h, -m), Vec3::new(m, h, -m));
    push_quad(&mut v, &mut i, Vec3::new(h, m, m), Vec3::new(h, m, -m), Vec3::new(m, h, -m), Vec3::new(m, h, m));
    push_quad(&mut v, &mut i, Vec3::new(-h, m, -m), Vec3::new(-h, m, m), Vec3::new(-m, h, m), Vec3::new(-m, h, -m));

    push_quad(&mut v, &mut i, Vec3::new(-m, -h, m), Vec3::new(m, -h, m), Vec3::new(m, -m, h), Vec3::new(-m, -m, h));
    push_quad(&mut v, &mut i, Vec3::new(m, -h, -m), Vec3::new(-m, -h, -m), Vec3::new(-m, -m, -h), Vec3::new(m, -m, -h));
    push_quad(&mut v, &mut i, Vec3::new(m, -h, m), Vec3::new(m, -h, -m), Vec3::new(h, -m, -m), Vec3::new(h, -m, m));
    push_quad(&mut v, &mut i, Vec3::new(-m, -h, -m), Vec3::new(-m, -h, m), Vec3::new(-h, -m, m), Vec3::new(-h, -m, -m));

    push_quad(&mut v, &mut i, Vec3::new(m, -m, h), Vec3::new(h, -m, m), Vec3::new(h, m, m), Vec3::new(m, m, h));
    push_quad(&mut v, &mut i, Vec3::new(h, -m, -m), Vec3::new(m, -m, -h), Vec3::new(m, m, -h), Vec3::new(h, m, -m));
    push_quad(&mut v, &mut i, Vec3::new(-m, -m, -h), Vec3::new(-h, -m, -m), Vec3::new(-h, m, -m), Vec3::new(-m, m, -h));
    push_quad(&mut v, &mut i, Vec3::new(-h, -m, m), Vec3::new(-m, -m, h), Vec3::new(-m, m, h), Vec3::new(-h, m, m));

    // 8 chamfered corners
    push_tri(&mut v, &mut i, Vec3::new(m, m, h), Vec3::new(h, m, m), Vec3::new(m, h, m));
    push_tri(&mut v, &mut i, Vec3::new(h, m, -m), Vec3::new(m, m, -h), Vec3::new(m, h, -m));
    push_tri(&mut v, &mut i, Vec3::new(-m, m, -h), Vec3::new(-h, m, -m), Vec3::new(-m, h, -m));
    push_tri(&mut v, &mut i, Vec3::new(-h, m, m), Vec3::new(-m, m, h), Vec3::new(-m, h, m));

    push_tri(&mut v, &mut i, Vec3::new(h, -m, m), Vec3::new(m, -m, h), Vec3::new(m, -h, m));
    push_tri(&mut v, &mut i, Vec3::new(m, -m, -h), Vec3::new(h, -m, -m), Vec3::new(m, -h, -m));
    push_tri(&mut v, &mut i, Vec3::new(-h, -m, -m), Vec3::new(-m, -m, -h), Vec3::new(-m, -h, -m));
    push_tri(&mut v, &mut i, Vec3::new(-m, -m, h), Vec3::new(-h, -m, m), Vec3::new(-m, -h, m));

    MeshData { vertices: v, indices: i }
}

/// Smooth beveled cylinder (diameter 1.0, height 1.0 along Y).
pub fn make_cylinder(segs: u32) -> MeshData {
    let rings = [
        (-0.5, 0.465),
        (-0.465, 0.5),
        (0.465, 0.5),
        (0.5, 0.465),
    ];
    make_lathe(&rings, segs, true, true)
}

/// Sculpted curved parabolic architect lamp shade (unit bounding box -0.5..0.5).
pub fn make_lamp_dome(segs: u32) -> MeshData {
    let rings = [
        (-0.48, 0.50),
        (-0.34, 0.47),
        (-0.12, 0.39),
        (0.14, 0.27),
        (0.36, 0.16),
        (0.48, 0.10),
    ];
    make_lathe(&rings, segs, true, false)
}

/// Sculpted glazed ceramic coffee mug with rounded bottom, hollow inner rim, and curved C-handle!
pub fn make_ceramic_mug(segs: u32) -> MeshData {
    // Lathe profile: outer wall -> rounded top lip -> inner wall down to coffee level
    let rings = [
        (-0.50, 0.38),
        (-0.44, 0.45),
        (-0.30, 0.47),
        (0.42, 0.48),
        (0.49, 0.46),
        (0.50, 0.42),
        (0.47, 0.39),
        (0.24, 0.39),
    ];
    let mut mesh = make_lathe(&rings, segs, false, true);

    // Add true curved torus-arc handle on +X side!
    let arc_segs = 14u32;
    let tube_segs = 10u32;
    let tube_r = 0.055_f32;
    let cx = 0.44_f32;
    let cy = 0.02_f32;
    let rx = 0.24_f32;
    let ry = 0.28_f32;

    let base_v = mesh.vertices.len() as u32;
    for i in 0..=arc_segs {
        let t = i as f32 / arc_segs as f32;
        let a = -std::f32::consts::FRAC_PI_2 * 0.92 + t * std::f32::consts::PI * 0.92;
        let center = Vec3::new(cx + a.cos() * rx, cy + a.sin() * ry, 0.0);
        let tangent = Vec3::new(-a.sin() * rx, a.cos() * ry, 0.0).normalize();
        let radial = Vec3::new(tangent.y, -tangent.x, 0.0).normalize();
        let binorm = Vec3::Z;

        for j in 0..=tube_segs {
            let b = (j as f32 / tube_segs as f32) * std::f32::consts::TAU;
            let n = (radial * b.cos() + binorm * b.sin()).normalize();
            let p = center + n * tube_r;
            mesh.vertices.push(Vertex {
                pos: p.to_array(),
                norm: n.to_array(),
            });
        }
    }
    let stride = tube_segs + 1;
    for i in 0..arc_segs {
        for j in 0..tube_segs {
            let a = base_v + i * stride + j;
            let b = a + stride;
            let c = b + 1;
            let d = a + 1;
            mesh.indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    mesh
}

/// Sculpted hardcover book/folder binder with a TRUE SMOOTHLY CURVED FRONT SPINE (+Z)!
/// Bounded in (-0.5..0.5) along X, Y, Z.
pub fn make_curved_binder() -> MeshData {
    let mut v = Vec::new();
    let mut idx = Vec::new();

    let hw = 0.5_f32;
    let hh = 0.5_f32;
    let back_z = -0.5_f32;
    let spine_base_z = 0.36_f32;
    let spine_bulge = 0.14_f32; // Smooth rounded book spine bulging to +0.50!
    let segs = 12u32;

    // 1) Smooth curved front spine (+Z) with continuous Phong normals
    let base_spine = v.len() as u32;
    for i in 0..=segs {
        let t = i as f32 / segs as f32; // 0 = left (-hw), 1 = right (+hw)
        let x = -hw + t * (2.0 * hw);
        let ang = (t - 0.5) * std::f32::consts::PI; // -pi/2 .. +pi/2
        let z = spine_base_z + ang.cos() * spine_bulge;
        let nx = ang.sin() * 0.72;
        let nz = ang.cos().max(0.25);
        let n = Vec3::new(nx, 0.0, nz).normalize();

        v.push(Vertex { pos: [x, -hh, z], norm: n.to_array() });
        v.push(Vertex { pos: [x, hh, z], norm: n.to_array() });
    }
    for i in 0..segs {
        let a = base_spine + i * 2;
        let b = a + 2;
        let c = a + 3;
        let d = a + 1;
        idx.extend_from_slice(&[a, b, c, a, c, d]);
    }

    // 2) Left, right, back, top, bottom flat faces meeting the curved spine cleanly
    // Right (+X)
    push_quad(&mut v, &mut idx, Vec3::new(hw, -hh, spine_base_z), Vec3::new(hw, -hh, back_z), Vec3::new(hw, hh, back_z), Vec3::new(hw, hh, spine_base_z));
    // Left (-X)
    push_quad(&mut v, &mut idx, Vec3::new(-hw, -hh, back_z), Vec3::new(-hw, -hh, spine_base_z), Vec3::new(-hw, hh, spine_base_z), Vec3::new(-hw, hh, back_z));
    // Back (-Z)
    push_quad(&mut v, &mut idx, Vec3::new(hw, -hh, back_z), Vec3::new(-hw, -hh, back_z), Vec3::new(-hw, hh, back_z), Vec3::new(hw, hh, back_z));
    // Top (+Y) main rect + fan cap under curved spine
    push_quad(&mut v, &mut idx, Vec3::new(-hw, hh, spine_base_z), Vec3::new(hw, hh, spine_base_z), Vec3::new(hw, hh, back_z), Vec3::new(-hw, hh, back_z));
    // Bottom (-Y)
    push_quad(&mut v, &mut idx, Vec3::new(-hw, -hh, back_z), Vec3::new(hw, -hh, back_z), Vec3::new(hw, -hh, spine_base_z), Vec3::new(-hw, -hh, spine_base_z));

    for i in 0..segs {
        let t0 = i as f32 / segs as f32;
        let t1 = (i + 1) as f32 / segs as f32;
        let x0 = -hw + t0 * (2.0 * hw);
        let x1 = -hw + t1 * (2.0 * hw);
        let z0 = spine_base_z + ((t0 - 0.5) * std::f32::consts::PI).cos() * spine_bulge;
        let z1 = spine_base_z + ((t1 - 0.5) * std::f32::consts::PI).cos() * spine_bulge;
        push_tri(&mut v, &mut idx, Vec3::new(0.0, hh, spine_base_z), Vec3::new(x0, hh, z0), Vec3::new(x1, hh, z1));
        push_tri(&mut v, &mut idx, Vec3::new(0.0, -hh, spine_base_z), Vec3::new(x1, -hh, z1), Vec3::new(x0, -hh, z0));
    }

    MeshData { vertices: v, indices: idx }
}

fn make_lathe(rings: &[(f32, f32)], segs: u32, cap_top: bool, cap_bottom: bool) -> MeshData {
    let mut v = Vec::new();
    let mut idxs = Vec::new();

    for seg in 0..segs {
        let a0 = (seg as f32 / segs as f32) * std::f32::consts::TAU;
        let a1 = ((seg + 1) as f32 / segs as f32) * std::f32::consts::TAU;
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());

        for r_idx in 0..(rings.len() - 1) {
            let (y0, rad0) = rings[r_idx];
            let (y1, rad1) = rings[r_idx + 1];
            let p00 = Vec3::new(c0 * rad0, y0, s0 * rad0);
            let p10 = Vec3::new(c1 * rad0, y0, s1 * rad0);
            let p11 = Vec3::new(c1 * rad1, y1, s1 * rad1);
            let p01 = Vec3::new(c0 * rad1, y1, s0 * rad1);

            let dy = y1 - y0;
            let dr = rad0 - rad1;
            let len = (dy * dy + dr * dr).sqrt().max(1e-5);
            let n_y = dr / len;
            let n_r = dy / len;

            let n0 = Vec3::new(c0 * n_r, n_y, s0 * n_r).normalize();
            let n1 = Vec3::new(c1 * n_r, n_y, s1 * n_r).normalize();

            let base = v.len() as u32;
            v.push(Vertex { pos: p00.to_array(), norm: n0.to_array() });
            v.push(Vertex { pos: p10.to_array(), norm: n1.to_array() });
            v.push(Vertex { pos: p11.to_array(), norm: n1.to_array() });
            v.push(Vertex { pos: p01.to_array(), norm: n0.to_array() });
            idxs.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }

        if cap_top {
            let (yt, rt) = *rings.last().unwrap();
            let base_t = v.len() as u32;
            v.push(Vertex { pos: [0.0, yt, 0.0], norm: [0.0, 1.0, 0.0] });
            v.push(Vertex { pos: [c1 * rt, yt, s1 * rt], norm: [0.0, 1.0, 0.0] });
            v.push(Vertex { pos: [c0 * rt, yt, s0 * rt], norm: [0.0, 1.0, 0.0] });
            idxs.extend_from_slice(&[base_t, base_t + 1, base_t + 2]);
        }
        if cap_bottom {
            let (yb, rb) = rings[0];
            let base_b = v.len() as u32;
            v.push(Vertex { pos: [0.0, yb, 0.0], norm: [0.0, -1.0, 0.0] });
            v.push(Vertex { pos: [c0 * rb, yb, s0 * rb], norm: [0.0, -1.0, 0.0] });
            v.push(Vertex { pos: [c1 * rb, yb, s1 * rb], norm: [0.0, -1.0, 0.0] });
            idxs.extend_from_slice(&[base_b, base_b + 1, base_b + 2]);
        }
    }

    MeshData { vertices: v, indices: idxs }
}
