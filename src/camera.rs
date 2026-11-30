use glam::{Mat4, Vec2, Vec3, Vec4};

pub const MAT_TOP_Y: f32 = 0.034;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraPreset {
    Overview,
    Shelves,
    Desk,
}

pub struct StudioCamera {
    pub eye: Vec3,
    pub target_eye: Vec3,
    pub look_at: Vec3,
    pub target_look_at: Vec3,
    pub zoom_offset: f32,
    pub target_zoom_offset: f32,
    pub fov_y: f32,
    pub preset: CameraPreset,
}

impl StudioCamera {
    pub fn new() -> Self {
        let mut cam = Self {
            eye: Vec3::new(0.0, 4.4, 11.2),
            target_eye: Vec3::new(0.0, 4.4, 11.2),
            look_at: Vec3::new(0.0, 0.65, -0.15),
            target_look_at: Vec3::new(0.0, 0.65, -0.15),
            zoom_offset: 0.0,
            target_zoom_offset: 0.0,
            fov_y: 48.0_f32.to_radians(),
            preset: CameraPreset::Overview,
        };
        cam.set_preset(CameraPreset::Overview);
        cam.eye = cam.target_eye;
        cam.look_at = cam.target_look_at;
        cam
    }

    pub fn set_preset(&mut self, preset: CameraPreset) {
        self.preset = preset;
        self.target_zoom_offset = 0.0;
        match preset {
            // Fixed ergonomic architectural composition showing full desk + all 3 wall shelves
            CameraPreset::Overview => {
                self.target_eye = Vec3::new(0.0, 4.4, 11.2);
                self.target_look_at = Vec3::new(0.0, 0.65, -0.15);
            }
            // Closer eye-level focus on the 3 wall-mounted folder shelves
            CameraPreset::Shelves => {
                self.target_eye = Vec3::new(0.0, 3.65, 5.15);
                self.target_look_at = Vec3::new(0.0, 3.25, -2.55);
            }
            // Steeper ergonomic focus on files resting on the desk mat
            CameraPreset::Desk => {
                self.target_eye = Vec3::new(0.0, 5.45, 5.10);
                self.target_look_at = Vec3::new(0.0, 0.05, 0.15);
            }
        }
    }

    pub fn zoom(&mut self, delta: f32) {
        self.target_zoom_offset = (self.target_zoom_offset + delta).clamp(-2.8, 2.8);
    }

    pub fn update(&mut self, dt: f32) {
        let k = 1.0 - (-9.5 * dt).exp();
        self.eye = self.eye.lerp(self.target_eye, k);
        self.look_at = self.look_at.lerp(self.target_look_at, k);
        self.zoom_offset += (self.target_zoom_offset - self.zoom_offset) * k;
    }

    pub fn current_eye(&self) -> Vec3 {
        let dir = (self.eye - self.look_at).normalize_or_zero();
        self.eye + dir * self.zoom_offset
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.current_eye(), self.look_at, Vec3::Y)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y, aspect.max(0.1), 0.2, 120.0)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    pub fn screen_ray(&self, screen_pos: Vec2, logical_size: Vec2) -> (Vec3, Vec3) {
        let aspect = logical_size.x / logical_size.y.max(1.0);
        let inv_vp = self.view_proj(aspect).inverse();
        let nx = (screen_pos.x / logical_size.x) * 2.0 - 1.0;
        let ny = 1.0 - (screen_pos.y / logical_size.y) * 2.0;

        let p0h = inv_vp * Vec4::new(nx, ny, 0.0, 1.0);
        let p1h = inv_vp * Vec4::new(nx, ny, 1.0, 1.0);
        let p0 = p0h.truncate() / p0h.w;
        let p1 = p1h.truncate() / p1h.w;
        (p0, (p1 - p0).normalize_or_zero())
    }

    pub fn project_to_screen(&self, world: Vec3, logical_size: Vec2) -> Option<(Vec2, f32)> {
        let aspect = logical_size.x / logical_size.y.max(1.0);
        let vp = self.view_proj(aspect);
        let clip = vp * Vec4::new(world.x, world.y, world.z, 1.0);
        if clip.w <= 0.1 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.x < -1.15 || ndc.x > 1.15 || ndc.y < -1.15 || ndc.y > 1.15 {
            return None;
        }
        let sx = (ndc.x * 0.5 + 0.5) * logical_size.x;
        let sy = (1.0 - (ndc.y * 0.5 + 0.5)) * logical_size.y;
        Some((Vec2::new(sx, sy), clip.w))
    }

    pub fn screen_to_desk_plane(&self, screen_pos: Vec2, logical_size: Vec2) -> Option<Vec3> {
        let (ro, rd) = self.screen_ray(screen_pos, logical_size);
        if rd.y.abs() < 1e-5 {
            return None;
        }
        let t = (MAT_TOP_Y - ro.y) / rd.y;
        if t <= 0.0 {
            return None;
        }
        Some(ro + rd * t)
    }

    /// Intersect the cursor ray with a vertical plane of constant Z (shelf row).
    pub fn screen_to_z_plane(&self, screen_pos: Vec2, logical_size: Vec2, plane_z: f32) -> Option<Vec3> {
        let (ro, rd) = self.screen_ray(screen_pos, logical_size);
        if rd.z.abs() < 1e-5 {
            return None;
        }
        let t = (plane_z - ro.z) / rd.z;
        if t <= 0.0 {
            return None;
        }
        Some(ro + rd * t)
    }
}

/// Exact 3D Ray-AABB intersection (returns nearest hit distance t > 0).
pub fn ray_aabb(ro: Vec3, rd: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;
    for axis in 0..3 {
        let o = ro[axis];
        let d = rd[axis];
        if d.abs() < 1e-6 {
            if o < min[axis] || o > max[axis] {
                return None;
            }
        } else {
            let mut t1 = (min[axis] - o) / d;
            let mut t2 = (max[axis] - o) / d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    if tmin > 0.0 {
        Some(tmin)
    } else if tmax > 0.0 {
        Some(tmax)
    } else {
        None
    }
}
