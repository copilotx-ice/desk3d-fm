#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod camera;
mod desktop_mode;
mod file_icons;
mod flip_digits;
mod fs_engine;
mod mesh;
mod renderer;
mod ui;

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{Vec2, Vec3};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorIcon, Window, WindowId};

use crate::camera::{ray_aabb, StudioCamera, MAT_TOP_Y};
use crate::fs_engine::{
    folder_slot_from_x, folder_slot_x, nearest_shelf_tier, tidy_items, DeskItem, FileKind, FsEngine,
    BINDER_STEP_X, FILE_ICON_SCALE, FOLDERS_PER_SHELF, SHELF_Y, SHELF_Z,
};
use crate::renderer::{
    DeskMaterial, DeskRenderer, RenderStateInfo, LAMP_BASE_POS, LAMP_WRIST_POS, POLAROID_POS,
    TRASH_POS, WALL_SWITCH_POS,
};
use crate::ui::{configure_style, draw_hud, install_cjk_fonts, UiAction};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InteractiveProp {
    WallSwitch,
    LampShade,
    LampBaseSwitch,
    Polaroid,
    Clock,
    TrashBin,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SavedDeskProps { lamp: [f32; 3], clock: [f32; 3], photo: [f32; 3], trash: [f32; 3] }

fn desk_props_path() -> Option<PathBuf> {
    dirs::config_dir().map(|p| p.join("desk3d-fm").join("desk_props.json"))
}

fn load_desk_props() -> Option<SavedDeskProps> {
    let path = desk_props_path()?;
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

#[derive(Clone, Copy)]
struct PropDrag {
    prop: InteractiveProp,
    start_px: Vec2,
    offset: Vec2,
    moved: bool,
}

fn polaroid_config_path() -> Option<PathBuf> {
    dirs::config_dir().map(|d| d.join("desk3d-fm").join("polaroid.txt"))
}

fn load_saved_polaroid_path() -> Option<PathBuf> {
    let cfg = polaroid_config_path()?;
    let raw = std::fs::read_to_string(cfg).ok()?;
    let p = PathBuf::from(raw.trim());
    if p.is_file() {
        Some(p)
    } else {
        None
    }
}

fn save_polaroid_path(path: &std::path::Path) {
    if let Some(cfg) = polaroid_config_path() {
        if let Some(parent) = cfg.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(cfg, path.to_string_lossy().as_bytes());
    }
}

fn pick_photo_native() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("osascript")
            .args([
                "-e",
                r#"POSIX path of (choose file with prompt "选择一张拍立得照片 (PNG/JPG/WEBP)" of type {"public.image"})"#,
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(PathBuf::from(s))
        }
    }
    #[cfg(target_os = "windows")]
    {
        let script = r#"
Add-Type -AssemblyName System.Windows.Forms
$dlg = New-Object System.Windows.Forms.OpenFileDialog
$dlg.Title = '选择一张拍立得照片'
$dlg.Filter = 'Images (*.png;*.jpg;*.jpeg;*.webp)|*.png;*.jpg;*.jpeg;*.webp|All Files (*.*)|*.*'
if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Out.Write($dlg.FileName)
}
"#;
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-STA", "-Command", script])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(PathBuf::from(s))
        }
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        let out = std::process::Command::new("zenity")
            .args([
                "--file-selection",
                "--title=选择一张拍立得照片",
                "--file-filter=Images | *.png *.jpg *.jpeg *.webp",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(PathBuf::from(s))
        }
    }
}

struct DragState {
    item_idx: usize,
    off_x: f32,
    off_z: f32,
    start_px: Vec2,
    last_x: f32,
    last_z: f32,
    moved: bool,
    over_folder_id: Option<String>,
    over_trash: bool,
    /// Folder being reordered along the wall shelves, rather than a file on the desk.
    shelf_drag: bool,
    home_tx: f32,
    home_tier: Option<usize>,
    home_base_y: f32,
}

struct GpuSession {
    surface: wgpu::Surface<'static>,
    adapter: wgpu::Adapter,
}

fn gpu_backend_candidates() -> Vec<wgpu::Backends> {
    if let Some(from_env) = wgpu::Backends::from_env() {
        return vec![from_env];
    }
    if cfg!(target_os = "windows") {
        // wgpu's default set includes OpenGL and often prefers NVIDIA's Vulkan ICD.
        // Both live in nvoglv64.dll and access-violate on this MSAA HDR path.
        // DX12 is the stable Windows backend; Vulkan is only a fallback.
        vec![wgpu::Backends::DX12, wgpu::Backends::VULKAN]
    } else {
        vec![wgpu::Backends::PRIMARY]
    }
}

fn open_gpu_session(window: Arc<Window>) -> GpuSession {
    let mut errors = Vec::new();
    for backends in gpu_backend_candidates() {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let surface = match instance.create_surface(window.clone()) {
            Ok(surface) => surface,
            Err(err) => {
                errors.push(format!("{backends:?}: create surface: {err}"));
                continue;
            }
        };
        match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        })) {
            Some(adapter) => return GpuSession { surface, adapter },
            None => errors.push(format!("{backends:?}: no compatible adapter")),
        }
    }
    panic!(
        "find compatible GPU adapter ({})",
        if errors.is_empty() {
            "no backends".to_string()
        } else {
            errors.join("; ")
        }
    );
}

struct GpuApp {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: DeskRenderer,

    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    fs: FsEngine,
    items: Vec<DeskItem>,
    pending_scan: Option<Receiver<Result<Vec<DeskItem>, String>>>,
    pending_photo: Option<Receiver<Option<PathBuf>>>,
    camera: StudioCamera,
    material: DeskMaterial,
    lamp_on: f32,
    target_lamp: f32,
    room_light_on: f32,
    target_room_light: f32,
    lamp_aim: Vec3,
    target_lamp_aim: Vec3,
    lamp_base_pos: Vec3,
    clock_pos: Vec3,
    polaroid_pos: Vec3,
    trash_pos: Vec3,
    prop_drag: Option<PropDrag>,
    dragging_lamp: bool,
    lamp_drag_start_px: Vec2,
    lamp_drag_last_px: Vec2,
    lamp_drag_moved: bool,
    lamp_hover: bool,
    switch_hover: bool,
    polaroid_hover: bool,
    desktop_mode: bool,
    screen_idx: usize,
    menu_open: bool,
    show_file_names: bool,
    should_quit: bool,
    search_query: String,

    cursor_logical: Vec2,
    hovered_id: Option<String>,
    selected_id: Option<String>,
    drag_obj: Option<DragState>,
    last_click: Option<(String, Instant)>,

    toast: Option<(String, Instant)>,
    start_time: Instant,
    last_frame: Instant,
    last_input: Instant,
}

impl GpuApp {
    fn new(window: Arc<Window>) -> Self {
        // Configure system-level full-screen desktop frame BEFORE querying inner_size & creating Metal surface!
        let desktop_mode = !std::env::args().any(|a| a == "--window");
        let screen_idx = desktop_mode::default_screen_index();
        if desktop_mode {
            desktop_mode::configure_process_as_system_agent();
            let _ = desktop_mode::set_desktop_embedded_mode(&window, true, screen_idx);
        }

        let size = window.inner_size();
        let GpuSession { surface, adapter } = open_gpu_session(window.clone());

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("desk3d-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("create wgpu device");

        let caps = surface.get_capabilities(&adapter);
        let surface_format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let renderer = DeskRenderer::new(&device, &queue, surface_format, config.width, config.height);
        if let Some(saved_photo) = load_saved_polaroid_path() {
            let _ = renderer.load_polaroid_photo(&queue, &saved_photo);
        }

        let egui_ctx = egui::Context::default();
        install_cjk_fonts(&egui_ctx);
        configure_style(&egui_ctx);

        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, None, 1, false);

        let fs = FsEngine::new();
        let default_aim = Vec3::new(-0.35, 0.0, 0.25);
        let saved_props = load_desk_props();
        let mut app = Self {
            window,
            surface,
            device,
            queue,
            config,
            renderer,
            egui_ctx,
            egui_state,
            egui_renderer,
            fs,
            items: Vec::new(),
            pending_scan: None,
            pending_photo: None,
            camera: StudioCamera::new(),
            material: DeskMaterial::Walnut,
            lamp_on: 1.0,
            target_lamp: 1.0,
            room_light_on: 1.0,
            target_room_light: 1.0,
            lamp_aim: default_aim,
            target_lamp_aim: default_aim,
            lamp_base_pos: saved_props.as_ref().map(|p| Vec3::from_array(p.lamp)).unwrap_or(LAMP_BASE_POS),
            clock_pos: saved_props.as_ref().map(|p| Vec3::from_array(p.clock)).unwrap_or(Vec3::new(5.05, 0.36, -1.55)),
            polaroid_pos: saved_props.as_ref().map(|p| Vec3::from_array(p.photo)).unwrap_or(POLAROID_POS),
            trash_pos: saved_props.as_ref().map(|p| Vec3::from_array(p.trash)).unwrap_or(TRASH_POS),
            prop_drag: None,
            dragging_lamp: false,
            lamp_drag_start_px: Vec2::ZERO,
            lamp_drag_last_px: Vec2::ZERO,
            lamp_drag_moved: false,
            lamp_hover: false,
            switch_hover: false,
            polaroid_hover: false,
            desktop_mode,
            screen_idx,
            menu_open: false,
            show_file_names: false,
            should_quit: false,
            search_query: String::new(),
            cursor_logical: Vec2::ZERO,
            hovered_id: None,
            selected_id: None,
            drag_obj: None,
            last_click: None,
            toast: None,
            start_time: Instant::now(),
            last_frame: Instant::now(),
            last_input: Instant::now(),
        };
        // Trigger non-blocking background directory scan so macOS TCC permission prompt never freezes GPU init!
        app.reload_dir(true);
        app
    }

    fn logical_size(&self) -> Vec2 {
        let sf = self.window.scale_factor() as f32;
        Vec2::new(
            (self.config.width as f32 / sf).max(1.0),
            (self.config.height as f32 / sf).max(1.0),
        )
    }

    fn show_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    fn reload_dir(&mut self, drop_anim: bool) {
        self.selected_id = None;
        self.hovered_id = None;
        self.drag_obj = None;
        let dir = self.fs.current_dir.clone();
        let show_hidden = self.fs.show_hidden;
        let layouts = self.fs.layouts.clone();
        let (tx, rx) = mpsc::channel();
        self.pending_scan = Some(rx);
        std::thread::spawn(move || {
            let tmp = FsEngine {
                current_dir: dir,
                show_hidden,
                layouts,
            };
            let _ = tx.send(tmp.scan_current(drop_anim));
        });
    }

    fn navigate_to(&mut self, dir: PathBuf) {
        if dir.is_dir() {
            self.fs.current_dir = dir;
            self.search_query.clear();
            self.reload_dir(true);
        }
    }

    fn go_up(&mut self) {
        if let Some(parent) = self.fs.current_dir.parent().map(|p| p.to_path_buf()) {
            self.navigate_to(parent);
        }
    }

    /// True 3D ray-AABB picking for interactive physical desk/wall props:
    /// right-wall global light switch, Pixar lamp shade (drag to aim!), lamp base switch, and Polaroid frame.
    fn pick_prop(&self, screen_pos: Vec2) -> Option<InteractiveProp> {
        let (ro, rd) = self.camera.screen_ray(screen_pos, self.logical_size());
        let wrist = self.lamp_base_pos + (LAMP_WRIST_POS - LAMP_BASE_POS);
        let aim_dir = (self.lamp_aim - wrist).normalize_or_zero();
        let shade_center = wrist + aim_dir * 0.42;

        let boxes = [
            (
                InteractiveProp::WallSwitch,
                WALL_SWITCH_POS - Vec3::new(0.40, 0.50, 0.22),
                WALL_SWITCH_POS + Vec3::new(0.40, 0.50, 0.22),
            ),
            (
                InteractiveProp::LampShade,
                shade_center - Vec3::splat(0.62),
                shade_center + Vec3::splat(0.62),
            ),
            (
                InteractiveProp::LampBaseSwitch,
                self.lamp_base_pos - Vec3::new(0.62, 0.05, 0.62),
                self.lamp_base_pos + Vec3::new(0.62, 0.28, 0.62),
            ),
            (
                InteractiveProp::Polaroid,
                self.polaroid_pos + Vec3::new(-0.56, 0.0, -0.28),
                self.polaroid_pos + Vec3::new(0.56, 1.32, 0.28),
            ),
            (InteractiveProp::Clock, self.clock_pos + Vec3::new(-0.88, -0.46, -0.40), self.clock_pos + Vec3::new(0.88, 0.46, 0.40)),
            (InteractiveProp::TrashBin, self.trash_pos - Vec3::new(0.55, 0.0, 0.55), self.trash_pos + Vec3::new(0.55, 1.0, 0.55)),
        ];

        let mut best: Option<(InteractiveProp, f32)> = None;
        for (prop, bmin, bmax) in boxes {
            if let Some(t) = ray_aabb(ro, rd, bmin, bmax) {
                if best.map(|b| t < b.1).unwrap_or(true) {
                    best = Some((prop, t));
                }
            }
        }
        best.map(|b| b.0)
    }

    fn toggle_lamp(&mut self) {
        self.target_lamp = if self.target_lamp > 0.5 { 0.0 } else { 1.0 };
        self.show_toast(if self.target_lamp > 0.5 {
            "皮克斯自然光台灯已开启（可拖动灯罩转向）"
        } else {
            "皮克斯台灯已关闭"
        });
    }

    fn save_desk_props(&self) {
        if let Some(path) = desk_props_path() {
            if let Some(parent) = path.parent() { let _ = std::fs::create_dir_all(parent); }
            let saved = SavedDeskProps {
                lamp: self.lamp_base_pos.to_array(), clock: self.clock_pos.to_array(),
                photo: self.polaroid_pos.to_array(), trash: self.trash_pos.to_array(),
            };
            if let Ok(bytes) = serde_json::to_vec(&saved) { let _ = std::fs::write(path, bytes); }
        }
    }

    fn toggle_room_light(&mut self) {
        self.target_room_light = if self.target_room_light > 0.5 { 0.0 } else { 1.0 };
        self.show_toast(if self.target_room_light > 0.5 {
            "全局室光已开启"
        } else {
            "全局室光已关闭（书架灯带与台灯保持照明）"
        });
    }

    fn spawn_photo_picker(&mut self) {
        if self.pending_photo.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.pending_photo = Some(rx);
        self.show_toast("请选择一张本地照片放入拍立得镜框...");
        std::thread::spawn(move || {
            let _ = tx.send(pick_photo_native());
        });
    }

    /// True 3D ray-AABB picking across BOTH wall-shelf folders and desk files!
    fn pick_item(&self, screen_pos: Vec2, exclude_idx: Option<usize>, folders_only: bool) -> Option<usize> {
        let (ro, rd) = self.camera.screen_ray(screen_pos, self.logical_size());
        let mut best: Option<(usize, f32)> = None;
        for (i, item) in self.items.iter().enumerate() {
            if exclude_idx == Some(i) {
                continue;
            }
            if folders_only && item.kind != FileKind::Dir {
                continue;
            }
            let (bmin, bmax) = item.world_aabb();
            if let Some(t) = ray_aabb(ro, rd, bmin, bmax) {
                if best.map(|b| t < b.1).unwrap_or(true) {
                    best = Some((i, t));
                }
            }
        }
        best.map(|b| b.0)
    }

    fn open_item_by_id(&mut self, id: &str) {
        let Some(item) = self.items.iter().find(|it| it.id == id).cloned() else {
            return;
        };
        if item.kind == FileKind::Dir {
            self.navigate_to(item.path);
            self.show_toast(format!("已进入「{}」", item.name));
        } else if let Err(e) = self.fs.open_item(&item.path) {
            self.show_toast(e);
        } else {
            self.show_toast(format!("已打开 {}", item.name));
        }
    }

    fn trash_item_by_id(&mut self, id: &str) {
        let Some(item) = self.items.iter().find(|it| it.id == id).cloned() else {
            return;
        };
        match self.fs.trash_item(&item.path) {
            Ok(()) => {
                self.reload_dir(false);
                self.show_toast(format!("已移入系统废纸篓: {}", item.name));
            }
            Err(e) => self.show_toast(e),
        }
    }

    fn handle_ui_actions(&mut self, actions: Vec<UiAction>) {
        for act in actions {
            match act {
                UiAction::Navigate(p) => self.navigate_to(p),
                UiAction::GoUp => self.go_up(),
                UiAction::SetMaterial(m) => self.material = m,
                UiAction::ToggleLamp => self.toggle_lamp(),
                UiAction::ToggleRoomLight => self.toggle_room_light(),
                UiAction::PickPolaroidPhoto => self.spawn_photo_picker(),
                UiAction::ToggleDesktopMode => {
                    let next = !self.desktop_mode;
                    match desktop_mode::set_desktop_embedded_mode(&self.window, next, self.screen_idx) {
                        Ok(()) => {
                            self.desktop_mode = next;
                            self.show_toast(if next {
                                "已嵌入系统桌面层（所有普通窗口浮于上方）"
                            } else {
                                "已恢复普通窗口模式"
                            });
                        }
                        Err(e) => self.show_toast(e),
                    }
                }
                UiAction::CycleScreen => {
                    let cnt = desktop_mode::screen_count();
                    self.screen_idx = (self.screen_idx + 1) % cnt.max(1);
                    if let Err(e) = desktop_mode::set_desktop_embedded_mode(&self.window, true, self.screen_idx) {
                        self.show_toast(e);
                    } else {
                        self.show_toast(format!("已切换至显示器 #{}", self.screen_idx + 1));
                    }
                }
                UiAction::SetCameraPreset(p) => self.camera.set_preset(p),
                UiAction::TidyDesk => {
                    tidy_items(&mut self.items);
                    for it in &self.items {
                        let tier = if it.kind == FileKind::Dir { it.shelf_tier.map(|t| t as u8) } else { None };
                        self.fs.layouts.set(&self.fs.current_dir, &it.name, it.tx, it.tz, it.rot, tier);
                    }
                    self.fs.layouts.save();
                    self.show_toast("书架与桌面已整理完毕");
                }
                UiAction::NewFolder => match self.fs.create_folder("新建文件夹") {
                    Ok(p) => {
                        self.reload_dir(false);
                        self.show_toast(format!(
                            "已在书架新增: {}",
                            p.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    Err(e) => self.show_toast(e),
                },
                UiAction::Refresh => {
                    self.reload_dir(false);
                    self.show_toast("已刷新当前目录");
                }
                UiAction::OpenSelected => {
                    if let Some(id) = self.selected_id.clone() {
                        self.open_item_by_id(&id);
                    }
                }
                UiAction::TrashSelected => {
                    if let Some(id) = self.selected_id.clone() {
                        self.trash_item_by_id(&id);
                    }
                }
                UiAction::ClearSelection => self.selected_id = None,
                UiAction::QuitApp => self.should_quit = true,
            }
        }
    }

    fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.config.width = new_size.width;
        self.config.height = new_size.height;
        self.surface.configure(&self.device, &self.config);
        self.renderer.resize(&self.device, new_size.width, new_size.height);
    }

    fn handle_pointer_down(&mut self, button: MouseButton) {
        if button != MouseButton::Left {
            return;
        }
        // Check physical interactive props first (wall light switch, steerable lamp shade, lamp base switch, Polaroid frame)
        if let Some(prop) = self.pick_prop(self.cursor_logical) {
            match prop {
                InteractiveProp::WallSwitch => {
                    self.toggle_room_light();
                    return;
                }
                InteractiveProp::LampBaseSwitch => {
                    if let Some(pt) = self.camera.screen_to_desk_plane(self.cursor_logical, self.logical_size()) {
                        self.prop_drag = Some(PropDrag {
                            prop, start_px: self.cursor_logical,
                            offset: Vec2::new(self.lamp_base_pos.x - pt.x, self.lamp_base_pos.z - pt.z), moved: false,
                        });
                    }
                    return;
                }
                InteractiveProp::LampShade => {
                    self.dragging_lamp = true;
                    self.lamp_drag_start_px = self.cursor_logical;
                    self.lamp_drag_last_px = self.cursor_logical;
                    self.lamp_drag_moved = false;
                    self.window.set_cursor(CursorIcon::Grabbing);
                    return;
                }
                InteractiveProp::Polaroid => {
                    if let Some(pt) = self.camera.screen_to_desk_plane(self.cursor_logical, self.logical_size()) {
                        self.prop_drag = Some(PropDrag {
                            prop, start_px: self.cursor_logical,
                            offset: Vec2::new(self.polaroid_pos.x - pt.x, self.polaroid_pos.z - pt.z), moved: false,
                        });
                    }
                    return;
                }
                InteractiveProp::Clock | InteractiveProp::TrashBin => {
                    if let Some(pt) = self.camera.screen_to_desk_plane(self.cursor_logical, self.logical_size()) {
                        let origin = if prop == InteractiveProp::Clock { self.clock_pos } else { self.trash_pos };
                        self.prop_drag = Some(PropDrag {
                            prop, start_px: self.cursor_logical,
                            offset: Vec2::new(origin.x - pt.x, origin.z - pt.z), moved: false,
                        });
                    }
                    self.window.set_cursor(CursorIcon::Grabbing);
                    return;
                }
            }
        }

        let Some(idx) = self.pick_item(self.cursor_logical, None, false) else {
            self.selected_id = None;
            return;
        };

        // Shelf folders can be dragged onto another slot to swap. A click that doesn't
        // move still selects, and a double-click opens the folder.
        if self.items[idx].kind == FileKind::Dir {
            let it = &self.items[idx];
            self.drag_obj = Some(DragState {
                item_idx: idx,
                off_x: 0.0,
                off_z: 0.0,
                start_px: self.cursor_logical,
                last_x: it.x,
                last_z: it.z,
                moved: false,
                over_folder_id: None,
                over_trash: false,
                shelf_drag: true,
                home_tx: it.tx,
                home_tier: it.shelf_tier,
                home_base_y: it.base_y,
            });
            self.selected_id = Some(it.id.clone());
            self.window.set_cursor(CursorIcon::Grabbing);
            return;
        }

        if let Some(pt) = self.camera.screen_to_desk_plane(self.cursor_logical, self.logical_size()) {
            let it = &self.items[idx];
            self.drag_obj = Some(DragState {
                item_idx: idx,
                off_x: it.x - pt.x,
                off_z: it.z - pt.z,
                start_px: self.cursor_logical,
                last_x: it.x,
                last_z: it.z,
                moved: false,
                over_folder_id: None,
                over_trash: false,
                shelf_drag: false,
                home_tx: it.tx,
                home_tier: None,
                home_base_y: it.base_y,
            });
            self.window.set_cursor(CursorIcon::Grabbing);
        }
    }

    fn handle_pointer_move(&mut self, pos_logical: Vec2) {
        self.cursor_logical = pos_logical;

        if let Some(mut drag) = self.prop_drag.take() {
            if (pos_logical - drag.start_px).length() > 5.0 { drag.moved = true; }
            if drag.moved {
                if let Some(pt) = self.camera.screen_to_desk_plane(pos_logical, self.logical_size()) {
                    let nx = (pt.x + drag.offset.x).clamp(-5.0, 5.0);
                    let nz = (pt.z + drag.offset.y).clamp(-2.5, 2.35);
                    let next = Vec3::new(nx, 0.0, nz);
                    match drag.prop {
                        InteractiveProp::LampBaseSwitch => {
                            let delta = next - self.lamp_base_pos;
                            self.lamp_base_pos = next;
                            self.lamp_aim += delta;
                            self.target_lamp_aim += delta;
                        }
                        InteractiveProp::Clock => self.clock_pos = Vec3::new(nx, 0.36, nz),
                        InteractiveProp::Polaroid => self.polaroid_pos = next,
                        InteractiveProp::TrashBin => self.trash_pos = next,
                        _ => {}
                    }
                }
            }
            self.prop_drag = Some(drag);
            return;
        }

        // Dragging the Pixar Luxo lamp shade steers the natural-light spotlight across the desk in real time!
        if self.dragging_lamp {
            if (pos_logical - self.lamp_drag_start_px).length() > 4.0 {
                self.lamp_drag_moved = true;
            }
            if self.lamp_drag_moved {
                if self.target_lamp < 0.5 {
                    self.target_lamp = 1.0;
                }
                let delta = pos_logical - self.lamp_drag_last_px;
                self.lamp_drag_last_px = pos_logical;
                let eye_distance = self.camera.current_eye().distance(self.target_lamp_aim);
                let units = 2.0 * eye_distance * (self.camera.fov_y * 0.5).tan()
                    / self.logical_size().y.max(1.0);
                self.target_lamp_aim.x = (self.target_lamp_aim.x + delta.x * units).clamp(-5.8, 5.8);
                self.target_lamp_aim.z = (self.target_lamp_aim.z + delta.y * units * 1.5).clamp(-3.1, 2.6);
            }
            self.lamp_hover = true;
            self.switch_hover = false;
            self.polaroid_hover = false;
            return;
        }

        if let Some(mut d) = self.drag_obj.take() {
            if (pos_logical - d.start_px).length() > 5.0 {
                d.moved = true;
            }
            if d.moved && d.shelf_drag {
                if let Some(hit) = self.camera.screen_to_z_plane(pos_logical, self.logical_size(), SHELF_Z + 0.35) {
                    let tier = nearest_shelf_tier(hit.y);
                    let max_x = folder_slot_x(FOLDERS_PER_SHELF - 1);
                    let x = hit.x.clamp(folder_slot_x(0), max_x);
                    if let Some(item) = self.items.get_mut(d.item_idx) {
                        item.tx = x;
                        item.tz = SHELF_Z + 0.72;
                        item.ty = 0.08;
                        item.shelf_tier = Some(tier);
                        item.base_y = SHELF_Y[tier];
                    }
                    d.over_folder_id = self.pick_item(pos_logical, Some(d.item_idx), true).and_then(|i| {
                        self.items.get(i).map(|it| it.id.clone())
                    });
                    d.over_trash = false;
                }
            } else if d.moved {
                // First check if the user is aiming the dragged file directly at a WALL-SHELF FOLDER!
                if let Some(f_idx) = self.pick_item(pos_logical, Some(d.item_idx), true) {
                    let fx = self.items[f_idx].x;
                    let fy = self.items[f_idx].base_y + 0.45 - MAT_TOP_Y;
                    let fz = self.items[f_idx].z + 0.92;
                    let fid = self.items[f_idx].id.clone();
                    if let Some(item) = self.items.get_mut(d.item_idx) {
                        item.tx = fx;
                        item.ty = fy;
                        item.tz = fz;
                        item.tilt_x = 0.0;
                        item.tilt_z = 0.0;
                    }
                    d.over_folder_id = Some(fid);
                    d.over_trash = false;
                } else if let Some(pt) = self.camera.screen_to_desk_plane(pos_logical, self.logical_size()) {
                    let nx = (pt.x + d.off_x).clamp(-4.8, 4.9);
                    let nz = (pt.z + d.off_z).clamp(-1.85, 2.25);
                    if let Some(item) = self.items.get_mut(d.item_idx) {
                        item.tilt_z = (-(nx - d.last_x) * 0.85).clamp(-0.28, 0.28);
                        item.tilt_x = ((nz - d.last_z) * 0.85).clamp(-0.28, 0.28);
                        item.tx = nx;
                        item.tz = nz;
                        item.ty = 0.42 * FILE_ICON_SCALE;
                    }
                    d.last_x = nx;
                    d.last_z = nz;
                    d.over_folder_id = None;
                    d.over_trash = Vec2::new(nx - self.trash_pos.x, nz - self.trash_pos.z).length() < 1.05;
                }
            }
            self.drag_obj = Some(d);
            return;
        }

        let prop = self.pick_prop(pos_logical);
        self.lamp_hover = matches!(prop, Some(InteractiveProp::LampShade | InteractiveProp::LampBaseSwitch));
        self.switch_hover = prop == Some(InteractiveProp::WallSwitch);
        self.polaroid_hover = prop == Some(InteractiveProp::Polaroid);

        if let Some(p) = prop {
            self.hovered_id = None;
            self.window.set_cursor(match p {
                InteractiveProp::LampShade => CursorIcon::Grab,
                InteractiveProp::Clock | InteractiveProp::TrashBin => CursorIcon::Grab,
                InteractiveProp::WallSwitch | InteractiveProp::LampBaseSwitch | InteractiveProp::Polaroid => {
                    CursorIcon::Pointer
                }
            });
            return;
        }

        let hit = self.pick_item(pos_logical, None, false);
        self.hovered_id = hit.and_then(|i| self.items.get(i).map(|it| it.id.clone()));
        self.window.set_cursor(match hit.and_then(|i| self.items.get(i)) {
            Some(it) if it.kind == FileKind::Dir => CursorIcon::Grab,
            Some(_) => CursorIcon::Grab,
            None => CursorIcon::Default,
        });
    }

    fn persist_folder_slot(&mut self, idx: usize) {
        let Some(item) = self.items.get(idx) else {
            return;
        };
        let Some(tier) = item.shelf_tier else {
            return;
        };
        self.fs.layouts.set(
            &self.fs.current_dir,
            &item.name,
            item.tx,
            SHELF_Z,
            0.0,
            Some(tier as u8),
        );
    }

    fn swap_folder_slots(&mut self, idx: usize, other: usize, home_tx: f32, home_tier: Option<usize>, home_base_y: f32) {
        let other_tx = self.items[other].tx;
        let other_tier = self.items[other].shelf_tier;
        let other_base = self.items[other].base_y;
        if let Some(item) = self.items.get_mut(other) {
            item.tx = home_tx;
            item.tz = SHELF_Z;
            item.ty = 0.0;
            item.shelf_tier = home_tier;
            item.base_y = home_base_y;
        }
        if let Some(item) = self.items.get_mut(idx) {
            item.tx = other_tx;
            item.tz = SHELF_Z;
            item.ty = 0.0;
            item.tilt_x = 0.0;
            item.tilt_z = 0.0;
            item.shelf_tier = other_tier;
            item.base_y = other_base;
        }
        self.persist_folder_slot(idx);
        self.persist_folder_slot(other);
        self.fs.layouts.save();
    }

    fn finish_shelf_drag(&mut self, d: DragState) {
        let idx = d.item_idx;
        if !d.moved {
            if let Some(item) = self.items.get(idx).cloned() {
                let now = Instant::now();
                let is_dbl = self
                    .last_click
                    .as_ref()
                    .map(|(lid, t)| lid == &item.id && now.duration_since(*t).as_millis() < 360)
                    .unwrap_or(false);
                if is_dbl {
                    self.last_click = None;
                    self.open_item_by_id(&item.id);
                } else {
                    self.selected_id = Some(item.id.clone());
                    self.last_click = Some((item.id, now));
                }
            }
            return;
        }

        let Some(src_id) = self.items.get(idx).map(|it| it.id.clone()) else {
            return;
        };
        if let Some(folder_id) = d.over_folder_id.clone() {
            if folder_id != src_id {
                if let Some(j) = self.items.iter().position(|it| it.id == folder_id) {
                    self.swap_folder_slots(idx, j, d.home_tx, d.home_tier, d.home_base_y);
                    self.show_toast("已交换书架位置");
                    return;
                }
            }
        }

        let tier = self.items[idx].shelf_tier.unwrap_or(0);
        let dest_x = folder_slot_x(folder_slot_from_x(self.items[idx].tx));
        let occupant = self.items.iter().position(|it| {
            it.kind == FileKind::Dir
                && it.id != src_id
                && it.shelf_tier == Some(tier)
                && (it.tx - dest_x).abs() < BINDER_STEP_X * 0.45
        });
        if let Some(j) = occupant {
            self.swap_folder_slots(idx, j, d.home_tx, d.home_tier, d.home_base_y);
            self.show_toast("已交换书架位置");
            return;
        }
        if let Some(item) = self.items.get_mut(idx) {
            item.tx = dest_x;
            item.tz = SHELF_Z;
            item.ty = 0.0;
            item.tilt_x = 0.0;
            item.tilt_z = 0.0;
            item.shelf_tier = Some(tier);
            item.base_y = SHELF_Y[tier];
        }
        self.persist_folder_slot(idx);
        self.fs.layouts.save();
        self.show_toast("已调整书架位置");
    }

    fn handle_pointer_up(&mut self) {
        self.window.set_cursor(CursorIcon::Default);
        if self.dragging_lamp {
            self.dragging_lamp = false;
            if !self.lamp_drag_moved {
                self.toggle_lamp();
            }
            return;
        }
        if let Some(drag) = self.prop_drag.take() {
            self.window.set_cursor(CursorIcon::Default);
            if drag.moved { self.save_desk_props(); }
            if !drag.moved {
                if drag.prop == InteractiveProp::Polaroid { self.spawn_photo_picker(); }
                if drag.prop == InteractiveProp::LampBaseSwitch { self.toggle_lamp(); }
            }
            return;
        }
        if let Some(d) = self.drag_obj.take() {
            if d.shelf_drag {
                self.finish_shelf_drag(d);
                return;
            }
            if let Some(item) = self.items.get_mut(d.item_idx) {
                item.ty = 0.0;
                item.tilt_x = 0.0;
                item.tilt_z = 0.0;
            }
            if d.moved {
                let Some(src_item) = self.items.get(d.item_idx).cloned() else {
                    return;
                };
                if d.over_trash {
                    self.trash_item_by_id(&src_item.id);
                    return;
                }
                if let Some(folder_id) = d.over_folder_id {
                    if let Some(folder) = self.items.iter().find(|it| it.id == folder_id).cloned() {
                        match self.fs.move_into_folder(&src_item.path, &folder.path) {
                            Ok(_) => {
                                self.reload_dir(false);
                                self.show_toast(format!(
                                    "已归档 {} → 书架「{}」",
                                    src_item.name, folder.name
                                ));
                            }
                            Err(e) => self.show_toast(e),
                        }
                        return;
                    }
                }
                // Persist custom desk placement on the desk mat!
                self.fs.layouts.set(
                    &self.fs.current_dir,
                    &src_item.name,
                    src_item.tx,
                    src_item.tz,
                    src_item.rot,
                    None,
                );
                self.fs.layouts.save();
                return;
            }

            // Clean click / double-click on a desk file
            if let Some(item) = self.items.get(d.item_idx).cloned() {
                let now = Instant::now();
                let is_dbl = self
                    .last_click
                    .as_ref()
                    .map(|(lid, t)| lid == &item.id && now.duration_since(*t).as_millis() < 360)
                    .unwrap_or(false);
                if is_dbl {
                    self.last_click = None;
                    self.open_item_by_id(&item.id);
                } else {
                    self.selected_id = Some(item.id.clone());
                    self.last_click = Some((item.id, now));
                }
            }
        }
    }

    fn update_and_render(&mut self) {
        // Keep Metal swapchain & HDR targets strictly locked to actual full-screen physical pixels
        let cur_sz = self.window.inner_size();
        if cur_sz.width > 0 && cur_sz.height > 0 && (cur_sz.width != self.config.width || cur_sz.height != self.config.height) {
            self.resize(cur_sz);
        }

        // Poll completed background directory scan without blocking UI/GPU
        if let Some(rx) = &self.pending_scan {
            if let Ok(res) = rx.try_recv() {
                self.pending_scan = None;
                match res {
                    Ok(list) => {
                        self.renderer.reset_file_icons();
                        self.items = list;
                    }
                    Err(err) => self.show_toast(err),
                }
            }
        }

        // Poll completed native Polaroid photo selection dialog
        if let Some(rx) = &self.pending_photo {
            if let Ok(choice) = rx.try_recv() {
                self.pending_photo = None;
                if let Some(path) = choice {
                    match self.renderer.load_polaroid_photo(&self.queue, &path) {
                        Ok(()) => {
                            save_polaroid_path(&path);
                            let fname = path.file_name().unwrap_or_default().to_string_lossy();
                            self.show_toast(format!("已更换拍立得照片: {fname}"));
                        }
                        Err(err) => self.show_toast(err),
                    }
                }
            }
        }

        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32().clamp(0.001, 0.05);
        self.last_frame = now;

        if let Some((_, t)) = &self.toast {
            if now.duration_since(*t).as_secs_f32() > 2.8 {
                self.toast = None;
            }
        }

        self.camera.update(dt);
        let k = 1.0 - (-12.0 * dt).exp();
        self.lamp_on += (self.target_lamp - self.lamp_on) * k;
        self.room_light_on += (self.target_room_light - self.room_light_on) * k;
        let k_aim = 1.0 - (-30.0 * dt).exp();
        self.lamp_aim = self.lamp_aim.lerp(self.target_lamp_aim, k_aim);

        let dragging_idx = self.drag_obj.as_ref().map(|d| d.item_idx);
        let drag_over_folder = self
            .drag_obj
            .as_ref()
            .and_then(|d| d.over_folder_id.as_deref())
            .map(str::to_string);
        let query_low = self.search_query.trim().to_lowercase();

        for (i, item) in self.items.iter_mut().enumerate() {
            let is_drag = dragging_idx == Some(i);
            let is_hover = self.hovered_id.as_deref() == Some(item.id.as_str());
            let is_sel = self.selected_id.as_deref() == Some(item.id.as_str());
            let is_drop = drag_over_folder.as_deref() == Some(item.id.as_str());
            let is_match = !query_low.is_empty() && item.name.to_lowercase().contains(&query_low);

            if item.kind == FileKind::Dir {
                if is_drag {
                    item.x = item.tx;
                    item.z = item.tz;
                    item.y = item.ty;
                    continue;
                }
                // Wall-shelf folder slides smoothly FORWARD out of the shelf on hover/select/drop/search!
                let pull_out: f32 = if is_drop || is_match {
                    0.42
                } else if is_sel {
                    0.34
                } else if is_hover {
                    0.26
                } else {
                    0.0
                };
                let target_z = SHELF_Z + pull_out;
                item.x += (item.tx - item.x) * (1.0 - (-14.0 * dt).exp());
                item.z += (target_z - item.z) * (1.0 - (-14.0 * dt).exp());
                item.y += (0.0 - item.y) * (1.0 - (-14.0 * dt).exp());
            } else {
                let hover_lift: f32 = if !is_drag && is_hover { 0.06 * FILE_ICON_SCALE } else { 0.0 };
                let sel_lift: f32 = if !is_drag && is_sel { 0.10 * FILE_ICON_SCALE } else { 0.0 };
                // Track the pointer directly while held; easing here made dragged
                // desktop items visibly trail behind the cursor on busy GPUs.
                if is_drag {
                    item.x = item.tx;
                    item.z = item.tz;
                } else {
                    item.x += (item.tx - item.x) * (1.0 - (-16.0 * dt).exp());
                    item.z += (item.tz - item.z) * (1.0 - (-16.0 * dt).exp());
                }
                let target_y = item.ty + hover_lift.max(sel_lift);
                item.y += (target_y - item.y) * (1.0 - (-14.0 * dt).exp());
                if !is_drag {
                    item.tilt_x *= 0.82;
                    item.tilt_z *= 0.82;
                }
            }
        }

        let output = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            Err(_) => return,
        };
        let target_view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("desk3d-encoder"),
            });

        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        let drag_over_trash = self.drag_obj.as_ref().map(|d| d.over_trash).unwrap_or(false);

        let info = RenderStateInfo {
            material: self.material,
            lamp_on: self.lamp_on,
            room_light_on: self.room_light_on,
            lamp_aim: self.lamp_aim,
            lamp_base_pos: self.lamp_base_pos,
            clock_pos: self.clock_pos,
            polaroid_pos: self.polaroid_pos,
            trash_pos: self.trash_pos,
            lamp_hover: self.lamp_hover,
            switch_hover: self.switch_hover,
            polaroid_hover: self.polaroid_hover,
            time: now.duration_since(self.start_time).as_secs_f32(),
            items: &self.items,
            hovered_id: self.hovered_id.as_deref(),
            selected_id: self.selected_id.as_deref(),
            drag_over_folder_id: drag_over_folder.as_deref(),
            drag_over_trash,
            search_query: &self.search_query,
        };
        self.renderer
            .render(&self.queue, &mut encoder, &target_view, &self.camera, aspect, &info);

        let raw_input = self.egui_state.take_egui_input(&self.window);
        let logical_size = self.logical_size();
        let toast_str = self.toast.as_ref().map(|(s, _)| s.as_str());
        let mut ui_actions = Vec::new();

        let full_output = self.egui_ctx.run(raw_input, |ctx| {
            ui_actions = draw_hud(
                ctx,
                logical_size,
                &self.camera,
                &self.fs.current_dir,
                &self.items,
                self.hovered_id.as_deref(),
                self.selected_id.as_deref(),
                drag_over_folder.as_deref(),
                drag_over_trash,
                self.material,
                self.target_lamp > 0.5,
                self.target_room_light > 0.5,
                self.lamp_hover,
                self.switch_hover,
                self.polaroid_hover,
                self.desktop_mode,
                &mut self.menu_open,
                &mut self.show_file_names,
                &mut self.search_query,
                toast_str,
            );
        });

        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);
        let tris = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);

        for (id, delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }

        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        self.egui_renderer
            .update_buffers(&self.device, &self.queue, &mut encoder, &tris, &screen_desc);

        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.egui_renderer
                .render(&mut rpass.forget_lifetime(), &tris, &screen_desc);
        }

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();

        if !ui_actions.is_empty() {
            self.handle_ui_actions(ui_actions);
        }
    }
}

struct AppRunner {
    app: Option<GpuApp>,
}

impl ApplicationHandler for AppRunner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.app.is_none() {
            let windowed = std::env::args().any(|a| a == "--window");
            let attrs = Window::default_attributes()
                .with_title("DESK // OS 3D")
                .with_decorations(windowed)
                .with_visible(true)
                .with_inner_size(LogicalSize::new(1360.0, 860.0));
            let win = Arc::new(event_loop.create_window(attrs).expect("create window"));
            self.app = Some(GpuApp::new(win));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(app) = self.app.as_mut() else {
            return;
        };

        if matches!(event, WindowEvent::CursorMoved { .. } | WindowEvent::MouseInput { .. }
            | WindowEvent::MouseWheel { .. } | WindowEvent::KeyboardInput { .. }
            | WindowEvent::Resized(_) | WindowEvent::CursorLeft { .. }) {
            app.last_input = Instant::now();
            app.window.request_redraw();
        }
        let resp = app.egui_state.on_window_event(&app.window, &event);
        if resp.consumed && !app.dragging_lamp {
            if matches!(event, WindowEvent::CursorMoved { .. } | WindowEvent::CursorLeft { .. }) {
                app.hovered_id = None;
            }
            app.window.request_redraw();
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(sz) => app.resize(sz),
            WindowEvent::ScaleFactorChanged { .. } => app.resize(app.window.inner_size()),
            WindowEvent::CursorLeft { .. } => app.hovered_id = None,
            WindowEvent::CursorMoved { position, .. } => {
                let sf = app.window.scale_factor() as f32;
                app.handle_pointer_move(Vec2::new(position.x as f32 / sf, position.y as f32 / sf));
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if !app.egui_ctx.wants_pointer_input() {
                    match state {
                        ElementState::Pressed => {
                            app.handle_pointer_down(button);
                            desktop_mode::enforce_desktop_z_order(&app.window, app.desktop_mode);
                        }
                        ElementState::Released => app.handle_pointer_up(),
                    }
                } else if state == ElementState::Released {
                    app.handle_pointer_up();
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !app.egui_ctx.wants_pointer_input() {
                    let dy = match delta {
                        MouseScrollDelta::LineDelta(_, y) => -y * 0.55,
                        MouseScrollDelta::PixelDelta(p) => -(p.y as f32) * 0.012,
                    };
                    app.camera.zoom(dy);
                }
            }
            WindowEvent::KeyboardInput { event: key_ev, .. } => {
                if key_ev.state == ElementState::Pressed && !app.egui_ctx.wants_keyboard_input() {
                    if let PhysicalKey::Code(code) = key_ev.physical_key {
                        match code {
                            KeyCode::Escape | KeyCode::Backspace => app.go_up(),
                            KeyCode::F5 => {
                                app.reload_dir(false);
                                app.show_toast("已刷新当前目录");
                            }
                            _ => {}
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                app.update_and_render();
                if app.should_quit {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(app) = &self.app {
            let active = app.last_input.elapsed() < Duration::from_secs(2)
                || app.renderer.clock_is_flipping() || app.pending_scan.is_some();
            let interval = Duration::from_millis(if active { 16 } else { 200 });
            let deadline = app.last_frame + interval;
            if Instant::now() >= deadline {
                app.window.request_redraw();
            }
            event_loop.set_control_flow(ControlFlow::WaitUntil(deadline.max(Instant::now() + Duration::from_millis(1))));
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut runner = AppRunner { app: None };
    event_loop.run_app(&mut runner).expect("run event loop");
}
