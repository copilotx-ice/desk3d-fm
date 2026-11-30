use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use chrono::{DateTime, Local};
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::camera::MAT_TOP_Y;

/// 3 Wall-mounted floating shelves above the desk (top surface Y heights).
/// Folders are arranged neatly in a row on each shelf (bottom-to-top).
pub const SHELF_Y: [f32; 3] = [1.45, 2.95, 4.45];
pub const SHELF_Z: f32 = -2.68;
pub const FOLDERS_PER_SHELF: usize = 12;
pub const BINDER_W: f32 = 0.58;
pub const BINDER_H: f32 = 1.14;
pub const BINDER_D: f32 = 0.86;
pub const BINDER_STEP_X: f32 = 0.72;
/// Desk file props (papers, cards, frames) are a quarter of the original size.
pub const FILE_ICON_SCALE: f32 = 0.25;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FileKind {
    Dir,
    Code,
    Doc,
    Media,
    Model,
    Archive,
}

impl FileKind {
    pub fn from_path(path: &Path, is_dir: bool) -> Self {
        if is_dir {
            return Self::Dir;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "rs" | "py" | "js" | "ts" | "tsx" | "jsx" | "c" | "cpp" | "h" | "hpp" | "go"
            | "java" | "swift" | "kt" | "wgsl" | "glsl" | "toml" | "yaml" | "yml" | "json"
            | "sh" | "zsh" | "html" | "css" | "sql" | "xml" => Self::Code,
            "md" | "txt" | "pdf" | "doc" | "docx" | "rtf" | "pages" | "key" | "ppt" | "pptx"
            | "xls" | "xlsx" | "csv" | "epub" => Self::Doc,
            "png" | "jpg" | "jpeg" | "webp" | "gif" | "svg" | "bmp" | "tiff" | "heic" | "exr"
            | "mp4" | "mov" | "mkv" | "avi" | "webm" | "mp3" | "wav" | "flac" | "aac" | "m4a"
            | "psd" | "fig" | "blend" => Self::Media,
            "gguf" | "onnx" | "safetensors" | "pt" | "pth" | "ckpt" | "mlmodel" | "ply"
            | "splat" | "parquet" | "h5" => Self::Model,
            "zip" | "tar" | "gz" | "zst" | "7z" | "rar" | "dmg" | "pkg" | "iso" | "img"
            | "deb" | "rpm" | "msi" | "appimage" => Self::Archive,
            _ => Self::Doc,
        }
    }

    pub fn label_cn(&self) -> &'static str {
        match self {
            Self::Dir => "书脊文件夹",
            Self::Code => "固态代码卡",
            Self::Doc => "纸质文档",
            Self::Media => "桌面相框",
            Self::Model => "AI 模型核",
            Self::Archive => "封存包裹箱",
        }
    }

    pub fn accent_rgb(&self) -> [f32; 3] {
        match self {
            Self::Dir => [0.22, 0.56, 0.78],
            Self::Code => [0.18, 0.78, 0.98],
            Self::Doc => [0.92, 0.90, 0.85],
            Self::Media => [0.95, 0.44, 0.56],
            Self::Model => [0.70, 0.46, 0.98],
            Self::Archive => [0.84, 0.58, 0.24],
        }
    }

    pub fn sort_rank(&self) -> u8 {
        match self {
            Self::Dir => 0,
            Self::Code => 1,
            Self::Doc => 2,
            Self::Media => 3,
            Self::Model => 4,
            Self::Archive => 5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedPlacement {
    pub x: f32,
    pub z: f32,
    pub rot: f32,
    /// Set for wall-shelf folders so a custom order survives a rescan.
    #[serde(default)]
    pub shelf_tier: Option<u8>,
}

pub fn folder_slot_x(slot: usize) -> f32 {
    -3.96 + (slot % FOLDERS_PER_SHELF) as f32 * BINDER_STEP_X
}

pub fn folder_slot_from_x(x: f32) -> usize {
    let max_slot = (FOLDERS_PER_SHELF - 1) as f32;
    ((x + 3.96) / BINDER_STEP_X).round().clamp(0.0, max_slot) as usize
}

pub fn nearest_shelf_tier(y: f32) -> usize {
    let mut best = 0usize;
    let mut best_d = f32::MAX;
    for (i, sy) in SHELF_Y.iter().enumerate() {
        let d = (y - *sy).abs();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

#[derive(Debug, Clone)]
pub struct DeskItem {
    pub id: String,
    pub name: String,
    pub path: PathBuf,
    pub kind: FileKind,
    pub size_bytes: u64,
    pub child_count: Option<usize>,
    pub modified_label: String,
    pub folder_color: [f32; 3],
    // For folders on wall shelves: shelf_tier = Some(0 | 1 | 2), base_y = SHELF_Y[tier]
    // For files on the desk mat: shelf_tier = None, base_y = MAT_TOP_Y
    pub shelf_tier: Option<usize>,
    pub base_y: f32,
    // Live 3D physical coordinates
    pub x: f32,
    pub y: f32, // lift offset above base_y
    pub z: f32,
    pub tx: f32,
    pub ty: f32,
    pub tz: f32,
    pub rot: f32,
    pub tilt_x: f32,
    pub tilt_z: f32,
}

impl DeskItem {
    pub fn size_label(&self) -> String {
        if self.kind == FileKind::Dir {
            if let Some(c) = self.child_count {
                return format!("{c} 项");
            }
            return "文件夹".to_string();
        }
        format_bytes(self.size_bytes)
    }

    /// World-space 3D AABB for accurate ray-box picking on both wall shelves & desk surface.
    pub fn world_aabb(&self) -> (Vec3, Vec3) {
        let y0 = self.base_y + self.y;
        match self.kind {
            FileKind::Dir => (
                Vec3::new(self.x - BINDER_W * 0.54, y0, self.z - BINDER_D * 0.5),
                Vec3::new(self.x + BINDER_W * 0.54, y0 + BINDER_H, self.z + BINDER_D * 0.52),
            ),
            FileKind::Doc => scale_file_aabb(self.x, y0, self.z, Vec3::new(-0.56, 0.0, -0.68), Vec3::new(0.56, 0.22, 0.68)),
            FileKind::Code => scale_file_aabb(self.x, y0, self.z, Vec3::new(-0.62, 0.0, -0.44), Vec3::new(0.62, 0.28, 0.44)),
            FileKind::Media => scale_file_aabb(self.x, y0, self.z, Vec3::new(-0.64, 0.0, -0.42), Vec3::new(0.64, 0.96, 0.26)),
            FileKind::Model => scale_file_aabb(self.x, y0, self.z, Vec3::new(-0.48, 0.0, -0.48), Vec3::new(0.48, 0.92, 0.48)),
            FileKind::Archive => scale_file_aabb(self.x, y0, self.z, Vec3::new(-0.52, 0.0, -0.52), Vec3::new(0.52, 0.76, 0.52)),
        }
    }
}

fn scale_file_aabb(x: f32, y0: f32, z: f32, min: Vec3, max: Vec3) -> (Vec3, Vec3) {
    let c = Vec3::new(x, y0, z);
    (c + min * FILE_ICON_SCALE, c + max * FILE_ICON_SCALE)
}

pub fn format_bytes(b: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let bf = b as f64;
    if bf >= GB {
        format!("{:.2} GB", bf / GB)
    } else if bf >= MB {
        format!("{:.1} MB", bf / MB)
    } else if bf >= KB {
        format!("{:.1} KB", bf / KB)
    } else {
        format!("{b} B")
    }
}

fn format_modified(time: Option<SystemTime>) -> String {
    let Some(t) = time else {
        return "—".to_string();
    };
    let dt: DateTime<Local> = t.into();
    dt.format("%m-%d %H:%M").to_string()
}

/// Curated rich architectural bookbinding cloth/leather palette for folder spines.
fn deterministic_folder_color(name: &str) -> [f32; 3] {
    const PALETTE: [[f32; 3]; 8] = [
        [0.16, 0.34, 0.52], // Deep Prussian Navy
        [0.48, 0.20, 0.22], // Burgundy Leather
        [0.16, 0.40, 0.32], // Forest Linen
        [0.56, 0.38, 0.16], // Saddle Tan Ochre
        [0.34, 0.24, 0.48], // Plum Indigo
        [0.24, 0.32, 0.38], // Slate Charcoal
        [0.58, 0.28, 0.20], // Terracotta Rust
        [0.18, 0.44, 0.50], // Deep Teal Cloth
    ];
    let hash = name
        .bytes()
        .fold(0usize, |acc, b| acc.wrapping_mul(31).wrapping_add(b as usize));
    PALETTE[hash % PALETTE.len()]
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct LayoutStore {
    dirs: HashMap<String, HashMap<String, SavedPlacement>>,
}

impl LayoutStore {
    fn config_path() -> Option<PathBuf> {
        dirs::config_dir().map(|d| d.join("desk3d-fm").join("layouts_v2.json"))
    }

    pub fn load() -> Self {
        let Some(p) = Self::config_path() else {
            return Self::default();
        };
        fs::read_to_string(p)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let Some(p) = Self::config_path() else {
            return;
        };
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(p, json);
        }
    }

    pub fn get(&self, dir: &Path, name: &str) -> Option<&SavedPlacement> {
        self.dirs
            .get(&dir.to_string_lossy().to_string())
            .and_then(|m| m.get(name))
    }

    pub fn set(&mut self, dir: &Path, name: &str, x: f32, z: f32, rot: f32, shelf_tier: Option<u8>) {
        let entry = self
            .dirs
            .entry(dir.to_string_lossy().to_string())
            .or_default();
        entry.insert(
            name.to_string(),
            SavedPlacement {
                x,
                z,
                rot,
                shelf_tier,
            },
        );
    }
}

pub struct FsEngine {
    pub current_dir: PathBuf,
    pub show_hidden: bool,
    pub layouts: LayoutStore,
}

impl FsEngine {
    pub fn new() -> Self {
        let start = dirs::desktop_dir()
            .filter(|p| p.exists())
            .or_else(dirs::home_dir)
            .unwrap_or_else(|| PathBuf::from("."));
        Self {
            current_dir: start,
            show_hidden: false,
            layouts: LayoutStore::load(),
        }
    }

    pub fn scan_current(&self, drop_anim: bool) -> Result<Vec<DeskItem>, String> {
        let rd = fs::read_dir(&self.current_dir)
            .map_err(|e| format!("无法读取目录 {}: {e}", self.current_dir.display()))?;

        let mut dirs_raw = Vec::new();
        let mut files_raw = Vec::new();

        for entry in rd.flatten() {
            let path = entry.path();
            let Some(name_os) = path.file_name() else {
                continue;
            };
            let name = name_os.to_string_lossy().to_string();
            if !self.show_hidden && name.starts_with('.') {
                continue;
            }
            let meta = entry.metadata().ok();
            let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
            let size_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            let modified = format_modified(meta.as_ref().and_then(|m| m.modified().ok()));
            let kind = FileKind::from_path(&path, is_dir);

            if is_dir {
                let child_count = fs::read_dir(&path).ok().map(|it| {
                    it.flatten()
                        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
                        .count()
                });
                dirs_raw.push((name, path, kind, size_bytes, child_count, modified));
            } else {
                files_raw.push((name, path, kind, size_bytes, None, modified));
            }
        }

        dirs_raw.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
        files_raw.sort_by(|a, b| {
            a.2.sort_rank()
                .cmp(&b.2.sort_rank())
                .then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase()))
        });

        let mut items = Vec::new();

        // 1) Place folders on the wall shelves. Saved drags keep their slot; the rest fill holes in name order.
        let max_folders = FOLDERS_PER_SHELF * SHELF_Y.len();
        type FolderRec = (String, PathBuf, FileKind, u64, Option<usize>, String, f32, usize);
        let mut slots: Vec<Option<FolderRec>> = (0..max_folders).map(|_| None).collect();
        let mut pending = Vec::new();
        for (name, path, kind, size_bytes, child_count, modified_label) in dirs_raw.into_iter().take(max_folders) {
            if let Some(saved) = self.layouts.get(&self.current_dir, &name) {
                if let Some(tier_u) = saved.shelf_tier {
                    let tier = (tier_u as usize).min(SHELF_Y.len() - 1);
                    let slot = folder_slot_from_x(saved.x);
                    let idx = tier * FOLDERS_PER_SHELF + slot;
                    if idx < max_folders && slots[idx].is_none() {
                        slots[idx] = Some((
                            name,
                            path,
                            kind,
                            size_bytes,
                            child_count,
                            modified_label,
                            folder_slot_x(slot),
                            tier,
                        ));
                        continue;
                    }
                }
            }
            pending.push((name, path, kind, size_bytes, child_count, modified_label));
        }
        let mut hole = 0usize;
        for (name, path, kind, size_bytes, child_count, modified_label) in pending {
            while hole < max_folders && slots[hole].is_some() {
                hole += 1;
            }
            if hole >= max_folders {
                break;
            }
            let tier = hole / FOLDERS_PER_SHELF;
            let slot = hole % FOLDERS_PER_SHELF;
            slots[hole] = Some((
                name,
                path,
                kind,
                size_bytes,
                child_count,
                modified_label,
                folder_slot_x(slot),
                tier,
            ));
        }
        for slot_data in slots.into_iter().flatten() {
            let (name, path, kind, size_bytes, child_count, modified_label, x, tier) = slot_data;
            let z = SHELF_Z;
            let folder_color = deterministic_folder_color(&name);
            items.push(DeskItem {
                id: path.to_string_lossy().to_string(),
                name,
                path,
                kind,
                size_bytes,
                child_count,
                modified_label,
                folder_color,
                shelf_tier: Some(tier),
                base_y: SHELF_Y[tier],
                x,
                y: 0.0,
                z: if drop_anim { z - 0.35 } else { z },
                tx: x,
                ty: 0.0,
                tz: z,
                rot: 0.0,
                tilt_x: 0.0,
                tilt_z: 0.0,
            });
        }

        // 2) Place Files neatly on the spacious desk surface below!
        for (idx, (name, path, kind, size_bytes, child_count, modified_label)) in
            files_raw.into_iter().take(24).enumerate()
        {
            let (x, z, rot) = if let Some(saved) = self.layouts.get(&self.current_dir, &name) {
                (saved.x, saved.z, saved.rot)
            } else {
                let col = idx % 6;
                let row = idx / 6;
                let x = -3.5 + col as f32 * 1.42;
                let z = -1.15 + row as f32 * 1.25;
                let rot = ((idx as f32 * 2.1).sin()) * 0.05;
                (x, z.min(1.85), rot)
            };

            items.push(DeskItem {
                id: path.to_string_lossy().to_string(),
                name,
                path,
                kind,
                size_bytes,
                child_count,
                modified_label,
                folder_color: kind.accent_rgb(),
                shelf_tier: None,
                base_y: MAT_TOP_Y,
                x,
                y: if drop_anim { 0.45 * FILE_ICON_SCALE } else { 0.0 },
                z,
                tx: x,
                ty: 0.0,
                tz: z,
                rot,
                tilt_x: 0.0,
                tilt_z: 0.0,
            });
        }

        Ok(items)
    }

    pub fn move_into_folder(&mut self, item_path: &Path, target_dir: &Path) -> Result<PathBuf, String> {
        let Some(fname) = item_path.file_name() else {
            return Err("无效文件名".into());
        };
        let dest = target_dir.join(fname);
        if dest.exists() {
            return Err(format!("目标文件夹已存在同名文件: {}", fname.to_string_lossy()));
        }
        fs::rename(item_path, &dest).map_err(|e| format!("移动失败: {e}"))?;
        Ok(dest)
    }

    pub fn trash_item(&self, item_path: &Path) -> Result<(), String> {
        trash::delete(item_path).map_err(|e| format!("移入废纸篓失败: {e}"))
    }

    pub fn open_item(&self, item_path: &Path) -> Result<(), String> {
        open::that(item_path).map_err(|e| format!("打开失败: {e}"))
    }

    pub fn create_folder(&self, base_name: &str) -> Result<PathBuf, String> {
        let mut candidate = self.current_dir.join(base_name);
        let mut idx = 2;
        while candidate.exists() {
            candidate = self.current_dir.join(format!("{base_name}_{idx}"));
            idx += 1;
        }
        fs::create_dir(&candidate).map_err(|e| format!("创建文件夹失败: {e}"))?;
        Ok(candidate)
    }
}

pub fn tidy_items(items: &mut [DeskItem]) {
    // Re-align wall-shelf folders neatly left-to-right per row, and desk files into crisp grid
    let mut dirs: Vec<usize> = Vec::new();
    let mut files: Vec<usize> = Vec::new();
    for (i, it) in items.iter().enumerate() {
        if it.kind == FileKind::Dir {
            dirs.push(i);
        } else {
            files.push(i);
        }
    }
    dirs.sort_by_key(|&i| items[i].name.to_lowercase());
    files.sort_by_key(|&i| (items[i].kind.sort_rank(), items[i].name.to_lowercase()));

    for (k, &idx) in dirs.iter().enumerate() {
        let tier = (k / FOLDERS_PER_SHELF).min(SHELF_Y.len() - 1);
        let slot = k % FOLDERS_PER_SHELF;
        items[idx].shelf_tier = Some(tier);
        items[idx].base_y = SHELF_Y[tier];
        items[idx].tx = -3.96 + slot as f32 * BINDER_STEP_X;
        items[idx].tz = SHELF_Z;
        items[idx].rot = 0.0;
    }

    let cols = 6usize;
    for (k, &idx) in files.iter().enumerate() {
        let row = k / cols;
        let col = k % cols;
        let count_in_row = files.len().saturating_sub(row * cols).min(cols);
        let start_x = -((count_in_row.saturating_sub(1)) as f32 * 1.48) * 0.5;
        items[idx].tx = start_x + col as f32 * 1.48;
        items[idx].tz = (-1.15 + row as f32 * 1.25).min(1.85);
        items[idx].rot = 0.0;
    }
}
