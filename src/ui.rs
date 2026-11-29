use std::path::PathBuf;
use std::sync::Arc;

use chrono::Local;
use egui::{Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Pos2, Rect, Stroke, Vec2};
use glam::{Vec2 as GVec2, Vec3};

use crate::camera::{CameraPreset, StudioCamera, MAT_TOP_Y};
use crate::fs_engine::{DeskItem, FileKind, BINDER_D, BINDER_H};
use crate::renderer::{DeskMaterial, TRASH_POS};

pub enum UiAction {
    Navigate(PathBuf),
    GoUp,
    SetMaterial(DeskMaterial),
    ToggleLamp,
    ToggleDesktopMode,
    SetCameraPreset(CameraPreset),
    TidyDesk,
    NewFolder,
    Refresh,
    OpenSelected,
    TrashSelected,
    ClearSelection,
}

pub fn install_cjk_fonts(ctx: &egui::Context) {
    let candidates: &[&str] = &[
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "C:\\Windows\\Fonts\\msyh.ttc",
        "C:\\Windows\\Fonts\\simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ];

    let mut fonts = FontDefinitions::default();
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("cjk_sys".to_owned(), Arc::new(FontData::from_owned(bytes)));
            fonts
                .families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(0, "cjk_sys".to_owned());
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .push("cjk_sys".to_owned());
            ctx.set_fonts(fonts);
            return;
        }
    }
}

pub fn configure_style(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.window_fill = Color32::from_rgba_unmultiplied(16, 15, 14, 210);
    style.visuals.panel_fill = Color32::TRANSPARENT;
    style.visuals.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(28, 27, 26, 190);
    style.visuals.widgets.inactive.corner_radius = CornerRadius::same(10);
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgba_unmultiplied(54, 50, 46, 220);
    style.visuals.widgets.hovered.corner_radius = CornerRadius::same(10);
    style.visuals.widgets.active.bg_fill = Color32::from_rgba_unmultiplied(220, 155, 58, 110);
    style.visuals.widgets.active.corner_radius = CornerRadius::same(10);
    ctx.set_style(style);
}

#[allow(clippy::too_many_arguments)]
pub fn draw_hud(
    ctx: &egui::Context,
    logical_size: GVec2,
    camera: &StudioCamera,
    current_dir: &std::path::Path,
    items: &[DeskItem],
    hovered_id: Option<&str>,
    selected_id: Option<&str>,
    drag_over_folder_id: Option<&str>,
    drag_over_trash: bool,
    material: DeskMaterial,
    lamp_on: bool,
    desktop_mode: bool,
    search_query: &mut String,
    toast: Option<&str>,
) -> Vec<UiAction> {
    let mut actions = Vec::new();
    let painter = ctx.layer_painter(egui::LayerId::background());
    let query_low = search_query.trim().to_lowercase();

    // 1. Project Folder Names DIRECTLY ONTO EACH BINDER'S PHYSICAL SPINE (书脊竖排文字)
    //    and Desk File Labels cleanly above each file on the desk mat!
    for item in items {
        let is_hot = hovered_id == Some(item.id.as_str())
            || selected_id == Some(item.id.as_str())
            || drag_over_folder_id == Some(item.id.as_str())
            || (!query_low.is_empty() && item.name.to_lowercase().contains(&query_low));

        let dim = !query_low.is_empty() && !item.name.to_lowercase().contains(&query_low);

        if item.kind == FileKind::Dir {
            // Project top and bottom of the cream parchment spine label plate on front (+Z) of binder!
            let front_z = item.z + BINDER_D * 0.5 + 0.024;
            let top_w = Vec3::new(item.x, item.base_y + item.y + BINDER_H * 0.87, front_z);
            let bot_w = Vec3::new(item.x, item.base_y + item.y + BINDER_H * 0.28, front_z);
            let (Some((top_s, _)), Some((bot_s, _))) = (
                camera.project_to_screen(top_w, logical_size),
                camera.project_to_screen(bot_w, logical_size),
            ) else {
                continue;
            };

            let plate_h = (bot_s.y - top_s.y).abs();
            if plate_h < 18.0 {
                continue;
            }

            // Stack characters vertically straight down the physical book spine!
            let chars: Vec<char> = item.name.chars().collect();
            let max_chars = ((plate_h / 11.5).floor() as usize).clamp(3, 8);
            let mut display_chars: Vec<char> = chars.into_iter().take(max_chars).collect();
            if item.name.chars().count() > max_chars && !display_chars.is_empty() {
                let last = display_chars.len() - 1;
                display_chars[last] = '…';
            }

            let n = display_chars.len().max(1);
            let font_sz = (plate_h / (n as f32 + 0.8)).clamp(9.0, 13.0);
            let step_y = (plate_h * 0.90) / n as f32;
            let start_y = top_s.y + plate_h * 0.05 + step_y * 0.5;
            let center_x = (top_s.x + bot_s.x) * 0.5;

            let ink_col = if dim {
                Color32::from_rgba_unmultiplied(40, 34, 28, 75)
            } else if is_hot {
                Color32::from_rgb(18, 14, 10)
            } else {
                Color32::from_rgb(36, 30, 24)
            };

            for (ci, ch) in display_chars.iter().enumerate() {
                painter.text(
                    Pos2::new(center_x, start_y + ci as f32 * step_y),
                    Align2::CENTER_CENTER,
                    ch.to_string(),
                    FontId::proportional(font_sz),
                    ink_col,
                );
            }

            // On hover or drag-over, show full name & count quietly just above the binder top
            if is_hot && !dim {
                let tip_w = Vec3::new(item.x, item.base_y + item.y + BINDER_H + 0.14, front_z);
                if let Some((tp, _)) = camera.project_to_screen(tip_w, logical_size) {
                    let tip_txt = if drag_over_folder_id == Some(item.id.as_str()) {
                        format!("松手放进「{}」", item.name)
                    } else {
                        format!("{} ({})", item.name, item.size_label())
                    };
                    let galley = painter.layout_no_wrap(tip_txt, FontId::proportional(11.5), Color32::WHITE);
                    let rect = Rect::from_center_size(
                        Pos2::new(tp.x, tp.y - 10.0),
                        Vec2::new(galley.size().x + 14.0, galley.size().y + 7.0),
                    );
                    painter.rect(
                        rect,
                        CornerRadius::same(7),
                        Color32::from_rgba_unmultiplied(18, 16, 14, 232),
                        Stroke::new(1.1_f32, Color32::from_rgb(245, 196, 104)),
                        egui::StrokeKind::Outside,
                    );
                    painter.galley(
                        Pos2::new(rect.left() + 7.0, rect.top() + 3.5),
                        galley,
                        Color32::WHITE,
                    );
                }
            }
            continue;
        }

        // Desk Files (floating cleanly above each physical file on the desk mat)
        if dim {
            continue;
        }
        let lift_h = match item.kind {
            FileKind::Media | FileKind::Model => 1.02,
            FileKind::Archive => 0.82,
            _ => 0.36,
        };
        let world_pt = Vec3::new(item.x, MAT_TOP_Y + item.y + lift_h, item.z);
        let Some((pos, _)) = camera.project_to_screen(world_pt, logical_size) else {
            continue;
        };

        let short_name = truncate_chars(&item.name, 14);
        let font = FontId::proportional(if is_hot { 12.0 } else { 11.0 });
        let galley = painter.layout_no_wrap(
            short_name,
            font,
            if is_hot {
                Color32::WHITE
            } else {
                Color32::from_rgb(232, 228, 222)
            },
        );

        let pad_x = 7.5;
        let pad_y = 3.0;
        let dot_space = 10.5;
        let w = galley.size().x + pad_x * 2.0 + dot_space;
        let h = galley.size().y + pad_y * 2.0;
        let rect = Rect::from_center_size(Pos2::new(pos.x, pos.y - h * 0.5), Vec2::new(w, h));

        let ac = item.kind.accent_rgb();
        let accent = Color32::from_rgb(
            (ac[0] * 255.0) as u8,
            (ac[1] * 255.0) as u8,
            (ac[2] * 255.0) as u8,
        );
        let bg = if is_hot {
            Color32::from_rgba_unmultiplied(18, 17, 16, 228)
        } else {
            Color32::from_rgba_unmultiplied(15, 14, 13, 178)
        };
        let border = if is_hot {
            Stroke::new(1.2_f32, accent)
        } else {
            Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 36))
        };

        painter.rect(rect, CornerRadius::same(7), bg, border, egui::StrokeKind::Outside);
        painter.circle_filled(Pos2::new(rect.left() + pad_x + 3.0, rect.center().y), 2.8, accent);
        painter.galley(
            Pos2::new(rect.left() + pad_x + dot_space, rect.top() + pad_y),
            galley,
            Color32::WHITE,
        );
    }

    // Live Local Clock on the 3D Desk Clock OLED screen
    if let Some((clk_pos, _)) = camera.project_to_screen(Vec3::new(5.01, 0.50, -1.52), logical_size) {
        let now_str = Local::now().format("%H:%M").to_string();
        painter.text(
            Pos2::new(clk_pos.x, clk_pos.y),
            Align2::CENTER_CENTER,
            now_str,
            FontId::monospace(13.0),
            Color32::from_rgba_unmultiplied(165, 232, 255, 225),
        );
    }

    // 3D Trash Can label
    if let Some((tr_pos, _)) = camera.project_to_screen(Vec3::new(TRASH_POS.x, 1.04, TRASH_POS.z), logical_size) {
        let (txt, col) = if drag_over_trash {
            ("松手移入废纸篓", Color32::from_rgb(255, 130, 140))
        } else {
            ("废纸篓", Color32::from_rgba_unmultiplied(210, 205, 198, 190))
        };
        painter.text(
            Pos2::new(tr_pos.x, tr_pos.y),
            Align2::CENTER_BOTTOM,
            txt,
            FontId::proportional(11.5),
            col,
        );
    }

    // 2. Top-Left Minimalist Location & Quick Sector Pill (clears macOS Menu Bar when embedded!)
    let top_y = if desktop_mode { 38.0 } else { 14.0 };
    egui::Area::new(egui::Id::new("top_left_bar"))
        .fixed_pos(Pos2::new(14.0, top_y))
        .show(ctx, |ui| {
            glass_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.colored_label(Color32::from_rgb(251, 191, 36), "●");
                    ui.strong("DESK // 3D");
                    ui.separator();

                    if ui.button("↑ 上级").clicked() {
                        actions.push(UiAction::GoUp);
                    }
                    if let Some(d) = dirs::desktop_dir() {
                        if ui.selectable_label(current_dir == d, "桌面").clicked() {
                            actions.push(UiAction::Navigate(d));
                        }
                    }
                    if let Some(d) = dirs::document_dir() {
                        if ui.selectable_label(current_dir == d, "文稿").clicked() {
                            actions.push(UiAction::Navigate(d));
                        }
                    }
                    if let Some(d) = dirs::download_dir() {
                        if ui.selectable_label(current_dir == d, "下载").clicked() {
                            actions.push(UiAction::Navigate(d));
                        }
                    }
                    if let Some(d) = dirs::home_dir() {
                        if ui.selectable_label(current_dir == d, "主目录").clicked() {
                            actions.push(UiAction::Navigate(d));
                        }
                    }
                });
            });

            ui.add_space(4.0);
            let dir_cnt = items.iter().filter(|i| i.kind == FileKind::Dir).count();
            let file_cnt = items.len().saturating_sub(dir_cnt);
            let dir_name = current_dir.to_string_lossy();
            ui.label(
                egui::RichText::new(format!(
                    "{}  ·  架上 {} 个文件夹 / 桌上 {} 个文件  |  双击书脊打开目录 · 拖文件到书脊归档",
                    truncate_tail(&dir_name, 36),
                    dir_cnt,
                    file_cnt
                ))
                .size(11.0)
                .color(Color32::from_rgba_unmultiplied(215, 210, 202, 165)),
            );
        });

    // 3. Top-Right Curated Fixed-Angle & Studio Controls
    egui::Area::new(egui::Id::new("top_right_bar"))
        .anchor(Align2::RIGHT_TOP, Vec2::new(-14.0, top_y))
        .show(ctx, |ui| {
            glass_frame().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;

                    let desk_txt = if desktop_mode { "窗口模式" } else { "嵌入桌面" };
                    if ui.selectable_label(desktop_mode, desk_txt).clicked() {
                        actions.push(UiAction::ToggleDesktopMode);
                    }

                    ui.separator();

                    ui.add(
                        egui::TextEdit::singleline(search_query)
                            .desired_width(96.0)
                            .hint_text("搜索..."),
                    );
                    if !search_query.is_empty() && ui.button("✕").clicked() {
                        search_query.clear();
                    }

                    ui.separator();

                    if ui.selectable_label(camera.preset == CameraPreset::Overview, "全览").clicked() {
                        actions.push(UiAction::SetCameraPreset(CameraPreset::Overview));
                    }
                    if ui.selectable_label(camera.preset == CameraPreset::Shelves, "书架").clicked() {
                        actions.push(UiAction::SetCameraPreset(CameraPreset::Shelves));
                    }
                    if ui.selectable_label(camera.preset == CameraPreset::Desk, "桌面").clicked() {
                        actions.push(UiAction::SetCameraPreset(CameraPreset::Desk));
                    }

                    ui.separator();

                    if ui.selectable_label(material == DeskMaterial::Walnut, "胡桃木").clicked() {
                        actions.push(UiAction::SetMaterial(DeskMaterial::Walnut));
                    }
                    if ui.selectable_label(material == DeskMaterial::Obsidian, "黑曜石").clicked() {
                        actions.push(UiAction::SetMaterial(DeskMaterial::Obsidian));
                    }
                    if ui.selectable_label(material == DeskMaterial::Oak, "白橡木").clicked() {
                        actions.push(UiAction::SetMaterial(DeskMaterial::Oak));
                    }

                    ui.separator();

                    let lamp_txt = if lamp_on { "暖光" } else { "日光" };
                    if ui.selectable_label(lamp_on, lamp_txt).clicked() {
                        actions.push(UiAction::ToggleLamp);
                    }
                    if ui.button("整理").clicked() {
                        actions.push(UiAction::TidyDesk);
                    }
                    if ui.button("+ 文件夹").clicked() {
                        actions.push(UiAction::NewFolder);
                    }
                    if ui.button("刷新").clicked() {
                        actions.push(UiAction::Refresh);
                    }
                });
            });
        });

    // 4. Bottom Quiet Selection Action Pill
    if let Some(sel_id) = selected_id {
        if let Some(item) = items.iter().find(|it| it.id == sel_id) {
            egui::Area::new(egui::Id::new("bottom_selected_bar"))
                .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -16.0))
                .show(ctx, |ui| {
                    glass_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 10.0;
                            let ac = if item.kind == FileKind::Dir {
                                item.folder_color
                            } else {
                                item.kind.accent_rgb()
                            };
                            ui.colored_label(
                                Color32::from_rgb(
                                    (ac[0] * 255.0) as u8,
                                    (ac[1] * 255.0) as u8,
                                    (ac[2] * 255.0) as u8,
                                ),
                                "●",
                            );
                            ui.strong(&item.name);
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} · {} · {}",
                                    item.kind.label_cn(),
                                    item.size_label(),
                                    item.modified_label
                                ))
                                .size(11.5)
                                .color(Color32::from_rgb(185, 180, 174)),
                            );
                            ui.separator();
                            let open_label = if item.kind == FileKind::Dir {
                                "进入文件夹"
                            } else {
                                "打开"
                            };
                            if ui.button(open_label).clicked() {
                                actions.push(UiAction::OpenSelected);
                            }
                            if ui.button("移入废纸篓").clicked() {
                                actions.push(UiAction::TrashSelected);
                            }
                            if ui.button("✕").clicked() {
                                actions.push(UiAction::ClearSelection);
                            }
                        });
                    });
                });
        }
    }

    // 5. Ephemeral Toast Pill
    if let Some(msg) = toast {
        egui::Area::new(egui::Id::new("toast_pill"))
            .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -68.0))
            .interactable(false)
            .show(ctx, |ui| {
                glass_frame().show(ui, |ui| {
                    ui.colored_label(Color32::from_rgb(253, 230, 138), msg);
                });
            });
    }

    actions
}

fn glass_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(16, 15, 14, 198))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 30)))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(egui::Margin::symmetric(12, 7))
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn truncate_tail(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    let tail: String = s.chars().skip(count - max_chars + 1).collect();
    format!("…{tail}")
}
