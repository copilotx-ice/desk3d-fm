use std::path::PathBuf;
use std::sync::Arc;

use egui::{Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Pos2, Rect, Stroke, Vec2};
use glam::{Vec2 as GVec2, Vec3};

use crate::camera::{CameraPreset, StudioCamera, MAT_TOP_Y};
use crate::fs_engine::{DeskItem, FileKind, BINDER_D, BINDER_H, FILE_ICON_SCALE};
use crate::renderer::{DeskMaterial, LAMP_WRIST_POS, POLAROID_POS, WALL_SWITCH_POS};

pub enum UiAction {
    Navigate(PathBuf),
    GoUp,
    SetMaterial(DeskMaterial),
    ToggleLamp,
    ToggleRoomLight,
    PickPolaroidPhoto,
    ToggleDesktopMode,
    CycleScreen,
    SetCameraPreset(CameraPreset),
    TidyDesk,
    NewFolder,
    Refresh,
    OpenSelected,
    TrashSelected,
    ClearSelection,
    QuitApp,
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
    style.visuals.window_fill = Color32::from_rgba_unmultiplied(16, 15, 14, 215);
    style.visuals.panel_fill = Color32::TRANSPARENT;
    style.visuals.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(28, 27, 26, 185);
    style.visuals.widgets.inactive.corner_radius = CornerRadius::same(10);
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgba_unmultiplied(54, 50, 46, 225);
    style.visuals.widgets.hovered.corner_radius = CornerRadius::same(10);
    style.visuals.widgets.active.bg_fill = Color32::from_rgba_unmultiplied(220, 155, 58, 120);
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
    _drag_over_trash: bool,
    material: DeskMaterial,
    lamp_on: bool,
    room_light_on: bool,
    lamp_hover: bool,
    switch_hover: bool,
    polaroid_hover: bool,
    desktop_mode: bool,
    menu_open: &mut bool,
    show_file_names: &mut bool,
    search_query: &mut String,
    toast: Option<&str>,
) -> Vec<UiAction> {
    let mut actions = Vec::new();
    let painter = ctx.layer_painter(egui::LayerId::background());
    let query_low = search_query.trim().to_lowercase();

    // 1. 3D Projected Vertical Spine Typography on Wall-Shelf Folders & Clean Desk File Labels
    for item in items {
        let is_hot = hovered_id == Some(item.id.as_str())
            || selected_id == Some(item.id.as_str())
            || drag_over_folder_id == Some(item.id.as_str())
            || (!query_low.is_empty() && item.name.to_lowercase().contains(&query_low));

        let dim = !query_low.is_empty() && !item.name.to_lowercase().contains(&query_low);

        if item.kind == FileKind::Dir {
            let front_z = item.z + BINDER_D * 0.5 + 0.022;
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
                Color32::from_rgb(16, 12, 8)
            } else {
                Color32::from_rgb(34, 28, 22)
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

        let hover_label = !*show_file_names && hovered_id == Some(item.id.as_str());
        if !hover_label && (dim || !*show_file_names) {
            continue;
        }
        let lift_h = 1.08 * FILE_ICON_SCALE;
        let world_pt = Vec3::new(item.x, MAT_TOP_Y + item.y + lift_h, item.z);
        let Some((pos, _)) = camera.project_to_screen(world_pt, logical_size) else {
            continue;
        };

        let short_name = if hover_label { item.name.clone() } else { truncate_chars(&item.name, 14) };
        let font = FontId::proportional(if is_hot { 12.0 } else { 11.0 });
        let galley = painter.layout(
            short_name,
            font,
            if is_hot {
                Color32::WHITE
            } else {
                Color32::from_rgb(232, 228, 222)
            },
            (logical_size.x - 48.0).clamp(64.0, 360.0),
        );

        let pad_x = 7.5;
        let pad_y = 3.0;
        let dot_space = 10.5;
        let w = galley.size().x + pad_x * 2.0 + dot_space;
        let h = galley.size().y + pad_y * 2.0;
        let rect = if hover_label {
            let bottom = (pos.y - 32.0).max(h + 3.0);
            let left = (pos.x - w * 0.5).clamp(0.0, (logical_size.x - w).max(0.0));
            Rect::from_min_size(Pos2::new(left, bottom - h), Vec2::new(w, h))
        } else {
            Rect::from_center_size(Pos2::new(pos.x, pos.y - h * 0.5), Vec2::new(w, h))
        };

        let ac = item.kind.accent_rgb();
        let accent = Color32::from_rgb(
            (ac[0] * 255.0) as u8,
            (ac[1] * 255.0) as u8,
            (ac[2] * 255.0) as u8,
        );
        if hover_label {
            let line = [Pos2::new(pos.x, pos.y), Pos2::new(pos.x, rect.bottom())];
            painter.line_segment(line, Stroke::new(3.0_f32, accent.gamma_multiply(0.24)));
            painter.line_segment(line, Stroke::new(1.0_f32, accent));
        }
        let bg = if is_hot {
            Color32::from_rgba_unmultiplied(18, 17, 16, 225)
        } else {
            Color32::from_rgba_unmultiplied(15, 14, 13, 165)
        };
        let border = if is_hot {
            Stroke::new(1.2_f32, accent)
        } else {
            Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 34))
        };

        painter.rect(rect, CornerRadius::same(7), bg, border, egui::StrokeKind::Outside);
        painter.circle_filled(Pos2::new(rect.left() + pad_x + 3.0, rect.center().y), 2.8, accent);
        painter.galley(
            Pos2::new(rect.left() + pad_x + dot_space, rect.top() + pad_y),
            galley,
            Color32::WHITE,
        );
    }

    // Subtle interactive tooltips when hovering the 3D Wall Switch, Pixar Lamp Shade, or Polaroid Frame!
    if switch_hover {
        if let Some((sp, _)) = camera.project_to_screen(WALL_SWITCH_POS + Vec3::new(0.0, 0.56, 0.08), logical_size) {
            let txt = if room_light_on { "点击关闭全局光（保留台灯与灯带）" } else { "点击开启房间全局光" };
            draw_mini_tip(&painter, sp, txt);
        }
    }
    if lamp_hover {
        if let Some((lp, _)) = camera.project_to_screen(LAMP_WRIST_POS + Vec3::new(0.2, 0.45, 0.2), logical_size) {
            draw_mini_tip(&painter, lp, "拖动灯罩调节自然光方向 · 点底座红钮开关");
        }
    }
    if polaroid_hover {
        if let Some((pp, _)) = camera.project_to_screen(POLAROID_POS + Vec3::new(0.0, 1.32, 0.0), logical_size) {
            draw_mini_tip(&painter, pp, "点击更换你的拍立得照片");
        }
    }

    // 2. Ultra-Clean Desktop Mode Top Navigation (only shows back pill when inside a subfolder!)
    let top_y = if desktop_mode { 38.0 } else { 14.0 };
    let is_home_desktop = dirs::desktop_dir().as_deref() == Some(current_dir);

    if !is_home_desktop || !desktop_mode {
        egui::Area::new(egui::Id::new("top_left_crumb"))
            .fixed_pos(Pos2::new(16.0, top_y))
            .show(ctx, |ui| {
                glass_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if ui.button("← 返回上级").clicked() {
                            actions.push(UiAction::GoUp);
                        }
                        if let Some(d) = dirs::desktop_dir() {
                            if current_dir != d && ui.button("回到桌面").clicked() {
                                actions.push(UiAction::Navigate(d));
                            }
                        }
                        ui.separator();
                        let name = current_dir
                            .file_name()
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_else(|| current_dir.to_string_lossy().to_string());
                        ui.strong(truncate_chars(&name, 22));
                    });
                });
            });
    }

    // 3. Whisper-Minimal Collapsible Top-Right Studio Drawer (Keeps 98% of Desktop Completely Pure!)
    egui::Area::new(egui::Id::new("top_right_studio_pill"))
        .anchor(Align2::RIGHT_TOP, Vec2::new(-16.0, top_y))
        .show(ctx, |ui| {
            ui.with_layout(egui::Layout::top_down(egui::Align::RIGHT), |ui| {
                glass_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if !search_query.is_empty() {
                            ui.add(
                                egui::TextEdit::singleline(search_query)
                                    .desired_width(90.0)
                                    .hint_text("搜索..."),
                            );
                            if ui.button("✕").clicked() {
                                search_query.clear();
                            }
                        }
                        let btn_label = if *menu_open { "收起控制台 ▴" } else { "✦ 3D 书桌" };
                        if ui.selectable_label(*menu_open, btn_label).clicked() {
                            *menu_open = !*menu_open;
                        }
                    });
                });

                if *menu_open {
                    ui.add_space(6.0);
                    glass_frame().show(ui, |ui| {
                        ui.set_min_width(248.0);
                        ui.spacing_mut().item_spacing.y = 7.0;

                        // Search bar
                        ui.horizontal(|ui| {
                            ui.label("寻址:");
                            ui.add(
                                egui::TextEdit::singleline(search_query)
                                    .desired_width(165.0)
                                    .hint_text("输入文件名高亮定位..."),
                            );
                        });

                        ui.separator();

                        // Quick Locations
                        ui.horizontal(|ui| {
                            ui.label("目录:");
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

                        // Fixed Camera Presets
                        ui.horizontal(|ui| {
                            ui.label("视角:");
                            if ui.selectable_label(camera.preset == CameraPreset::Overview, "全览").clicked() {
                                actions.push(UiAction::SetCameraPreset(CameraPreset::Overview));
                            }
                            if ui.selectable_label(camera.preset == CameraPreset::Shelves, "书架").clicked() {
                                actions.push(UiAction::SetCameraPreset(CameraPreset::Shelves));
                            }
                            if ui.selectable_label(camera.preset == CameraPreset::Desk, "桌面").clicked() {
                                actions.push(UiAction::SetCameraPreset(CameraPreset::Desk));
                            }
                        });

                        // Material & Lighting
                        ui.horizontal(|ui| {
                            ui.label("材质:");
                            if ui.selectable_label(material == DeskMaterial::Walnut, "胡桃木").clicked() {
                                actions.push(UiAction::SetMaterial(DeskMaterial::Walnut));
                            }
                            if ui.selectable_label(material == DeskMaterial::Obsidian, "黑曜石").clicked() {
                                actions.push(UiAction::SetMaterial(DeskMaterial::Obsidian));
                            }
                            if ui.selectable_label(material == DeskMaterial::Oak, "白橡木").clicked() {
                                actions.push(UiAction::SetMaterial(DeskMaterial::Oak));
                            }
                        });

                        ui.horizontal(|ui| {
                            let names = if *show_file_names { "文件名: 开" } else { "文件名: 关" };
                            if ui.selectable_label(*show_file_names, names).clicked() {
                                *show_file_names = !*show_file_names;
                            }
                        });

                        ui.horizontal(|ui| {
                            let lamp_txt = if lamp_on { "💡 台灯: 开" } else { "💡 台灯: 关" };
                            if ui.selectable_label(lamp_on, lamp_txt).clicked() {
                                actions.push(UiAction::ToggleLamp);
                            }
                            let room_txt = if room_light_on { "☀ 全局光: 开" } else { "☾ 全局光: 关" };
                            if ui.selectable_label(room_light_on, room_txt).clicked() {
                                actions.push(UiAction::ToggleRoomLight);
                            }
                        });

                        ui.horizontal(|ui| {
                            if ui.button("📷 换拍立得照片").clicked() {
                                actions.push(UiAction::PickPolaroidPhoto);
                            }
                            if ui.button("✦ 整理书桌").clicked() {
                                actions.push(UiAction::TidyDesk);
                            }
                            if ui.button("+ 文件夹").clicked() {
                                actions.push(UiAction::NewFolder);
                            }
                        });

                        ui.separator();

                        ui.horizontal(|ui| {
                            if ui.button("刷新").clicked() {
                                actions.push(UiAction::Refresh);
                            }
                            if desktop_mode && ui.button("切换屏幕").clicked() {
                                actions.push(UiAction::CycleScreen);
                            }
                            let mode_txt = if desktop_mode { "窗口" } else { "嵌入桌面" };
                            if ui.button(mode_txt).clicked() {
                                actions.push(UiAction::ToggleDesktopMode);
                            }
                            if ui.button("退出").clicked() {
                                actions.push(UiAction::QuitApp);
                            }
                        });
                    });
                }
            });
        });

    // 4. Bottom Quiet Selection Action Pill (clears Dock cleanly in desktop mode)
    let bot_y = if desktop_mode { -88.0 } else { -18.0 };
    if let Some(sel_id) = selected_id {
        if let Some(item) = items.iter().find(|it| it.id == sel_id) {
            egui::Area::new(egui::Id::new("bottom_selected_bar"))
                .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, bot_y))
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
            .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, bot_y - 52.0))
            .interactable(false)
            .show(ctx, |ui| {
                glass_frame().show(ui, |ui| {
                    ui.colored_label(Color32::from_rgb(253, 230, 138), msg);
                });
            });
    }

    actions
}

fn draw_mini_tip(painter: &egui::Painter, pos: GVec2, txt: &str) {
    let galley = painter.layout_no_wrap(txt.to_string(), FontId::proportional(11.5), Color32::WHITE);
    let rect = Rect::from_center_size(
        Pos2::new(pos.x, pos.y - 10.0),
        Vec2::new(galley.size().x + 14.0, galley.size().y + 7.0),
    );
    painter.rect(
        rect,
        CornerRadius::same(7),
        Color32::from_rgba_unmultiplied(16, 15, 14, 232),
        Stroke::new(1.0_f32, Color32::from_rgb(245, 196, 104)),
        egui::StrokeKind::Outside,
    );
    painter.galley(
        Pos2::new(rect.left() + 7.0, rect.top() + 3.5),
        galley,
        Color32::WHITE,
    );
}

fn glass_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(15, 14, 13, 188))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 28)))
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
