use winit::dpi::LogicalSize;
use winit::window::Window;

#[cfg(target_os = "macos")]
use winit::dpi::{PhysicalPosition, PhysicalSize};

#[cfg(target_os = "macos")]
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGWindowLevelForKey(key: i32) -> i32;
}

/// Toggle embedding the 3D Study Desk directly onto the OS Desktop layer
/// (borderless, full-screen, permanently below all normal app windows, yet 100% interactive!).
pub fn set_desktop_embedded_mode(window: &Window, enabled: bool) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        use objc2::msg_send;
        use objc2::runtime::AnyObject;
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};

        let handle = window
            .window_handle()
            .map_err(|e| format!("无法获取窗口句柄: {e}"))?;
        let RawWindowHandle::AppKit(appkit) = handle.as_raw() else {
            return Err("非 AppKit 窗口".into());
        };

        unsafe {
            let ns_view = appkit.ns_view.as_ptr() as *mut AnyObject;
            let ns_window: *mut AnyObject = msg_send![ns_view, window];
            if ns_window.is_null() {
                return Err("NSWindow 为空".into());
            }

            if enabled {
                // kCGDesktopIconWindowLevelKey = 18: sits right on the desktop layer
                // strictly BELOW every normal application window, Dock, and Menu Bar,
                // while still receiving clicks & drags directly on your desktop!
                let desktop_level: isize = (CGWindowLevelForKey(18) + 1) as isize;
                // CanJoinAllSpaces (1<<0) | Stationary (1<<4) | IgnoresCycle (1<<6)
                let behavior: usize = (1 << 0) | (1 << 4) | (1 << 6);

                let _: () = msg_send![ns_window, setLevel: desktop_level];
                let _: () = msg_send![ns_window, setCollectionBehavior: behavior];
                let _: () = msg_send![ns_window, setHasShadow: false];

                window.set_decorations(false);
                if let Some(mon) = window.current_monitor().or_else(|| window.primary_monitor()) {
                    let pos = mon.position();
                    let sz = mon.size();
                    window.set_outer_position(PhysicalPosition::new(pos.x, pos.y));
                    let _ = window.request_inner_size(PhysicalSize::new(sz.width, sz.height));
                }
            } else {
                // Restore normal interactive macOS app window
                let normal_level: isize = 0;
                let normal_behavior: usize = 0;
                let _: () = msg_send![ns_window, setLevel: normal_level];
                let _: () = msg_send![ns_window, setCollectionBehavior: normal_behavior];
                let _: () = msg_send![ns_window, setHasShadow: true];

                window.set_decorations(true);
                let _ = window.request_inner_size(LogicalSize::new(1360.0, 860.0));
                if let Some(mon) = window.current_monitor().or_else(|| window.primary_monitor()) {
                    let sf = window.scale_factor();
                    let cx = mon.position().x + ((mon.size().width as f64 - 1360.0 * sf) * 0.5) as i32;
                    let cy = mon.position().y + ((mon.size().height as f64 - 860.0 * sf) * 0.5) as i32;
                    window.set_outer_position(PhysicalPosition::new(cx.max(20), cy.max(40)));
                }
            }
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    {
        window.set_decorations(!enabled);
        if enabled {
            if let Some(mon) = window.current_monitor().or_else(|| window.primary_monitor()) {
                window.set_outer_position(mon.position());
                let _ = window.request_inner_size(mon.size());
            }
        } else {
            let _ = window.request_inner_size(LogicalSize::new(1360.0, 860.0));
        }
        Ok(())
    }
}
