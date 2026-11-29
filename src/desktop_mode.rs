#[cfg(not(target_os = "macos"))]
use winit::dpi::LogicalSize;
use winit::window::Window;

#[cfg(target_os = "macos")]
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGWindowLevelForKey(key: i32) -> i32;
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct NSPoint {
    x: f64,
    y: f64,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct NSSize {
    width: f64,
    height: f64,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct NSRect {
    origin: NSPoint,
    size: NSSize,
}

#[cfg(target_os = "macos")]
unsafe impl objc2::encode::Encode for NSPoint {
    const ENCODING: objc2::encode::Encoding =
        objc2::encode::Encoding::Struct("CGPoint", &[f64::ENCODING, f64::ENCODING]);
}
#[cfg(target_os = "macos")]
unsafe impl objc2::encode::Encode for NSSize {
    const ENCODING: objc2::encode::Encoding =
        objc2::encode::Encoding::Struct("CGSize", &[f64::ENCODING, f64::ENCODING]);
}
#[cfg(target_os = "macos")]
unsafe impl objc2::encode::Encode for NSRect {
    const ENCODING: objc2::encode::Encoding =
        objc2::encode::Encoding::Struct("CGRect", &[NSPoint::ENCODING, NSSize::ENCODING]);
}

/// Hide Dock icon & Cmd+Tab entry on macOS so DESK-3D behaves as a true system-level desktop layer.
pub fn configure_process_as_system_agent() {
    #[cfg(target_os = "macos")]
    unsafe {
        use objc2::msg_send;
        use objc2::runtime::{AnyClass, AnyObject};
        if let Some(cls) = AnyClass::get(c"NSApplication") {
            let app: *mut AnyObject = msg_send![cls, sharedApplication];
            if !app.is_null() {
                let policy: isize = 1; // NSApplicationActivationPolicyAccessory
                let _: bool = msg_send![app, setActivationPolicy: policy];
            }
        }
    }
}

/// Pick the best default monitor index (prefers the largest connected display, e.g. external 2K/4K screen).
pub fn default_screen_index() -> usize {
    #[cfg(target_os = "macos")]
    unsafe {
        use objc2::msg_send;
        use objc2::runtime::{AnyClass, AnyObject};
        let Some(scr_cls) = AnyClass::get(c"NSScreen") else {
            return 0;
        };
        let screens: *mut AnyObject = msg_send![scr_cls, screens];
        if screens.is_null() {
            return 0;
        }
        let count: usize = msg_send![screens, count];
        let mut best_idx = 0usize;
        let mut best_area = 0.0_f64;
        for i in 0..count {
            let scr: *mut AnyObject = msg_send![screens, objectAtIndex: i];
            if !scr.is_null() {
                let frame: NSRect = msg_send![scr, frame];
                let area = frame.size.width * frame.size.height;
                if area > best_area {
                    best_area = area;
                    best_idx = i;
                }
            }
        }
        best_idx
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

pub fn screen_count() -> usize {
    #[cfg(target_os = "macos")]
    unsafe {
        use objc2::msg_send;
        use objc2::runtime::{AnyClass, AnyObject};
        let Some(scr_cls) = AnyClass::get(c"NSScreen") else {
            return 1;
        };
        let screens: *mut AnyObject = msg_send![scr_cls, screens];
        if screens.is_null() {
            return 1;
        }
        let count: usize = msg_send![screens, count];
        count.max(1)
    }
    #[cfg(not(target_os = "macos"))]
    {
        1
    }
}

/// Mount or detach the 3D Study Desk on the OS System Desktop layer covering 100% of the chosen display.
pub fn set_desktop_embedded_mode(
    window: &Window,
    enabled: bool,
    screen_idx: usize,
) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        use objc2::msg_send;
        use objc2::runtime::{AnyClass, AnyObject};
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
                let desktop_level: isize = (CGWindowLevelForKey(18) + 1) as isize;
                // CanJoinAllSpaces (1<<0) | Stationary (1<<4) | IgnoresCycle (1<<6)
                let behavior: usize = (1 << 0) | (1 << 4) | (1 << 6);

                let mut target_screen: *mut AnyObject = std::ptr::null_mut();
                if let Some(scr_cls) = AnyClass::get(c"NSScreen") {
                    let screens: *mut AnyObject = msg_send![scr_cls, screens];
                    if !screens.is_null() {
                        let count: usize = msg_send![screens, count];
                        if count > 0 {
                            let idx = screen_idx % count;
                            target_screen = msg_send![screens, objectAtIndex: idx];
                        }
                    }
                    if target_screen.is_null() {
                        target_screen = msg_send![scr_cls, mainScreen];
                    }
                }

                window.set_decorations(false);
                let borderless: usize = 0; // NSWindowStyleMaskBorderless
                let _: () = msg_send![ns_window, setStyleMask: borderless];
                let _: () = msg_send![ns_window, setLevel: desktop_level];
                let _: () = msg_send![ns_window, setCollectionBehavior: behavior];
                let _: () = msg_send![ns_window, setHasShadow: false];
                let _: () = msg_send![ns_window, setMovable: false];

                if !target_screen.is_null() {
                    let frame: NSRect = msg_send![target_screen, frame];
                    let _: () = msg_send![ns_window, setFrame: frame, display: true];
                }
                // Crucial under launchd/LSUIElement: force desktop-layer window onscreen immediately!
                let _: () = msg_send![ns_window, orderFrontRegardless];
            } else {
                let normal_mask: usize = 1 | 2 | 4 | 8;
                let normal_level: isize = 0;
                let normal_behavior: usize = 0;
                let _: () = msg_send![ns_window, setLevel: normal_level];
                let _: () = msg_send![ns_window, setCollectionBehavior: normal_behavior];
                let _: () = msg_send![ns_window, setStyleMask: normal_mask];
                let _: () = msg_send![ns_window, setHasShadow: true];
                let _: () = msg_send![ns_window, setMovable: true];
                window.set_decorations(true);

                let frame = NSRect {
                    origin: NSPoint { x: 120.0, y: 100.0 },
                    size: NSSize { width: 1360.0, height: 860.0 },
                };
                let _: () = msg_send![ns_window, setFrame: frame, display: true];
                let _: () = msg_send![ns_window, orderFrontRegardless];
            }
        }
        Ok(())
    }

    #[cfg(target_os = "windows")]
    {
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            GetWindowLongPtrW, SetWindowLongPtrW, SetWindowPos, GWL_EXSTYLE, HWND_BOTTOM,
            HWND_NOTOPMOST, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW,
            WS_EX_APPWINDOW, WS_EX_TOOLWINDOW,
        };

        let _ = screen_idx;
        let handle = window
            .window_handle()
            .map_err(|e| format!("无法获取 Win32 句柄: {e}"))?;
        let RawWindowHandle::Win32(win32) = handle.as_raw() else {
            return Err("非 Win32 窗口".into());
        };
        let hwnd = win32.hwnd.get() as HWND;

        unsafe {
            let ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            if enabled {
                let new_ex = (ex | WS_EX_TOOLWINDOW as isize) & !(WS_EX_APPWINDOW as isize);
                SetWindowLongPtrW(hwnd, GWL_EXSTYLE, new_ex);
                window.set_decorations(false);
                if let Some(mon) = window.primary_monitor().or_else(|| window.current_monitor()) {
                    let pos = mon.position();
                    let sz = mon.size();
                    SetWindowPos(
                        hwnd,
                        HWND_BOTTOM,
                        pos.x,
                        pos.y,
                        sz.width as i32,
                        sz.height as i32,
                        SWP_NOACTIVATE | SWP_SHOWWINDOW,
                    );
                }
            } else {
                let new_ex = (ex & !(WS_EX_TOOLWINDOW as isize)) | WS_EX_APPWINDOW as isize;
                SetWindowLongPtrW(hwnd, GWL_EXSTYLE, new_ex);
                window.set_decorations(true);
                let _ = window.request_inner_size(LogicalSize::new(1360.0, 860.0));
                SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW);
            }
        }
        Ok(())
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = screen_idx;
        window.set_decorations(!enabled);
        if enabled {
            if let Some(mon) = window.primary_monitor().or_else(|| window.current_monitor()) {
                window.set_outer_position(mon.position());
                let _ = window.request_inner_size(mon.size());
            }
        } else {
            let _ = window.request_inner_size(LogicalSize::new(1360.0, 860.0));
        }
        Ok(())
    }
}

pub fn enforce_desktop_z_order(window: &Window, desktop_mode: bool) {
    #[cfg(target_os = "windows")]
    if desktop_mode {
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            SetWindowPos, HWND_BOTTOM, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
        };
        if let Ok(h) = window.window_handle() {
            if let RawWindowHandle::Win32(w) = h.as_raw() {
                unsafe {
                    SetWindowPos(
                        w.hwnd.get() as HWND,
                        HWND_BOTTOM,
                        0,
                        0,
                        0,
                        0,
                        SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                    );
                }
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = (window, desktop_mode);
}
