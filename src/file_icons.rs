//! Real file-type icons packed into one atlas for the desk cards.
//! On Windows each cell is the shell's jumbo icon. Other platforms get a
//! colored badge so the same shader path still shows a distinct mark.

use std::collections::HashMap;
use std::path::Path;

pub const ATLAS: u32 = 1024;
pub const CELL: u32 = 128;
const COLS: u32 = ATLAS / CELL;
const MAX_SLOTS: u32 = COLS * COLS;

pub struct FileIconAtlas {
    rgba: Vec<u8>,
    dirty: bool,
    next_slot: u32,
    by_key: HashMap<i32, u32>,
    by_path: HashMap<std::path::PathBuf, u32>,
}

impl FileIconAtlas {
    pub fn new() -> Self {
        let mut atlas = Self {
            rgba: vec![0; (ATLAS * ATLAS * 4) as usize],
            dirty: true,
            next_slot: 1,
            by_key: HashMap::new(),
            by_path: HashMap::new(),
        };
        paint_badge(&mut atlas.rgba, 0, [96, 128, 168], b"D");
        atlas
    }

    pub fn slot_for_path(&mut self, path: &Path) -> u32 {
        if let Some(slot) = self.by_path.get(path) {
            return *slot;
        }
        let slot = self.resolve_slot(path);
        self.by_path.insert(path.to_owned(), slot);
        slot
    }

    fn resolve_slot(&mut self, path: &Path) -> u32 {
        let key = icon_key(path);
        if let Some(slot) = self.by_key.get(&key) {
            return *slot;
        }
        if self.next_slot >= MAX_SLOTS {
            return 0;
        }
        let slot = self.next_slot;
        self.next_slot += 1;
        self.by_key.insert(key, slot);
        if !extract_into(&mut self.rgba, slot, path) {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("?")
                .as_bytes();
            let letter = ext.first().copied().unwrap_or(b'?').to_ascii_uppercase();
            let hue = (key.unsigned_abs() as u32).wrapping_mul(47);
            let color = [
                80 + (hue % 120) as u8,
                90 + ((hue / 3) % 100) as u8,
                110 + ((hue / 7) % 90) as u8,
            ];
            paint_badge(&mut self.rgba, slot, color, &[letter]);
        }
        self.dirty = true;
        slot
    }

    pub fn take_upload(&mut self) -> Option<&[u8]> {
        if self.dirty {
            self.dirty = false;
            Some(&self.rgba)
        } else {
            None
        }
    }
}

fn paint_badge(rgba: &mut [u8], slot: u32, color: [u8; 3], letter: &[u8]) {
    let col = slot % COLS;
    let row = slot / COLS;
    let x0 = col * CELL;
    let y0 = row * CELL;
    for y in 0..CELL {
        for x in 0..CELL {
            let nx = x as f32 / CELL as f32;
            let ny = y as f32 / CELL as f32;
            let in_page = nx > 0.16 && nx < 0.84 && ny > 0.10 && ny < 0.90;
            let fold = nx > 0.62 && ny < 0.28 && nx + (0.28 - ny) > 0.90;
            let (r, g, b) = if fold {
                (236, 236, 232)
            } else if in_page {
                (color[0], color[1], color[2])
            } else {
                (0, 0, 0)
            };
            let i = ((y0 + y) * ATLAS + (x0 + x)) as usize * 4;
            rgba[i] = r;
            rgba[i + 1] = g;
            rgba[i + 2] = b;
            rgba[i + 3] = if in_page || fold { 255 } else { 0 };
        }
    }
    blit_letter(rgba, x0 + 46, y0 + 58, letter.first().copied().unwrap_or(b'?'), [255, 255, 255]);
}

fn blit_letter(rgba: &mut [u8], x: u32, y: u32, ch: u8, color: [u8; 3]) {
    let rows = letter_rows(ch);
    for (ry, bits) in rows.iter().enumerate() {
        for rx in 0..5 {
            if bits & (1 << (4 - rx)) == 0 {
                continue;
            }
            for sy in 0..3 {
                for sx in 0..3 {
                    let px = x + rx * 3 + sx;
                    let py = y + ry as u32 * 3 + sy;
                    if px >= ATLAS || py >= ATLAS {
                        continue;
                    }
                    let i = (py * ATLAS + px) as usize * 4;
                    rgba[i] = color[0];
                    rgba[i + 1] = color[1];
                    rgba[i + 2] = color[2];
                    rgba[i + 3] = 255;
                }
            }
        }
    }
}

fn letter_rows(ch: u8) -> [u8; 7] {
    match ch {
        b'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'B' => [0b11110, 0b10001, 0b11110, 0b10001, 0b10001, 0b10001, 0b11110],
        b'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        b'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        b'E' => [0b11111, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000, 0b11111],
        b'F' => [0b11111, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000, 0b10000],
        b'G' => [0b01110, 0b10000, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        b'H' => [0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001, 0b10001],
        b'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        b'K' => [0b10001, 0b10010, 0b11100, 0b10010, 0b10001, 0b10001, 0b10001],
        b'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        b'M' => [0b10001, 0b11011, 0b10101, 0b10001, 0b10001, 0b10001, 0b10001],
        b'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        b'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        b'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        b'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10010, 0b10001, 0b10001],
        b'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        b'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        b'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        b'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010],
        b'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        b'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        b'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        b'0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        b'1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        b'3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        b'4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        b'5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        b'6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        b'7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        b'8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        b'9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        _ => [0b01110, 0b10001, 0b00001, 0b00110, 0b00100, 0b00000, 0b00100],
    }
}

fn icon_key(path: &Path) -> i32 {
    #[cfg(windows)]
    {
        if let Some(index) = windows_icon::sys_index(path) {
            return index;
        }
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let mut h = 216613626u32;
    for b in ext.bytes() {
        h = h.wrapping_mul(16777619) ^ (b.to_ascii_lowercase() as u32);
    }
    (h as i32) | i32::MIN
}

fn extract_into(rgba: &mut [u8], slot: u32, path: &Path) -> bool {
    #[cfg(windows)]
    {
        windows_icon::blit(rgba, slot, path)
    }
    #[cfg(not(windows))]
    {
        let _ = (rgba, slot, path);
        false
    }
}

#[cfg(windows)]
mod windows_icon {
    use super::{ATLAS, CELL, COLS};
    use std::path::Path;
    use std::sync::Once;
    use windows_sys::core::GUID;
    use windows_sys::Win32::Graphics::Gdi::{
        CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, ReleaseDC, SelectObject,
        BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS,
    };
    use windows_sys::Win32::System::Com::{CoInitializeEx, COINIT_APARTMENTTHREADED};
    use windows_sys::Win32::UI::Shell::{
        SHGetFileInfoW, SHGetImageList, SHFILEINFOW, SHGFI_ICON, SHGFI_LARGEICON, SHGFI_SYSICONINDEX, SHIL_JUMBO,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{DestroyIcon, DrawIconEx, DI_NORMAL};

    const IID_IIMAGE_LIST: GUID = GUID {
        data1: 0x46EB5926,
        data2: 0x582E,
        data3: 0x4017,
        data4: [0x9F, 0xDF, 0xE8, 0x99, 0x8D, 0xAA, 0x09, 0x50],
    };

    pub fn sys_index(path: &Path) -> Option<i32> {
        ensure_com();
        let wide = wide_path(path)?;
        let mut info = SHFILEINFOW {
            hIcon: std::ptr::null_mut(),
            iIcon: -1,
            dwAttributes: 0,
            szDisplayName: [0; 260],
            szTypeName: [0; 80],
        };
        let ok = unsafe {
            SHGetFileInfoW(
                wide.as_ptr(),
                0,
                &mut info,
                std::mem::size_of::<SHFILEINFOW>() as u32,
                SHGFI_SYSICONINDEX,
            )
        };
        if ok == 0 || info.iIcon < 0 {
            None
        } else {
            Some(info.iIcon)
        }
    }

    pub fn blit(rgba: &mut [u8], slot: u32, path: &Path) -> bool {
        ensure_com();
        if let Some(icon) = jumbo_icon(path).or_else(|| large_icon(path)) {
            let drawn = draw_icon(rgba, slot, icon);
            unsafe { DestroyIcon(icon) };
            return drawn;
        }
        false
    }

    fn jumbo_icon(path: &Path) -> Option<*mut core::ffi::c_void> {
        let index = sys_index(path)?;
        let list = image_list()?;
        // IImageList::GetIcon is vtable slot 10 (3 IUnknown + 7).
        type GetIcon = unsafe extern "system" fn(
            *mut core::ffi::c_void,
            i32,
            u32,
            *mut *mut core::ffi::c_void,
        ) -> i32;
        unsafe {
            let vtbl = *(list as *mut *mut usize);
            let get_icon: GetIcon = std::mem::transmute(*vtbl.add(10));
            let mut icon = std::ptr::null_mut();
            let hr = get_icon(list, index, 1, &mut icon);
            if hr >= 0 && !icon.is_null() {
                Some(icon)
            } else {
                None
            }
        }
    }

    fn image_list() -> Option<*mut core::ffi::c_void> {
        use std::sync::Mutex;
        static LIST: Mutex<Option<usize>> = Mutex::new(None);
        let mut guard = LIST.lock().ok()?;
        if let Some(ptr) = *guard {
            return Some(ptr as *mut core::ffi::c_void);
        }
        let mut out = std::ptr::null_mut();
        let hr = unsafe { SHGetImageList(SHIL_JUMBO as i32, &IID_IIMAGE_LIST, &mut out) };
        if hr < 0 || out.is_null() {
            return None;
        }
        *guard = Some(out as usize);
        Some(out)
    }

    fn large_icon(path: &Path) -> Option<*mut core::ffi::c_void> {
        let wide = wide_path(path)?;
        let mut info = SHFILEINFOW {
            hIcon: std::ptr::null_mut(),
            iIcon: -1,
            dwAttributes: 0,
            szDisplayName: [0; 260],
            szTypeName: [0; 80],
        };
        let ok = unsafe {
            SHGetFileInfoW(
                wide.as_ptr(),
                0,
                &mut info,
                std::mem::size_of::<SHFILEINFOW>() as u32,
                SHGFI_ICON | SHGFI_LARGEICON,
            )
        };
        if ok == 0 || info.hIcon.is_null() {
            None
        } else {
            Some(info.hIcon)
        }
    }

    fn draw_icon(rgba: &mut [u8], slot: u32, icon: *mut core::ffi::c_void) -> bool {
        unsafe {
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: CELL as i32,
                    biHeight: -(CELL as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB,
                    biSizeImage: 0,
                    biXPelsPerMeter: 0,
                    biYPelsPerMeter: 0,
                    biClrUsed: 0,
                    biClrImportant: 0,
                },
                bmiColors: [windows_sys::Win32::Graphics::Gdi::RGBQUAD { rgbBlue: 0, rgbGreen: 0, rgbRed: 0, rgbReserved: 0 }; 1],
            };
            let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
            let screen = GetDC(std::ptr::null_mut());
            let dib = CreateDIBSection(screen, &bmi, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
            if dib.is_null() || bits.is_null() {
                ReleaseDC(std::ptr::null_mut(), screen);
                return false;
            }
            std::ptr::write_bytes(bits as *mut u8, 0, (CELL * CELL * 4) as usize);
            let mem = CreateCompatibleDC(screen);
            let old = SelectObject(mem, dib);
            DrawIconEx(mem, 0, 0, icon, CELL as i32, CELL as i32, 0, std::ptr::null_mut(), DI_NORMAL);
            SelectObject(mem, old);
            DeleteDC(mem);
            ReleaseDC(std::ptr::null_mut(), screen);

            let src = std::slice::from_raw_parts(bits as *const u8, (CELL * CELL * 4) as usize);
            blit_bgra(rgba, slot, src);
            DeleteObject(dib);
            true
        }
    }

    fn blit_bgra(rgba: &mut [u8], slot: u32, src: &[u8]) {
        let col = slot % COLS;
        let row = slot / COLS;
        let x0 = col * CELL;
        let y0 = row * CELL;
        let mut max_a = 0u8;
        for px in src.chunks_exact(4) {
            max_a = max_a.max(px[3]);
        }
        for y in 0..CELL {
            for x in 0..CELL {
                let s = ((y * CELL + x) * 4) as usize;
                let b = src[s] as f32;
                let g = src[s + 1] as f32;
                let r = src[s + 2] as f32;
                let a = src[s + 3] as f32 / 255.0;
                let (r, g, b) = if max_a < 8 {
                    (r, g, b)
                } else {
                    // DrawIconEx writes premultiplied BGRA. Lay it on a light card.
                    let card = 236.0;
                    (r + card * (1.0 - a), g + card * (1.0 - a), b + card * (1.0 - a))
                };
                let i = ((y0 + y) * ATLAS + (x0 + x)) as usize * 4;
                rgba[i] = r.clamp(0.0, 255.0) as u8;
                rgba[i + 1] = g.clamp(0.0, 255.0) as u8;
                rgba[i + 2] = b.clamp(0.0, 255.0) as u8;
                rgba[i + 3] = 255;
            }
        }
    }

    fn wide_path(path: &Path) -> Option<Vec<u16>> {
        let s = path.to_str()?;
        let mut w: Vec<u16> = s.encode_utf16().collect();
        w.push(0);
        Some(w)
    }

    fn ensure_com() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| unsafe {
            CoInitializeEx(std::ptr::null(), COINIT_APARTMENTTHREADED as u32);
        });
    }
}
