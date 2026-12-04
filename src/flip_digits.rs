//! Printed split-flap leaves with a shared baseline and tabular numerals.
use ab_glyph::{point, Font, FontRef, PxScale};

pub const DIGIT_W: u32 = 128;
pub const DIGIT_H: u32 = 128;
pub const DIGIT_COUNT: u32 = 10;

pub fn digit_atlas_rgba() -> Vec<u8> {
    let font = FontRef::try_from_slice(epaint_default_fonts::HACK_REGULAR).expect("bundled Hack font");
    let width = DIGIT_W * DIGIT_COUNT;
    let paper = [28u8, 29, 30, 255];
    let ink = [242u8, 236, 218];
    let mut pixels = paper.repeat((width * DIGIT_H) as usize);
    for digit in 0..DIGIT_COUNT {
        let ch = char::from_digit(digit, 10).unwrap();
        let glyph = font.glyph_id(ch).with_scale_and_position(PxScale::from(143.0), point(0.0, 0.0));
        let outline = font.outline_glyph(glyph).unwrap();
        let bounds = outline.px_bounds();
        let left = (DIGIT_W - bounds.width() as u32) / 2 + digit * DIGIT_W;
        let top = (110 + bounds.min.y as i32) as u32;
        outline.draw(|x, y, coverage| {
            let i = (((top + y) * width + left + x) * 4) as usize;
            for c in 0..3 {
                pixels[i + c] = (paper[c] as f32 + coverage * (ink[c] - paper[c]) as f32) as u8;
            }
        });
    }
    pixels
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_digit_has_ink_on_both_leaves_and_clear_margins() {
        let atlas = digit_atlas_rgba();
        let stride = (DIGIT_W * DIGIT_COUNT * 4) as usize;
        for digit in 0..DIGIT_COUNT {
            let mut leaves = [false; 2];
            for y in 0..DIGIT_H {
                for x in 0..DIGIT_W {
                    let pixel = y as usize * stride + ((digit * DIGIT_W + x) * 4) as usize;
                    if atlas[pixel] > 128 {
                        assert!(x > 0 && x + 1 < DIGIT_W && y > 0 && y + 1 < DIGIT_H);
                        leaves[(y / (DIGIT_H / 2)) as usize] = true;
                    }
                }
            }
            assert_eq!(leaves, [true, true]);
        }
    }
}