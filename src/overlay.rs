use anyhow::Result;
use opencv::{
    core::{Mat, Point, Rect, Scalar},
    imgproc,
};

use crate::detection::Face;

const FACE_COLOR: (f64, f64, f64) = (0.0, 255.0, 0.0);
const EYE_COLOR: (f64, f64, f64) = (255.0, 128.0, 0.0);
const PUPIL_COLOR: (f64, f64, f64) = (0.0, 0.0, 255.0);
const TEXT_COLOR: (f64, f64, f64) = (255.0, 255.0, 255.0);

const LINE_THICKNESS: i32 = 2;
const PUPIL_RADIUS: i32 = 3;
const FILLED: i32 = -1;
const TEXT_ORIGIN: Point = Point::new(10, 25);
const TEXT_SCALE: f64 = 0.6;

pub fn draw(frame: &mut Mat, face: Option<&Face>, cursor_enabled: bool) -> Result<()> {
    if let Some(face) = face {
        draw_rect(frame, face.bounds, FACE_COLOR)?;
        for eye in &face.eyes {
            draw_rect(frame, eye.bounds, EYE_COLOR)?;
            imgproc::circle(
                frame,
                eye.pupil,
                PUPIL_RADIUS,
                color(PUPIL_COLOR),
                FILLED,
                imgproc::LINE_AA,
                0,
            )?;
        }
    }

    let status = if cursor_enabled { "ON" } else { "OFF" };
    imgproc::put_text(
        frame,
        &format!("Cursor control: {status}  [C] toggle  [Q/Esc] quit"),
        TEXT_ORIGIN,
        imgproc::FONT_HERSHEY_SIMPLEX,
        TEXT_SCALE,
        color(TEXT_COLOR),
        LINE_THICKNESS,
        imgproc::LINE_AA,
        false,
    )?;
    Ok(())
}

fn draw_rect(frame: &mut Mat, rect: Rect, rgb: (f64, f64, f64)) -> Result<()> {
    imgproc::rectangle(frame, rect, color(rgb), LINE_THICKNESS, imgproc::LINE_8, 0)?;
    Ok(())
}

/// OpenCV expects colors in BGR order, while the constants above are written as RGB.
fn color((red, green, blue): (f64, f64, f64)) -> Scalar {
    Scalar::new(blue, green, red, 0.0)
}
