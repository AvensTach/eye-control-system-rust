use anyhow::Result;
use opencv::{
    core::{self, Mat, Point, Rect},
    prelude::*,
};

/// Share of the eye box height, from the top, that usually contains the eyebrow.
const EYEBROW_SHARE: f32 = 0.3;

/// Finds the pupil as the darkest pixel of the eye box below the eyebrow.
pub fn locate(gray: &Mat, eye: Rect) -> Result<Point> {
    let eyebrow_height = (eye.height as f32 * EYEBROW_SHARE) as i32;
    let search_area = Rect::new(
        eye.x,
        eye.y + eyebrow_height,
        eye.width,
        eye.height - eyebrow_height,
    );
    let region = gray.roi(search_area)?;

    let mut darkest = Point::default();
    core::min_max_loc(
        &region,
        None,
        None,
        Some(&mut darkest),
        None,
        &core::no_array(),
    )?;

    Ok(darkest + search_area.tl())
}
