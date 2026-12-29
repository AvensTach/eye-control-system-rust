use anyhow::Result;
use enigo::{Coordinate, Enigo, Mouse, Settings};

use crate::detection::Gaze;

/// Range of relative pupil positions that is stretched over the whole screen axis.
#[derive(Debug, Clone, Copy)]
pub struct Span {
    pub start: f32,
    pub end: f32,
}

impl Span {
    fn project(self, value: f32, length: i32) -> i32 {
        let progress = ((value - self.start) / (self.end - self.start)).clamp(0.0, 1.0);
        (progress * (length - 1) as f32).round() as i32
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GazeRange {
    pub horizontal: Span,
    pub vertical: Span,
}

pub struct CursorController {
    enigo: Enigo,
    screen_width: i32,
    screen_height: i32,
    range: GazeRange,
}

impl CursorController {
    pub fn new(range: GazeRange) -> Result<Self> {
        let enigo = Enigo::new(&Settings::default())?;
        let (screen_width, screen_height) = enigo.main_display()?;

        Ok(Self {
            enigo,
            screen_width,
            screen_height,
            range,
        })
    }

    pub fn move_to(&mut self, gaze: Gaze) -> Result<()> {
        let x = self.range.horizontal.project(gaze.x, self.screen_width);
        let y = self.range.vertical.project(gaze.y, self.screen_height);
        self.enigo.move_mouse(x, y, Coordinate::Abs)?;
        Ok(())
    }
}
