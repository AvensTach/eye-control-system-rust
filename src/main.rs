mod camera;
mod cursor;
mod detection;
mod overlay;
mod pupil;

use anyhow::Result;
use opencv::highgui;

use camera::Camera;
use cursor::{CursorController, GazeRange, Span};
use detection::{Face, FaceTracker};

const CAMERA_INDEX: i32 = 0;
const WINDOW_NAME: &str = "Pupil Cursor";
const FRAME_DELAY_MS: i32 = 1;

const KEY_ESCAPE: i32 = 27;
const KEY_QUIT: i32 = 'q' as i32;
const KEY_TOGGLE_CURSOR: i32 = 'c' as i32;

const GAZE_RANGE: GazeRange = GazeRange {
    horizontal: Span {
        start: 0.35,
        end: 0.65,
    },
    vertical: Span {
        start: 0.45,
        end: 0.75,
    },
};

fn main() -> Result<()> {
    let mut camera = Camera::open(CAMERA_INDEX)?;
    let mut tracker = FaceTracker::new()?;
    let mut cursor = CursorController::new(GAZE_RANGE)?;
    let mut cursor_enabled = false;

    highgui::named_window(WINDOW_NAME, highgui::WINDOW_AUTOSIZE)?;

    loop {
        let mut frame = camera.next_frame()?;
        let face = tracker.detect(&frame)?;

        if cursor_enabled && let Some(gaze) = face.as_ref().and_then(Face::gaze) {
            cursor.move_to(gaze)?;
        }

        overlay::draw(&mut frame, face.as_ref(), cursor_enabled)?;
        highgui::imshow(WINDOW_NAME, &frame)?;

        match highgui::wait_key(FRAME_DELAY_MS)? {
            KEY_ESCAPE | KEY_QUIT => break,
            KEY_TOGGLE_CURSOR => cursor_enabled = !cursor_enabled,
            _ => {}
        }
    }

    highgui::destroy_all_windows()?;
    Ok(())
}
