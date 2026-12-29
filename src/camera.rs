use anyhow::{Result, bail};
use opencv::{
    core::{self, Mat},
    prelude::*,
    videoio::{self, VideoCapture},
};

const HORIZONTAL_FLIP: i32 = 1;

pub struct Camera {
    capture: VideoCapture,
}

impl Camera {
    pub fn open(index: i32) -> Result<Self> {
        let capture = VideoCapture::new(index, videoio::CAP_ANY)?;
        if !capture.is_opened()? {
            bail!("failed to open camera with index {index}");
        }
        Ok(Self { capture })
    }

    /// Returns the next frame mirrored horizontally, so the picture behaves like a mirror.
    pub fn next_frame(&mut self) -> Result<Mat> {
        let mut raw = Mat::default();
        if !self.capture.read(&mut raw)? || raw.empty() {
            bail!("camera returned an empty frame");
        }

        let mut mirrored = Mat::default();
        core::flip(&raw, &mut mirrored, HORIZONTAL_FLIP)?;
        Ok(mirrored)
    }
}
