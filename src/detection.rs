use anyhow::{Result, bail};
use opencv::{
    core::{self, FileStorage, Mat, Point, Rect, Size, Vector},
    imgproc,
    objdetect::CascadeClassifier,
    prelude::*,
};

use crate::pupil;

const FACE_CASCADE: &str =
    include_str!("../assets/haarcascades/haarcascade_frontalface_default.xml");
const EYE_CASCADE: &str = include_str!("../assets/haarcascades/haarcascade_eye.xml");

const SCALE_FACTOR: f64 = 1.1;
const MIN_NEIGHBORS: i32 = 5;
const MIN_FACE_SIZE: i32 = 120;
const MIN_EYE_TO_FACE_RATIO: i32 = 8;
const EYES_PER_FACE: usize = 2;

/// Pupil position inside the eye box, where both axes are in the `0.0..=1.0` range.
#[derive(Debug, Clone, Copy)]
pub struct Gaze {
    pub x: f32,
    pub y: f32,
}

pub struct Eye {
    pub bounds: Rect,
    pub pupil: Point,
}

impl Eye {
    fn gaze(&self) -> Gaze {
        Gaze {
            x: (self.pupil.x - self.bounds.x) as f32 / self.bounds.width as f32,
            y: (self.pupil.y - self.bounds.y) as f32 / self.bounds.height as f32,
        }
    }
}

pub struct Face {
    pub bounds: Rect,
    pub eyes: Vec<Eye>,
}

impl Face {
    /// Average gaze of all detected eyes, or `None` when no eye was found.
    pub fn gaze(&self) -> Option<Gaze> {
        if self.eyes.is_empty() {
            return None;
        }

        let count = self.eyes.len() as f32;
        let (sum_x, sum_y) = self
            .eyes
            .iter()
            .map(Eye::gaze)
            .fold((0.0, 0.0), |(x, y), gaze| (x + gaze.x, y + gaze.y));

        Some(Gaze {
            x: sum_x / count,
            y: sum_y / count,
        })
    }
}

pub struct FaceTracker {
    face_cascade: CascadeClassifier,
    eye_cascade: CascadeClassifier,
}

impl FaceTracker {
    pub fn new() -> Result<Self> {
        Ok(Self {
            face_cascade: load_cascade(FACE_CASCADE)?,
            eye_cascade: load_cascade(EYE_CASCADE)?,
        })
    }

    pub fn detect(&mut self, frame: &Mat) -> Result<Option<Face>> {
        let mut gray = Mat::default();
        imgproc::cvt_color_def(frame, &mut gray, imgproc::COLOR_BGR2GRAY)?;

        let Some(bounds) = self.find_largest_face(&gray)? else {
            return Ok(None);
        };
        let eyes = self.find_eyes(&gray, bounds)?;

        Ok(Some(Face { bounds, eyes }))
    }

    fn find_largest_face(&mut self, gray: &Mat) -> Result<Option<Rect>> {
        let mut faces = Vector::<Rect>::new();
        self.face_cascade.detect_multi_scale(
            gray,
            &mut faces,
            SCALE_FACTOR,
            MIN_NEIGHBORS,
            0,
            Size::new(MIN_FACE_SIZE, MIN_FACE_SIZE),
            Size::default(),
        )?;

        Ok(faces.iter().max_by_key(Rect::area))
    }

    fn find_eyes(&mut self, gray: &Mat, face: Rect) -> Result<Vec<Eye>> {
        // Eyes are searched only in the upper half of the face, which excludes the nose and mouth.
        let upper_face = Rect::new(face.x, face.y, face.width, face.height / 2);
        let region = gray.roi(upper_face)?;

        let min_eye_size = face.width / MIN_EYE_TO_FACE_RATIO;
        let mut candidates = Vector::<Rect>::new();
        self.eye_cascade.detect_multi_scale(
            &region,
            &mut candidates,
            SCALE_FACTOR,
            MIN_NEIGHBORS,
            0,
            Size::new(min_eye_size, min_eye_size),
            Size::default(),
        )?;

        let mut eye_rects: Vec<Rect> = candidates.to_vec();
        eye_rects.sort_by_key(|rect| std::cmp::Reverse(rect.area()));
        eye_rects.truncate(EYES_PER_FACE);
        eye_rects.sort_by_key(|rect| rect.x);

        eye_rects
            .into_iter()
            .map(|rect| {
                let bounds = rect + upper_face.tl();
                let pupil = pupil::locate(gray, bounds)?;
                Ok(Eye { bounds, pupil })
            })
            .collect()
    }
}

/// Loads a cascade from XML kept in memory, which avoids OpenCV failing on non-ASCII file paths.
fn load_cascade(xml: &str) -> Result<CascadeClassifier> {
    let storage = FileStorage::new(xml, core::FileStorage_READ | core::FileStorage_MEMORY, "")?;

    let mut classifier = CascadeClassifier::default()?;
    if !classifier.read(&storage.get_first_top_level_node()?)? {
        bail!("failed to parse cascade classifier");
    }
    Ok(classifier)
}
