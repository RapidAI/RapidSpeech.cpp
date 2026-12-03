use std::{path::Path, ptr::NonNull};

use crate::{
    check_status, clear_error, copy_c_string, count_i32, model_path, native_error, sample_count,
    sys, Error, Options, Result,
};

pub use sys::{rs_vad_frame_t as VadFrame, rs_vad_segment_t as VadSegment};

/// A voice activity detector for 16 kHz mono PCM.
#[derive(Debug)]
pub struct Vad(NonNull<sys::rs_vad_t>);

impl Vad {
    pub fn load(path: impl AsRef<Path>, options: Options) -> Result<Self> {
        let path = model_path(path.as_ref(), options)?;
        clear_error();
        let raw =
            unsafe { sys::rs_vad_init_from_file(path.as_ptr(), options.threads, options.use_gpu) };
        NonNull::new(raw)
            .map(Self)
            .ok_or_else(|| native_error("loading VAD model", sys::RS_ERR_MODEL_LOAD_FAILED))
    }

    pub fn architecture(&self) -> String {
        unsafe { copy_c_string(sys::rs_vad_get_arch(self.0.as_ptr())) }
    }

    pub fn reset(&mut self) -> Result<()> {
        check_status("resetting VAD", || unsafe {
            sys::rs_vad_reset(self.0.as_ptr())
        })
    }

    pub fn set_threshold(&mut self, threshold: f32) -> Result<()> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(Error::InvalidInput("VAD threshold must be in [0, 1]"));
        }
        check_status("setting VAD threshold", || unsafe {
            sys::rs_vad_set_threshold(self.0.as_ptr(), threshold)
        })
    }

    pub fn push_audio(&mut self, pcm: &[f32]) -> Result<()> {
        let count = sample_count(pcm)?;
        check_status("pushing VAD audio", || unsafe {
            sys::rs_vad_push_audio(self.0.as_ptr(), pcm.as_ptr(), count)
        })
    }

    pub fn is_speech(&self) -> bool {
        unsafe { sys::rs_vad_is_speech(self.0.as_ptr()) == 1 }
    }

    pub fn probability(&self) -> f32 {
        unsafe { sys::rs_vad_get_probability(self.0.as_ptr()) }
    }

    /// Drain completed segments into `out` and return how many were written.
    pub fn drain_segments(&mut self, out: &mut [VadSegment]) -> Result<usize> {
        let capacity = count_i32(out.len())?;
        let count =
            unsafe { sys::rs_vad_drain_segments(self.0.as_ptr(), out.as_mut_ptr(), capacity) };
        Ok(count as usize)
    }

    /// Drain frame events into `out` and return how many were written.
    pub fn drain_frames(&mut self, out: &mut [VadFrame]) -> Result<usize> {
        let capacity = count_i32(out.len())?;
        let count =
            unsafe { sys::rs_vad_drain_frames(self.0.as_ptr(), out.as_mut_ptr(), capacity) };
        Ok(count as usize)
    }
}

impl Drop for Vad {
    fn drop(&mut self) {
        unsafe { sys::rs_vad_free(self.0.as_ptr()) };
    }
}
