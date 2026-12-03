use std::{path::Path, ptr::NonNull};

use crate::{
    check_status, clear_error, model_path, native_error, sample_count, sys, Error, Options, Result,
};

/// An owned CAMPPlus speaker embedding model.
#[derive(Debug)]
pub struct Speaker(NonNull<sys::rs_speaker_t>);

impl Speaker {
    pub fn load(path: impl AsRef<Path>, options: Options) -> Result<Self> {
        let path = model_path(path.as_ref(), options)?;
        clear_error();
        let raw = unsafe {
            sys::rs_speaker_init_from_file(path.as_ptr(), options.threads, options.use_gpu)
        };
        NonNull::new(raw)
            .map(Self)
            .ok_or_else(|| native_error("loading speaker model", sys::RS_ERR_MODEL_LOAD_FAILED))
    }

    pub fn sample_rate(&self) -> i32 {
        unsafe { sys::rs_speaker_sample_rate(self.0.as_ptr()) }
    }

    /// Compute a normalized embedding from mono PCM at the model's sample rate.
    pub fn embed(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        let count = sample_count(pcm)?;
        let dim = unsafe { sys::rs_speaker_dim(self.0.as_ptr()) };
        if dim <= 0 {
            return Err(Error::InvalidOutput("invalid speaker embedding dimension"));
        }
        let mut embedding = vec![0.0; dim as usize];
        check_status("computing speaker embedding", || unsafe {
            sys::rs_speaker_embed(
                self.0.as_ptr(),
                pcm.as_ptr(),
                count,
                embedding.as_mut_ptr(),
                dim,
            )
        })?;
        Ok(embedding)
    }
}

impl Drop for Speaker {
    fn drop(&mut self) {
        unsafe { sys::rs_speaker_free(self.0.as_ptr()) };
    }
}
