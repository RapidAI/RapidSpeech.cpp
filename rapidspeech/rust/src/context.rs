use std::{
    ffi::CString,
    mem::size_of,
    path::Path,
    ptr::{self, NonNull},
    slice,
    sync::Mutex,
};

use crate::{
    check_status, clear_error, copy_c_string, model_path, native_error, sample_count, sys, Error,
    Options, Result,
};

/// Inference mode passed to the native runtime at model load time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    AsrOffline,
    AsrOnline,
    TtsOffline,
    SpeechLlm,
    TextToMusic,
}

impl Task {
    fn as_raw(self) -> sys::rs_task_type_t {
        match self {
            Self::AsrOffline => sys::RS_TASK_ASR_OFFLINE,
            Self::AsrOnline => sys::RS_TASK_ASR_ONLINE,
            Self::TtsOffline => sys::RS_TASK_TTS_OFFLINE,
            Self::SpeechLlm => sys::RS_TASK_E2E_SPEECH_LLM,
            Self::TextToMusic => sys::RS_TASK_T2M,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelMetadata {
    pub architecture: String,
    pub sample_rate: i32,
    pub mel_bins: i32,
    pub vocabulary_size: i32,
    pub audio_channels: i32,
}

// The C API returns offline transcription in a process-wide mutable string.
static TEXT_OUTPUT_LOCK: Mutex<()> = Mutex::new(());

/// An owned inference context. Use it on the thread that loads it.
#[derive(Debug)]
pub struct Context {
    raw: NonNull<sys::rs_context_t>,
    // Native architectures can refer to params.model_path after initialization.
    _model_path: CString,
}

impl Context {
    /// Load a model from a GGUF file with the native audio defaults.
    pub fn load(path: impl AsRef<Path>, task: Task, options: Options) -> Result<Self> {
        let path = model_path(path.as_ref(), options)?;
        let mut params = unsafe { sys::rs_default_params() };
        params.model_path = path.as_ptr();
        params.task_type = task.as_raw();
        params.n_threads = options.threads;
        params.use_gpu = options.use_gpu;

        clear_error();
        let raw = NonNull::new(unsafe { sys::rs_init_from_file(params) })
            .ok_or_else(|| native_error("loading model", sys::RS_ERR_INIT_FAILED))?;
        Ok(Self {
            raw,
            _model_path: path,
        })
    }

    pub fn metadata(&self) -> ModelMetadata {
        let meta = unsafe { sys::rs_get_model_meta(self.raw.as_ptr()) };
        ModelMetadata {
            architecture: unsafe { copy_c_string(meta.arch_name.as_ptr()) },
            sample_rate: meta.audio_sample_rate,
            mel_bins: meta.n_mels,
            vocabulary_size: meta.vocab_size,
            audio_channels: meta.audio_channels,
        }
    }

    pub fn backend_name(&self) -> String {
        unsafe { copy_c_string(sys::rs_get_backend_name(self.raw.as_ptr())) }
    }

    /// Queue mono PCM in [-1, 1] at the model's input sample rate.
    pub fn push_audio(&mut self, pcm: &[f32]) -> Result<()> {
        let count = sample_count(pcm)?;
        check_status("pushing audio", || unsafe {
            sys::rs_push_audio(self.raw.as_ptr(), pcm.as_ptr(), count)
        })
    }

    pub fn push_text(&mut self, text: &str) -> Result<()> {
        let text = CString::new(text)?;
        check_status("pushing text", || unsafe {
            sys::rs_push_text(self.raw.as_ptr(), text.as_ptr())
        })
    }

    /// Set the sampling and flow parameters for subsequent music requests.
    pub fn set_music_params(&mut self, params: &sys::rs_music_params_t) -> Result<()> {
        check_status("setting music parameters", || unsafe {
            sys::rs_set_music_params(self.raw.as_ptr(), params)
        })
    }

    /// Generate an owned interleaved PCM buffer. Omit lyrics for an instrumental.
    pub fn generate_music(&mut self, style: &str, lyrics: Option<&str>) -> Result<Vec<f32>> {
        let style = CString::new(style)?;
        let lyrics = CString::new(lyrics.unwrap_or_default())?;
        check_status("setting music input", || unsafe {
            sys::rs_push_music_input(self.raw.as_ptr(), style.as_ptr(), lyrics.as_ptr())
        })?;
        check_status("generating music", || unsafe {
            sys::rs_generate_music(self.raw.as_ptr())
        })?;
        let pcm = self.audio_output()?;
        if pcm.is_empty() {
            return Err(Error::InvalidOutput("empty music output"));
        }
        Ok(pcm)
    }

    /// Configure a model's language, voice description and seed before pushing text.
    pub fn set_tts_params(
        &mut self,
        instruct: Option<&str>,
        language: Option<&str>,
        seed: i32,
    ) -> Result<()> {
        let instruct = instruct.map(CString::new).transpose()?;
        let language = language.map(CString::new).transpose()?;
        check_status("setting TTS parameters", || unsafe {
            sys::rs_set_tts_params(
                self.raw.as_ptr(),
                instruct
                    .as_ref()
                    .map_or(ptr::null(), |value| value.as_ptr()),
                language
                    .as_ref()
                    .map_or(ptr::null(), |value| value.as_ptr()),
                seed,
            )
        })
    }

    pub fn push_reference_audio(&mut self, pcm: &[f32], sample_rate: i32) -> Result<()> {
        let count = sample_count(pcm)?;
        if sample_rate <= 0 {
            return Err(Error::InvalidInput("sample rate must be positive"));
        }
        clear_error();
        let status = unsafe {
            sys::rs_push_reference_audio(self.raw.as_ptr(), pcm.as_ptr(), count, sample_rate)
        };
        if status == 0 {
            Ok(())
        } else {
            Err(native_error(
                "pushing reference audio",
                sys::RS_ERR_INFERENCE_FAILED,
            ))
        }
    }

    pub fn push_reference_text(&mut self, text: &str) -> Result<()> {
        let text = CString::new(text)?;
        check_status("pushing reference text", || unsafe {
            sys::rs_push_reference_text(self.raw.as_ptr(), text.as_ptr())
        })
    }

    /// Run one inference step. `true` represents a positive native status.
    /// Offline TTS returns `false` when finished and can still have PCM to drain.
    pub fn process(&mut self) -> Result<bool> {
        clear_error();
        let status = unsafe { sys::rs_process(self.raw.as_ptr()) };
        if status < 0 {
            Err(native_error(
                "processing input",
                sys::RS_ERR_INFERENCE_FAILED,
            ))
        } else {
            Ok(status > 0)
        }
    }

    /// Read the transcription into a Rust-owned string. Some models drain it on read.
    pub fn text_output(&mut self) -> Result<String> {
        let _lock = TEXT_OUTPUT_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        self.read_text(sys::rs_get_text_output)
    }

    /// Drain generated PCM into an owned buffer. Multichannel samples are interleaved.
    pub fn audio_output(&mut self) -> Result<Vec<f32>> {
        clear_error();
        let mut pcm = ptr::null_mut();
        let count = unsafe { sys::rs_get_audio_output(self.raw.as_ptr(), &mut pcm) };
        match count {
            ..=-1 => Err(native_error("reading audio", sys::RS_ERR_INFERENCE_FAILED)),
            0 => Ok(Vec::new()),
            count if pcm.is_null() || count as usize > isize::MAX as usize / size_of::<f32>() => {
                Err(Error::InvalidOutput("invalid native PCM buffer"))
            }
            // The buffer is owned by the context and stays live until the next call.
            count => Ok(unsafe { slice::from_raw_parts(pcm, count as usize) }.to_vec()),
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        check_status("resetting context", || unsafe {
            sys::rs_reset(self.raw.as_ptr())
        })
    }

    /// Check whether this model supports the true streaming ASR methods.
    pub fn supports_asr_stream(&self) -> bool {
        unsafe { sys::rs_asr_stream_supported(self.raw.as_ptr()) }
    }

    /// Set the native streaming chunk length in fbank frames (10 ms each).
    pub fn set_asr_stream_chunk_len(&mut self, frames: i32) -> Result<()> {
        check_status("setting streaming chunk length", || unsafe {
            sys::rs_asr_stream_set_chunk_len(self.raw.as_ptr(), frames)
        })
    }

    /// Feed a packet of 16 kHz mono PCM. `true` indicates that text was updated.
    pub fn push_asr_stream_audio(&mut self, pcm: &[f32]) -> Result<bool> {
        let count = sample_count(pcm)?;
        clear_error();
        let status = unsafe { sys::rs_asr_stream_push(self.raw.as_ptr(), pcm.as_ptr(), count) };
        if status < 0 {
            Err(native_error(
                "pushing streaming audio",
                sys::RS_ERR_INFERENCE_FAILED,
            ))
        } else {
            Ok(status > 0)
        }
    }

    pub fn asr_stream_text(&mut self) -> Result<String> {
        self.read_text(sys::rs_asr_stream_get_text)
    }

    pub fn finish_asr_stream(&mut self) -> Result<()> {
        check_status("finishing ASR stream", || unsafe {
            sys::rs_asr_stream_finish(self.raw.as_ptr())
        })
    }

    pub fn reset_asr_stream(&mut self) -> Result<()> {
        check_status("resetting ASR stream", || unsafe {
            sys::rs_asr_stream_reset(self.raw.as_ptr())
        })
    }

    fn read_text(
        &mut self,
        get: unsafe extern "C" fn(*mut sys::rs_context_t) -> *const std::ffi::c_char,
    ) -> Result<String> {
        clear_error();
        let text = unsafe { get(self.raw.as_ptr()) };
        if unsafe { sys::rs_get_last_error() }.code != sys::RS_OK {
            return Err(native_error("reading text", sys::RS_ERR_INFERENCE_FAILED));
        }
        Ok(unsafe { copy_c_string(text) })
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { sys::rs_free(self.raw.as_ptr()) };
    }
}
