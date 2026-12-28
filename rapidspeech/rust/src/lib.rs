//! Rust bindings for the RapidSpeech.cpp native library.

use std::{
    ffi::{c_char, CStr, CString, NulError},
    fmt,
    path::Path,
};

mod context;
mod speaker;
mod vad;

pub use context::{Context, ModelMetadata, Task};
pub use speaker::Speaker;
pub use vad::{Vad, VadFrame, VadSegment};

/// Raw C API. Callers must follow the pointer, ownership and threading
/// contracts in `include/rapidspeech.h`.
#[allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]
pub mod sys {
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}

/// Native music parameters initialized with the library's sampling defaults.
pub fn default_music_params() -> sys::rs_music_params_t {
    unsafe { sys::rs_default_music_params() }
}

/// Common model loading options.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub threads: i32,
    pub use_gpu: bool,
}

impl Default for Options {
    fn default() -> Self {
        let params = unsafe { sys::rs_default_params() };
        Self {
            threads: params.n_threads,
            use_gpu: params.use_gpu,
        }
    }
}

/// An input validation failure or an error reported by RapidSpeech.
#[derive(Debug)]
pub enum Error {
    InteriorNul(NulError),
    InvalidInput(&'static str),
    InvalidOutput(&'static str),
    Native {
        operation: &'static str,
        code: sys::rs_error_t,
        message: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InteriorNul(error) => error.fmt(f),
            Self::InvalidInput(message) | Self::InvalidOutput(message) => f.write_str(message),
            Self::Native {
                operation,
                code,
                message,
            } if !message.is_empty() => write!(f, "{operation} failed ({code}): {message}"),
            Self::Native {
                operation, code, ..
            } => write!(f, "{operation} failed ({code})"),
        }
    }
}

impl std::error::Error for Error {}

impl From<NulError> for Error {
    fn from(error: NulError) -> Self {
        Self::InteriorNul(error)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Version of the linked native library.
pub fn version() -> String {
    // The native version is a static, NUL-terminated string.
    unsafe { copy_c_string(sys::rs_get_version()) }
}

fn model_path(path: &Path, options: Options) -> Result<CString> {
    if options.threads <= 0 {
        return Err(Error::InvalidInput("threads must be positive"));
    }
    #[cfg(windows)]
    let bytes = path
        .to_str()
        .ok_or(Error::InvalidInput("model path must be valid UTF-8"))?
        .as_bytes();
    #[cfg(not(windows))]
    let bytes = path.as_os_str().as_encoded_bytes();
    Ok(CString::new(bytes)?)
}

fn count_i32(count: usize) -> Result<i32> {
    i32::try_from(count).map_err(|_| Error::InvalidInput("slice exceeds the native length limit"))
}

fn sample_count(pcm: &[f32]) -> Result<i32> {
    if pcm.is_empty() {
        return Err(Error::InvalidInput("PCM must contain at least one sample"));
    }
    count_i32(pcm.len())
}

/// The pointer must be null or refer to a readable C string for this call.
unsafe fn copy_c_string(value: *const c_char) -> String {
    if value.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(value) }
        .to_string_lossy()
        .into_owned()
}

fn clear_error() {
    unsafe { sys::rs_clear_error() };
}

fn native_error(operation: &'static str, fallback: sys::rs_error_t) -> Error {
    let error = unsafe { sys::rs_get_last_error() };
    if error.code == sys::RS_OK {
        return Error::Native {
            operation,
            code: fallback,
            message: String::new(),
        };
    }
    // The native error message is a NUL-terminated array returned by value.
    let message = unsafe { copy_c_string(error.message.as_ptr()) };
    Error::Native {
        operation,
        code: error.code,
        message,
    }
}

fn check_status(operation: &'static str, call: impl FnOnce() -> sys::rs_error_t) -> Result<()> {
    clear_error();
    let code = call();
    if code == sys::RS_OK {
        Ok(())
    } else {
        Err(native_error(operation, code))
    }
}
