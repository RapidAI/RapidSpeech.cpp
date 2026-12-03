use std::{
    env,
    error::Error,
    ffi::{c_char, CStr, CString},
    path::Path,
    ptr::NonNull,
};

use hound::{SampleFormat, WavReader};
use rapidspeech::{sys, Options};

const USAGE: &str = "usage: jev <offline|stream> <model.gguf> <16 kHz mono input.wav>";
const CHOICE: &str = r#"{
    "task": "choice",
    "question_id": "language",
    "question": "What language is spoken in the audio?",
    "criteria": ["Mandarin Chinese", "English", "Japanese"]
}"#;
const VAD: &str = r#"{
    "task": "noul",
    "question_id": "vad",
    "question": "Is human speech active now?",
    "criteria": {
        "true": "Human speech is active now.",
        "false": "No human speech is active now."
    },
    "pad_final_chunk": true
}"#;

struct Model(NonNull<sys::rs_jev_model_t>);

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { sys::rs_jev_model_free(self.0.as_ptr()) };
    }
}

struct Stream(NonNull<sys::rs_jev_stream_t>);

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { sys::rs_jev_stream_free(self.0.as_ptr()) };
    }
}

fn native_error(operation: &str, error: &sys::rs_error_info_t) -> String {
    // The native API always NUL-terminates this array.
    let message = unsafe { CStr::from_ptr(error.message.as_ptr()) }.to_string_lossy();
    format!("{operation} failed ({}): {message}", error.code)
}

// A non-null result must be a JSON buffer allocated by the Jev C API.
unsafe fn print_json(
    operation: &str,
    result: *mut c_char,
    error: &sys::rs_error_info_t,
) -> Result<(), Box<dyn Error>> {
    if result.is_null() {
        return Err(native_error(operation, error).into());
    }

    let json = unsafe { CStr::from_ptr(result) }
        .to_string_lossy()
        .into_owned();
    unsafe { sys::rs_jev_json_free(result) };
    println!("{json}");
    Ok(())
}

fn read_mono_wav(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    if spec.channels != 1 || spec.sample_rate != sys::RS_JEV_SAMPLE_RATE {
        return Err("expected a 16 kHz mono WAV".into());
    }
    let pcm = match spec.sample_format {
        SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?,
        SampleFormat::Int => {
            let scale = 2_f32.powi(i32::from(spec.bits_per_sample) - 1);
            reader
                .samples::<i32>()
                .map(|sample| Ok(sample? as f32 / scale))
                .collect::<Result<Vec<_>, hound::Error>>()?
        }
    };
    if pcm.is_empty() {
        return Err("input WAV contains no samples".into());
    }
    Ok(pcm)
}

fn classify(model: &Model, pcm: &[f32]) -> Result<(), Box<dyn Error>> {
    let request = CString::new(CHOICE)?;
    let clip = sys::rs_jev_audio_t {
        samples: pcm.as_ptr(),
        count: pcm.len(),
    };
    let mut error = sys::rs_error_info_t::default();
    let output =
        unsafe { sys::rs_jev_classify(model.0.as_ptr(), request.as_ptr(), &clip, 1, &mut error) };
    unsafe { print_json("classifying audio", output, &error) }
}

fn stream_vad(model: &Model, pcm: &[f32]) -> Result<(), Box<dyn Error>> {
    let request = CString::new(VAD)?;
    let mut error = sys::rs_error_info_t::default();
    let stream =
        unsafe { sys::rs_jev_stream_start(model.0.as_ptr(), request.as_ptr(), &mut error) };
    let stream =
        Stream(NonNull::new(stream).ok_or_else(|| native_error("starting stream", &error))?);

    for chunk in pcm.chunks(sys::RS_JEV_CHUNK_SAMPLES as usize) {
        let output = unsafe {
            sys::rs_jev_stream_push(stream.0.as_ptr(), chunk.as_ptr(), chunk.len(), &mut error)
        };
        unsafe { print_json("pushing stream audio", output, &error) }?;
    }
    let output = unsafe { sys::rs_jev_stream_finish(stream.0.as_ptr(), &mut error) };
    unsafe { print_json("finishing stream", output, &error) }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let mode = args.next().ok_or(USAGE)?;
    if mode == "--help" || mode == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let run = match mode.to_str() {
        Some("offline") => classify,
        Some("stream") => stream_vad,
        _ => return Err(USAGE.into()),
    };
    let model_path = args.next().ok_or(USAGE)?;
    let wav_path = args.next().ok_or(USAGE)?;
    if args.next().is_some() {
        return Err(USAGE.into());
    }

    let pcm = read_mono_wav(Path::new(&wav_path))?;
    let model_path = CString::new(model_path.as_encoded_bytes())?;
    let options = Options::default();
    let mut error = sys::rs_error_info_t::default();
    let model = unsafe {
        sys::rs_jev_model_load(
            model_path.as_ptr(),
            options.threads,
            options.use_gpu,
            &mut error,
        )
    };
    let model =
        Model(NonNull::new(model).ok_or_else(|| native_error("loading Jev model", &error))?);
    run(&model, &pcm)
}
