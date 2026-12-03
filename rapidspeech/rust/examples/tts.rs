use std::{env, error::Error};

use hound::{SampleFormat, WavSpec, WavWriter};
use rapidspeech::{Context, Options, Task};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let usage = "usage: tts <model.gguf> <text> <output.wav> [language]";
    let model = args.next().ok_or(usage)?;
    let text = args.next().ok_or(usage)?;
    let output = args.next().ok_or(usage)?;
    let text = text.to_str().ok_or("text must be valid UTF-8")?;

    let mut context = Context::load(model, Task::TtsOffline, Options::default())?;
    if let Some(language) = args.next() {
        let language = language.to_str().ok_or("language must be valid UTF-8")?;
        context.set_tts_params(None, Some(language), 42)?;
    }
    context.push_text(text)?;
    context.process()?;
    let pcm = context.audio_output()?;
    if pcm.is_empty() {
        return Err("the model returned no audio".into());
    }

    let meta = context.metadata();
    let spec = WavSpec {
        channels: u16::try_from(meta.audio_channels)?,
        sample_rate: u32::try_from(meta.sample_rate)?,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(output, spec)?;
    for sample in pcm {
        writer.write_sample((sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}
