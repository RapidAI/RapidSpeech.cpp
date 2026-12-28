use std::{env, error::Error};

use hound::{SampleFormat, WavSpec, WavWriter};
use rapidspeech::{Context, Options, Task};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let usage = "usage: music <model.gguf> <style> <output.wav> [lyrics] [max_tokens] [steps]";
    let model = args.next().ok_or(usage)?;
    let style = args.next().ok_or(usage)?;
    let output = args.next().ok_or(usage)?;
    let style = style.to_str().ok_or("style must be valid UTF-8")?;
    let lyrics = args.next();
    let lyrics = lyrics
        .as_deref()
        .map(|s| s.to_str().ok_or(usage))
        .transpose()?;

    let mut context = Context::load(model, Task::TextToMusic, Options::default())?;
    let mut params = rapidspeech::default_music_params();
    params.seed = 42;
    params.max_tokens = args
        .next()
        .map(|s| s.to_string_lossy().parse())
        .transpose()?
        .unwrap_or(750);
    params.ode_steps = args
        .next()
        .map(|s| s.to_string_lossy().parse())
        .transpose()?
        .unwrap_or(16);
    context.set_music_params(&params)?;
    let pcm = context.generate_music(style, lyrics)?;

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
