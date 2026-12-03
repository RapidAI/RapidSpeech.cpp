use std::{env, error::Error};

use hound::{SampleFormat, WavReader};
use rapidspeech::{Context, Options, Task};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let model = args.next().ok_or("usage: asr <model.gguf> <input.wav>")?;
    let audio = args.next().ok_or("usage: asr <model.gguf> <input.wav>")?;

    let mut reader = WavReader::open(audio)?;
    let spec = reader.spec();
    let mut context = Context::load(model, Task::AsrOffline, Options::default())?;
    let sample_rate = context.metadata().sample_rate;
    if spec.channels != 1 || spec.sample_rate != sample_rate as u32 {
        return Err(format!("expected a mono WAV at {sample_rate} Hz").into());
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
    context.push_audio(&pcm)?;
    if context.process()? {
        println!("{}", context.text_output()?);
    }
    Ok(())
}
