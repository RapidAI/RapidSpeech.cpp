use rapidspeech::{version, Context, Error, Options, Speaker, Task, Vad};

#[test]
fn native_version_and_defaults_are_readable() {
    assert!(!version().is_empty());
    assert!(Options::default().threads > 0);
    let music = rapidspeech::default_music_params();
    assert!(music.max_tokens > 0 && music.ode_steps > 0);
}

#[test]
fn invalid_paths_and_failed_loads_return_errors() {
    let options = Options::default();
    assert!(matches!(
        Context::load("bad\0path.gguf", Task::AsrOffline, options),
        Err(Error::InteriorNul(_))
    ));

    let missing = "missing-rapidspeech-rust-smoke-test-model.gguf";
    assert!(matches!(
        Context::load(missing, Task::AsrOffline, options),
        Err(Error::Native {
            code: rapidspeech::sys::RS_ERR_INIT_FAILED,
            ..
        })
    ));
    assert!(matches!(
        Vad::load(missing, options),
        Err(Error::Native { .. })
    ));
    assert!(matches!(
        Speaker::load(missing, options),
        Err(Error::Native { .. })
    ));
}
