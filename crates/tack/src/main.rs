#[cfg(feature = "server")]
use tack::server;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};

use sha2::{Digest, Sha256};

use tack_core::{evaluate, parse_json, validate_dataset, Answer, Case, InputDigests, Prediction};

fn read_jsonl<T: serde::de::DeserializeOwned>(
    path: &str,
) -> Result<(Vec<T>, String), Box<dyn std::error::Error>> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut records = Vec::new();
    let mut hasher = Sha256::new();
    let mut total_bytes = 0;
    loop {
        let mut line = String::new();
        let bytes = reader.by_ref().take(1_048_577).read_line(&mut line)?;
        if bytes == 0 {
            break;
        }
        total_bytes += bytes;
        if bytes > 1_048_576 || total_bytes > 134_217_728 || records.len() >= 50_000 {
            return Err("JSONL input exceeds its line, byte, or record limit".into());
        }
        hasher.update(line.as_bytes());
        let record = parse_json(&line).map_err(|error| {
            format!(
                "invalid JSON record {} ({:?})",
                records.len() + 1,
                error.classify()
            )
        })?;
        records.push(record);
    }
    Ok((records, format!("{:x}", hasher.finalize())))
}

fn run() -> Result<u8, Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [command, sub, file] if command == "pack" && sub == "validate" => {
            return pack_validate(file);
        }
        [command, sub, rest @ ..] if command == "daemon" => return daemon_command(sub, rest),
        [command, rest @ ..] if command == "decide-pack" => return decide_pack(rest),
        [command, rest @ ..] if command == "decide" && rest.first().is_some_and(|a| a == "--pack") => {
            return decide_with_pack(rest)
        }
        [command, rest @ ..] if command == "triage" => return triage(rest),
        [command, rest @ ..] if command == "verify" => return verify(rest),
        #[cfg(feature = "checkpoint")]
        [command, rest @ ..] if command == "fit-confidence-release" => {
            return fit_confidence_release(rest)
        }
        #[cfg(feature = "checkpoint")]
        [command, rest @ ..] if command == "score-development-release" => {
            return score_development_release(rest)
        }
        #[cfg(feature = "checkpoint")]
        [command, release, dataset, fit] if command == "score-test-fitted-release" => {
            let fit = read_confidence_fit(fit)?;
            let (cases, digest): (Vec<Case>, _) = read_jsonl(dataset)?;
            validate_dataset(&cases)?;
            let model = &fit.calibration.model;
            let local = tack_runtime::LocalTokenizer::load_release(std::path::Path::new(release))?
                .with_input_format(tack_runtime::InputFormat::parse(&model.input_format)?)?
                .with_score_format(tack_runtime::ScoreFormat::parse(&model.score_format)?)?;
            return print_heldout(&local, &cases, digest, &fit);
        }
        #[cfg(feature = "server")]
        [command, root, model, fit, address] if command == "serve" => {
            let config = server::Config::from_environment(address)?;
            let fit = read_confidence_fit(fit)?;
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            server::run(config, local, fit)?;
        }
        #[cfg(feature = "server")]
        [command, export, fit, address] if command == "serve-trained" => {
            let config = server::Config::from_environment(address)?;
            let fit = read_confidence_fit(fit)?;
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            server::run(config, local, fit)?;
        }
        #[cfg(feature = "checkpoint")]
        [command, root, model, dataset, fit] if command == "score-test-fitted" => {
            let fit = read_confidence_fit(fit)?;
            let (cases, digest): (Vec<Case>, _) = read_jsonl(dataset)?;
            validate_dataset(&cases)?;
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            return print_heldout(&local, &cases, digest, &fit);
        }
        #[cfg(feature = "checkpoint")]
        [command, export, dataset, fit] if command == "score-test-fitted-trained" => {
            let fit = read_confidence_fit(fit)?;
            let (cases, digest): (Vec<Case>, _) = read_jsonl(dataset)?;
            validate_dataset(&cases)?;
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            return print_heldout(&local, &cases, digest, &fit);
        }
        #[cfg(feature = "checkpoint")]
        [command, root, model, input, fit] if command == "decide-fitted" => {
            let input = read_decision_input(input)?;
            let fit = read_confidence_fit(fit)?;
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            println!("{}", serde_json::to_string(&local.decide_fitted(&input, &fit)?)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, export, input, fit] if command == "decide-fitted-trained" => {
            let input = read_decision_input(input)?;
            let fit = read_confidence_fit(fit)?;
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            println!("{}", serde_json::to_string(&local.decide_fitted(&input, &fit)?)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, root, model, dataset, requirements] if command == "fit-confidence" => {
            let requirements = read_threshold_requirements(requirements)?;
            let (cases, _): (Vec<Case>, _) = read_jsonl(dataset)?;
            validate_dataset(&cases)?;
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            let result = local.fit_confidence(&cases, &requirements)?;
            println!("{}", serde_json::to_string(&result)?);
            return Ok(if result.selection.feasible { 0 } else { 2 });
        }
        #[cfg(feature = "checkpoint")]
        [command, export, dataset, requirements] if command == "fit-confidence-trained" => {
            let requirements = read_threshold_requirements(requirements)?;
            let (cases, _): (Vec<Case>, _) = read_jsonl(dataset)?;
            validate_dataset(&cases)?;
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            let result = local.fit_confidence(&cases, &requirements)?;
            println!("{}", serde_json::to_string(&result)?);
            return Ok(if result.selection.feasible { 0 } else { 2 });
        }
        #[cfg(feature = "checkpoint")]
        [command, root, model, dataset] if command == "fit-calibration" => {
            let (cases, _): (Vec<Case>, _) = read_jsonl(dataset)?;
            validate_dataset(&cases)?;
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            println!("{}", serde_json::to_string(&local.fit_calibration(&cases)?)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, export, dataset] if command == "fit-calibration-trained" => {
            let (cases, _): (Vec<Case>, _) = read_jsonl(dataset)?;
            validate_dataset(&cases)?;
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            println!("{}", serde_json::to_string(&local.fit_calibration(&cases)?)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, root, model, input, calibration] if command == "decide-calibrated" => {
            let input = read_decision_input(input)?;
            let calibration = read_calibration_artifact(calibration)?;
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            println!("{}", serde_json::to_string(&local.decide_calibrated(&input, &calibration)?)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, export, input, calibration] if command == "decide-calibrated-trained" => {
            let input = read_decision_input(input)?;
            let calibration = read_calibration_artifact(calibration)?;
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            println!("{}", serde_json::to_string(&local.decide_calibrated(&input, &calibration)?)?);
        }
        [command, export] if command == "verify-trained" => {
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            println!("{}", serde_json::to_string(local.trained_identity().ok_or("missing trained identity")?)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, export, dataset] if command == "score-development-trained" => {
            let (cases, data_digest): (Vec<Case>, _) = read_jsonl(dataset)?;
            validate_dataset(&cases)?;
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            print_development(&local, cases, data_digest)?;
        }
        [command, export, request] if command == "prepare-trained" => {
            let mut text = String::new();
            File::open(request)?.take(131_073).read_to_string(&mut text)?;
            if text.len() > 131_072 { return Err("request exceeds 128 KiB".into()); }
            let request: tack_core::Request = parse_json(&text).map_err(|_| "invalid request JSON")?;
            request.validate()?;
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            println!("{}", serde_json::to_string(&local.prepare(&request)?)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, export, input] if command == "decide-trained" => {
            let mut text = String::new();
            File::open(input)?.take(262_145).read_to_string(&mut text)?;
            if text.len() > 262_144 { return Err("decision input exceeds 256 KiB".into()); }
            let input: tack_core::DecisionInput = parse_json(&text).map_err(|_| "invalid decision input JSON")?;
            input.validate()?;
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            println!("{}", serde_json::to_string(&local.decide(&input)?)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, export, requests] if command == "check-forward-trained" || command == "check-forward-cached-trained" => {
            let mut text = String::new();
            File::open(requests)?.take(131_073).read_to_string(&mut text)?;
            if text.len() > 131_072 { return Err("forward fixture file exceeds 128 KiB".into()); }
            let requests: Vec<tack_core::Request> = parse_json(&text).map_err(|_| "invalid forward fixture JSON")?;
            for request in &requests { request.validate()?; }
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            let scores = if command == "check-forward-cached-trained" { local.check_forward_cached(&requests)? } else { local.check_forward(&requests)? };
            println!("{}", serde_json::to_string(&scores)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, export] if command == "check-checkpoint-trained" => {
            let local = tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?;
            println!("{}", serde_json::to_string(&local.check_checkpoint()?)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, root, model, input] if command == "decide" => {
            let mut text = String::new();
            File::open(input)?.take(262_145).read_to_string(&mut text)?;
            if text.len() > 262_144 { return Err("decision input exceeds 256 KiB".into()); }
            let input: tack_core::DecisionInput = parse_json(&text).map_err(|_| "invalid decision input JSON")?;
            input.validate()?;
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            let result = local.decide(&input)?;
            println!("{}", serde_json::to_string(&result)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, root, model, requests] if command == "check-forward" || command == "check-forward-cached" => {
            let mut text = String::new();
            File::open(requests)?.take(131_073).read_to_string(&mut text)?;
            if text.len() > 131_072 { return Err("forward fixture file exceeds 128 KiB".into()); }
            let requests: Vec<tack_core::Request> = parse_json(&text).map_err(|_| "invalid forward fixture JSON")?;
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            let scores = if command == "check-forward-cached" { local.check_forward_cached(&requests)? } else { local.check_forward(&requests)? };
            println!("{}", serde_json::to_string(&scores)?);
        }
        #[cfg(feature = "checkpoint")]
        [command, root, model, dataset] if command == "score-development" => {
            let (cases, data_digest): (Vec<Case>, _) = read_jsonl(dataset)?;
            validate_dataset(&cases)?;
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            print_development(&local, cases, data_digest)?;
        }
        #[cfg(feature = "checkpoint")]
        [command, root, model] if command == "check-checkpoint" => {
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            println!("{}", serde_json::to_string(&local.check_checkpoint()?)?);
        }
        [command, rest @ ..] if command == "prepare" => return prepare(rest),
        [command, dataset] if command == "validate" => {
            let (cases, data_digest): (Vec<Case>, _) = read_jsonl(dataset)?;
            let _ = data_digest;
            println!("{}", serde_json::to_string_pretty(&validate_dataset(&cases)?)?);
        }
        [command, dataset] if command == "uniform" => {
            let (cases, data_digest): (Vec<Case>, _) = read_jsonl(dataset)?;
            validate_dataset(&cases)?;
            let predictions = uniform_predictions(&cases);
            let mut report = evaluate(&cases, &predictions)?;
            report.input_sha256 = Some(InputDigests { data: data_digest, predictions: None });
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "baseline": "uniform", "model": null, "report": report
            }))?);
        }
        [command, dataset, predictions] if command == "confidence-support-development" => {
            let (cases, data_digest): (Vec<Case>, _) = read_jsonl(dataset)?;
            let (predictions, prediction_digest): (Vec<Prediction>, _) = read_jsonl(predictions)?;
            let mut report = tack_core::development_confidence_support(
                &cases, &predictions, &tack_core::ThresholdRequirements::default(),
            )?;
            report.input_sha256 = Some(InputDigests { data: data_digest, predictions: Some(prediction_digest) });
            println!("{}", serde_json::to_string_pretty(&report)?);
            return Ok(if report.feasible { 0 } else { 2 });
        }
        [command, dataset, predictions] if command == "evaluate" => {
            let (cases, data_digest): (Vec<Case>, _) = read_jsonl(dataset)?;
            let (predictions, prediction_digest): (Vec<Prediction>, _) = read_jsonl(predictions)?;
            let mut report = evaluate(&cases, &predictions)?;
            report.input_sha256 = Some(InputDigests { data: data_digest, predictions: Some(prediction_digest) });
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        _ => return Err("usage: tack verify RELEASE_DIR [--manifest-sha256 SHA256] [--acceptance FILE --fit FILE] | tack pack validate PACK | tack daemon status|stop [--socket PATH] | tack decide-pack PACK_ID STATE_FILE [--text] [--controls FILE] [--socket PATH] | tack decide --pack PACK_ID STATE_FILE [--text] [--controls FILE] [--socket PATH] | tack triage --diagnostic TEXT [--socket PATH] | tack verify-trained EXPORT | tack prepare-trained EXPORT REQUEST | tack prepare MODEL_ROOT MODEL REQUEST [--v2] [--marker-choice] | tack validate DATASET | tack uniform DATASET | tack evaluate DATASET PREDICTIONS | tack confidence-support-development DATASET PREDICTIONS\nWith --features checkpoint: tack score-test-fitted MODEL_ROOT MODEL DATASET FIT | tack score-test-fitted-trained EXPORT DATASET FIT | tack score-test-fitted-release RELEASE_DIR DATASET FIT | tack decide-fitted MODEL_ROOT MODEL INPUT FIT | tack decide-fitted-trained EXPORT INPUT FIT | tack fit-confidence MODEL_ROOT MODEL DATASET REQUIREMENTS | tack fit-confidence-trained EXPORT DATASET REQUIREMENTS | tack fit-confidence-release RELEASE_DIR DATASET REQUIREMENTS [--marker-choice] | tack fit-calibration MODEL_ROOT MODEL DATASET | tack fit-calibration-trained EXPORT DATASET | tack decide-calibrated MODEL_ROOT MODEL INPUT CALIBRATION | tack decide-calibrated-trained EXPORT INPUT CALIBRATION | tack score-development-trained EXPORT DATASET | tack score-development-release RELEASE_DIR DATASET [--marker-choice] | tack decide-trained EXPORT INPUT | tack check-checkpoint-trained EXPORT | tack check-forward-trained EXPORT REQUESTS | tack check-forward-cached-trained EXPORT REQUESTS | tack decide MODEL_ROOT MODEL INPUT | tack check-checkpoint MODEL_ROOT MODEL | tack check-forward MODEL_ROOT MODEL REQUESTS | tack check-forward-cached MODEL_ROOT MODEL REQUESTS | tack score-development MODEL_ROOT MODEL DATASET\nWith --features server: tack serve MODEL_ROOT MODEL FIT ADDRESS | tack serve-trained EXPORT FIT ADDRESS | tack daemon start (--export EXPORT | --model-root ROOT --model MODEL | --release RELEASE_DIR) --fit FIT [--pack PACK]... [--pack-dir DIR] [--socket PATH] [--queue-depth 1..32] [--idle-timeout-secs N] [--http ADDRESS] [--oips-v1]".into()),
    }
    Ok(0)
}

type CliResult = Result<u8, Box<dyn std::error::Error>>;

/// Parsed `--name value` options, `--switch` flags, and positional arguments.
#[derive(Default)]
struct Options {
    values: BTreeMap<String, Vec<String>>,
    switches: BTreeSet<String>,
    positional: Vec<String>,
}

impl Options {
    fn parse(
        args: &[String],
        valued: &[&str],
        switches: &[&str],
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut options = Self::default();
        let mut iter = args.iter();
        while let Some(arg) = iter.next() {
            if valued.contains(&arg.as_str()) {
                let value = iter.next().ok_or_else(|| format!("{arg} needs a value"))?;
                options
                    .values
                    .entry(arg.clone())
                    .or_default()
                    .push(value.clone());
            } else if switches.contains(&arg.as_str()) {
                options.switches.insert(arg.clone());
            } else if arg.starts_with("--") {
                return Err(format!("unknown option {arg}").into());
            } else {
                options.positional.push(arg.clone());
            }
        }
        Ok(options)
    }

    fn one(&self, name: &str) -> Result<Option<&str>, Box<dyn std::error::Error>> {
        match self.values.get(name).map(Vec::as_slice) {
            None => Ok(None),
            Some([value]) => Ok(Some(value)),
            Some(_) => Err(format!("{name} may appear only once").into()),
        }
    }

    #[cfg(feature = "server")]
    fn all(&self, name: &str) -> &[String] {
        self.values.get(name).map(Vec::as_slice).unwrap_or_default()
    }
}

fn read_bounded(
    path: &str,
    limit: usize,
    what: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut text = String::new();
    File::open(path)?
        .take(limit as u64 + 1)
        .read_to_string(&mut text)?;
    if text.len() > limit {
        return Err(format!("{what} exceeds {} KiB", limit / 1024).into());
    }
    Ok(text)
}

fn pack_validate(path: &str) -> CliResult {
    let pack = tack::pack_runner::read_pack_file(std::path::Path::new(path))?;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "valid": true,
            "pack_id": pack.pack_id,
            "pack_sha256": pack.digest()?,
            "model_identity_sha256": pack.model_identity_sha256,
            "calibration_fit_sha256": pack.calibration_fit_sha256,
            "allow_uncalibrated": pack.allow_uncalibrated,
            "questions": pack.questions.keys().collect::<Vec<_>>(),
            "bowline_signal_map": pack.bowline_signal_map.is_some(),
        }))?
    );
    Ok(0)
}

fn daemon_client(options: &Options) -> Result<tack::client::Client, Box<dyn std::error::Error>> {
    Ok(match options.one("--socket")? {
        Some(path) => tack::client::Client::unix(path),
        None => tack::client::Client::from_environment()?,
    })
}

fn daemon_command(sub: &str, rest: &[String]) -> CliResult {
    match sub {
        "start" => daemon_start(rest),
        "status" | "stop" => {
            let options = Options::parse(rest, &["--socket"], &[])?;
            if !options.positional.is_empty() {
                return Err(format!("usage: tack daemon {sub} [--socket PATH]").into());
            }
            let unavailable = |error: &tack::client::ClientError| {
                error.kind == tack::client::ClientErrorKind::Unavailable
            };
            if sub == "status" {
                return match daemon_client(&options)?.health() {
                    Ok(health) => {
                        println!("{}", serde_json::to_string(&health)?);
                        Ok(if health["ready"] == true { 0 } else { 1 })
                    }
                    Err(error) if unavailable(&error) => {
                        println!("{}", serde_json::json!({"running": false}));
                        Ok(1)
                    }
                    Err(error) => Err(error.into()),
                };
            }
            // Only the private socket accepts shutdown; ignore TACK_DAEMON_HTTP here.
            let socket = match options.one("--socket")? {
                Some(path) => std::path::PathBuf::from(path),
                None => tack::client::socket_path_from_environment()?,
            };
            let lock = tack::client::lock_path(&socket).ok_or("socket path needs a file name")?;
            match tack::client::Client::unix(&socket).shutdown() {
                Ok(_) => {}
                Err(error) if unavailable(&error) => {
                    println!("{}", serde_json::json!({"running": false}));
                    return Ok(1);
                }
                Err(error) => return Err(error.into()),
            }
            wait_for_lock_release(&lock, std::time::Duration::from_secs(30))?;
            println!("{}", serde_json::json!({"stopped": true}));
            Ok(0)
        }
        _ => Err("usage: tack daemon start|status|stop".into()),
    }
}

/// The daemon holds an exclusive `flock` on `<socket>.lock` until its worker has exited and
/// its socket is removed. Closing the socket alone does not prove that.
fn wait_for_lock_release(
    lock: &std::path::Path,
    timeout: std::time::Duration,
) -> Result<(), Box<dyn std::error::Error>> {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        let file = match File::open(lock) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(format!("cannot open {}: {error}", lock.display()).into()),
        };
        match file.try_lock() {
            Ok(()) => return Ok(()),
            Err(std::fs::TryLockError::WouldBlock) => {}
            Err(std::fs::TryLockError::Error(error)) => {
                return Err(format!("cannot lock {}: {error}", lock.display()).into())
            }
        }
        drop(file);
        if std::time::Instant::now() >= deadline {
            return Err(format!(
                "tackd did not release {} within {} seconds",
                lock.display(),
                timeout.as_secs()
            )
            .into());
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

#[cfg(not(feature = "server"))]
fn daemon_start(_: &[String]) -> CliResult {
    Err("tack daemon start requires a build with --features server".into())
}

#[cfg(feature = "server")]
fn daemon_start(rest: &[String]) -> CliResult {
    use tack::daemon::{BackendFactory, DaemonConfig};
    use tack::pack_runner::{read_pack_dir, read_pack_file, DecisionBackend, RuntimeBackend};
    let options = Options::parse(
        rest,
        &[
            "--export",
            "--model-root",
            "--model",
            "--release",
            "--fit",
            "--acceptance",
            "--pack",
            "--pack-dir",
            "--socket",
            "--queue-depth",
            "--idle-timeout-secs",
            "--http",
        ],
        &["--oips-v1"],
    )?;
    if !options.positional.is_empty() {
        return Err("tack daemon start takes only options".into());
    }
    let socket = match options.one("--socket")? {
        Some(path) => std::path::PathBuf::from(path),
        None => tack::client::socket_path_from_environment()?,
    };
    let mut config = DaemonConfig::new(socket);
    if let Some(depth) = options.one("--queue-depth")? {
        config.queue_depth = depth.parse().map_err(|_| "invalid --queue-depth")?;
    }
    if let Some(secs) = options.one("--idle-timeout-secs")? {
        config =
            config.with_idle_timeout_secs(secs.parse().map_err(|_| "invalid --idle-timeout-secs")?);
    }
    if let Some(address) = options.one("--http")? {
        config.http = Some(server::Config::from_environment(address)?);
    }
    config.oips_v1 = options.switches.contains("--oips-v1");
    config.validate().map_err(|error| error.to_string())?;
    let mut packs = Vec::new();
    for path in options.all("--pack") {
        packs.push(read_pack_file(std::path::Path::new(path))?);
    }
    if let Some(dir) = options.one("--pack-dir")? {
        packs.extend(read_pack_dir(std::path::Path::new(dir))?);
    }
    let sources = (
        options.one("--export")?,
        options.one("--model-root")?,
        options.one("--model")?,
        options.one("--release")?,
    );
    let fit_path = options.one("--fit")?;
    if let Some(acceptance) = options.one("--acceptance")? {
        // Every acceptance check completes here, before the daemon binds any socket.
        let (None, None, None, Some(release)) = sources else {
            return Err("--acceptance is valid only with --release RELEASE_DIR".into());
        };
        let fit_bytes = tack::pack_runner::read_accepted_fit(std::path::Path::new(
            fit_path.ok_or("--fit is required")?,
        ))?;
        let (local, accepted) = tack::pack_runner::accept_release(
            tack_runtime::LocalTokenizer::load_release(std::path::Path::new(release))?,
            &fit_bytes,
            std::path::Path::new(acceptance),
        )?;
        // The weight bytes on disk must match the accepted manifest digest before the
        // daemon starts, so `/health` never states accepted quality for other bytes.
        local.verify_release_weights()?;
        let factory: BackendFactory = Box::new(move || {
            Ok(Box::new(RuntimeBackend::accepted(local, &accepted)?) as Box<dyn DecisionBackend>)
        });
        tack::daemon::run(config, factory, packs).map_err(|error| error.to_string())?;
        return Ok(0);
    }
    let fit = read_confidence_fit(fit_path.ok_or("--fit is required")?)?;
    let local = match sources {
        (Some(export), None, None, None) => {
            tack_runtime::LocalTokenizer::load_trained(std::path::Path::new(export))?
        }
        (None, Some(root), Some(model), None) => {
            tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?
        }
        // A quantized release always serves v2 prompts with the static-prefix cache.
        (None, None, None, Some(release)) => {
            tack::pack_runner::load_release_for_fit(std::path::Path::new(release), &fit)?
        }
        _ => return Err(
            "use exactly one of --export EXPORT, --model-root ROOT --model MODEL, or --release RELEASE_DIR"
                .into(),
        ),
    };
    let factory: BackendFactory =
        Box::new(
            move || Ok(Box::new(RuntimeBackend::new(local, fit)?) as Box<dyn DecisionBackend>),
        );
    tack::daemon::run(config, factory, packs).map_err(|error| error.to_string())?;
    Ok(0)
}

const VERIFY_USAGE: &str =
    "tack verify RELEASE_DIR [--manifest-sha256 SHA256] [--acceptance FILE --fit FILE]";

/// `tack verify RELEASE_DIR`: verify a quantized release. `--manifest-sha256` pins the exact
/// `release.json` bytes to a digest the operator obtained out of band. `--acceptance` with
/// `--fit` also verifies a release acceptance for this release and these fit bytes; only
/// then does the report state `quality_accepted: true`.
fn verify(rest: &[String]) -> CliResult {
    let options = Options::parse(rest, &["--manifest-sha256", "--acceptance", "--fit"], &[])?;
    let [release] = options.positional.as_slice() else {
        return Err(format!("usage: {VERIFY_USAGE}").into());
    };
    let release = std::path::Path::new(release);
    let pin = options.one("--manifest-sha256")?;
    let report = match (options.one("--acceptance")?, options.one("--fit")?) {
        (None, None) => tack::pack_runner::verify_release(release, pin)?,
        (Some(acceptance), Some(fit)) => verify_accepted(release, pin, fit, acceptance)?,
        (Some(_), None) => return Err("--acceptance requires --fit FILE".into()),
        (None, Some(_)) => return Err("--fit requires --acceptance FILE".into()),
    };
    println!("{}", serde_json::to_string(&report)?);
    Ok(0)
}

#[cfg(feature = "checkpoint")]
fn verify_accepted(
    release: &std::path::Path,
    pin: Option<&str>,
    fit: &str,
    acceptance: &str,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    Ok(tack::pack_runner::verify_release_accepted(
        release,
        pin,
        std::path::Path::new(fit),
        std::path::Path::new(acceptance),
    )?)
}

#[cfg(not(feature = "checkpoint"))]
fn verify_accepted(
    _: &std::path::Path,
    _: Option<&str>,
    _: &str,
    _: &str,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    Err("tack verify --acceptance requires a build with --features checkpoint".into())
}

const PREPARE_USAGE: &str = "tack prepare MODEL_ROOT MODEL REQUEST [--v2] [--marker-choice]";

/// `tack prepare`: render and tokenize one request. Without flags the output is the v1
/// sequence log-sum layout. `--v2` selects the two-segment layout and `--marker-choice`
/// selects marker scoring. The request is read and parsed before model assets.
fn prepare(rest: &[String]) -> CliResult {
    let options = Options::parse(rest, &[], &["--v2", "--marker-choice"])?;
    let [root, model, request] = options.positional.as_slice() else {
        return Err(format!("usage: {PREPARE_USAGE}").into());
    };
    let text = read_bounded(request, 131_072, "request")?;
    let request: tack_core::Request = parse_json(&text).map_err(|_| "invalid request JSON")?;
    let mut tokenizer = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
    if options.switches.contains("--v2") {
        tokenizer = tokenizer.with_input_format(tack_runtime::InputFormat::V2)?;
    }
    if options.switches.contains("--marker-choice") {
        tokenizer = tokenizer.with_score_format(tack_runtime::ScoreFormat::MarkerChoice)?;
    }
    println!("{}", serde_json::to_string(&tokenizer.prepare(&request)?)?);
    Ok(0)
}

#[cfg(feature = "checkpoint")]
const SCORE_RELEASE_USAGE: &str =
    "tack score-development-release RELEASE_DIR DATASET [--marker-choice]";

/// Score the development split with a quantized release and the v2 prompts a release
/// daemon serves. `--marker-choice` selects marker scoring; the default is sequence
/// log-sum. The data is validated before the release is read.
#[cfg(feature = "checkpoint")]
fn score_development_release(rest: &[String]) -> CliResult {
    let options = Options::parse(rest, &[], &["--marker-choice"])?;
    let [release, dataset] = options.positional.as_slice() else {
        return Err(format!("usage: {SCORE_RELEASE_USAGE}").into());
    };
    let (cases, data_digest): (Vec<Case>, _) = read_jsonl(dataset)?;
    validate_dataset(&cases)?;
    let score_format = if options.switches.contains("--marker-choice") {
        tack_runtime::ScoreFormat::MarkerChoice
    } else {
        tack_runtime::ScoreFormat::SequenceLogsum
    };
    let local = tack_runtime::LocalTokenizer::load_release(std::path::Path::new(release))?
        .with_input_format(tack_runtime::InputFormat::V2)?
        .with_score_format(score_format)?;
    print_development(&local, cases, data_digest)?;
    Ok(0)
}

#[cfg(feature = "checkpoint")]
const FIT_RELEASE_USAGE: &str =
    "tack fit-confidence-release RELEASE_DIR DATASET REQUIREMENTS [--marker-choice]";

/// Fit confidence thresholds for a quantized release with the v2 prompts a release daemon
/// serves. `--marker-choice` selects marker scoring; the default is sequence log-sum.
/// Requirements and data are validated before the release is read.
#[cfg(feature = "checkpoint")]
fn fit_confidence_release(rest: &[String]) -> CliResult {
    let options = Options::parse(rest, &[], &["--marker-choice"])?;
    let [release, dataset, requirements] = options.positional.as_slice() else {
        return Err(format!("usage: {FIT_RELEASE_USAGE}").into());
    };
    let requirements = read_threshold_requirements(requirements)?;
    let (cases, _): (Vec<Case>, _) = read_jsonl(dataset)?;
    validate_dataset(&cases)?;
    let score_format = if options.switches.contains("--marker-choice") {
        tack_runtime::ScoreFormat::MarkerChoice
    } else {
        tack_runtime::ScoreFormat::SequenceLogsum
    };
    let local = tack_runtime::LocalTokenizer::load_release(std::path::Path::new(release))?
        .with_input_format(tack_runtime::InputFormat::V2)?
        .with_score_format(score_format)?;
    let result = local.fit_confidence(&cases, &requirements)?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(if result.selection.feasible { 0 } else { 2 })
}

const PACK_USAGE: &str =
    "tack decide-pack PACK_ID STATE_FILE [--text] [--controls FILE] [--socket PATH]";
const DECIDE_USAGE: &str =
    "tack decide --pack PACK_ID STATE_FILE [--text] [--controls FILE] [--socket PATH]";
const TRIAGE_USAGE: &str = "tack triage --diagnostic TEXT [--socket PATH]";
const MAX_DIAGNOSTIC_BYTES: usize = 65_536;

fn decide_pack(rest: &[String]) -> CliResult {
    let options = Options::parse(rest, &["--controls", "--socket"], &["--text"])?;
    let [pack_id, state_file] = options.positional.as_slice() else {
        return Err(format!("usage: {PACK_USAGE}").into());
    };
    run_pack_from_file(&options, pack_id, state_file)
}

/// `tack decide --pack PACK_ID STATE_FILE`: the Spec 02 spelling of `decide-pack`.
fn decide_with_pack(rest: &[String]) -> CliResult {
    let options = Options::parse(rest, &["--pack", "--controls", "--socket"], &["--text"])?;
    let (Some(pack_id), [state_file]) = (options.one("--pack")?, options.positional.as_slice())
    else {
        return Err(format!("usage: {DECIDE_USAGE}").into());
    };
    run_pack_from_file(&options, pack_id, state_file)
}

fn run_pack_from_file(options: &Options, pack_id: &str, state_file: &str) -> CliResult {
    let text = read_bounded(state_file, 131_072, "state")?;
    let state = if options.switches.contains("--text") {
        serde_json::Value::String(text)
    } else {
        parse_json::<serde_json::Value>(&text).map_err(|_| "invalid state JSON")?
    };
    let mut body = serde_json::json!({"state": state});
    if let Some(path) = options.one("--controls")? {
        let controls: BTreeMap<String, tack_core::ConfidenceControls> =
            parse_json(&read_bounded(path, 16_384, "controls")?)
                .map_err(|_| "invalid controls JSON")?;
        body["controls"] = serde_json::to_value(controls)?;
    }
    let result = daemon_client(options)?.run_pack(pack_id, &body)?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(0)
}

/// `tack triage --diagnostic TEXT`: run the reference `triage-ci-v1` pack on one diagnostic.
fn triage(rest: &[String]) -> CliResult {
    let options = Options::parse(rest, &["--diagnostic", "--socket"], &[])?;
    let (Some(diagnostic), []) = (options.one("--diagnostic")?, options.positional.as_slice())
    else {
        return Err(format!("usage: {TRIAGE_USAGE}").into());
    };
    if diagnostic.trim().is_empty() {
        return Err("--diagnostic must be non-empty".into());
    }
    if diagnostic.len() > MAX_DIAGNOSTIC_BYTES {
        return Err("--diagnostic exceeds 64 KiB".into());
    }
    let body = serde_json::json!({"state": diagnostic});
    let result = daemon_client(&options)?.run_pack(tack::pack_runner::TRIAGE_PACK_ID, &body)?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(0)
}

#[cfg(feature = "checkpoint")]
fn read_threshold_requirements(
    path: &str,
) -> Result<tack_core::ThresholdRequirements, Box<dyn std::error::Error>> {
    let mut text = String::new();
    File::open(path)?.take(16_385).read_to_string(&mut text)?;
    if text.len() > 16_384 {
        return Err("threshold requirements exceed 16 KiB".into());
    }
    let requirements: tack_core::ThresholdRequirements =
        parse_json(&text).map_err(|_| "invalid threshold requirements JSON")?;
    requirements.validate()?;
    Ok(requirements)
}

#[cfg(feature = "checkpoint")]
fn read_decision_input(path: &str) -> Result<tack_core::DecisionInput, Box<dyn std::error::Error>> {
    let mut text = String::new();
    File::open(path)?.take(262_145).read_to_string(&mut text)?;
    if text.len() > 262_144 {
        return Err("decision input exceeds 256 KiB".into());
    }
    let input: tack_core::DecisionInput =
        parse_json(&text).map_err(|_| "invalid decision input JSON")?;
    input.validate()?;
    Ok(input)
}

#[cfg(feature = "checkpoint")]
fn read_calibration_artifact(
    path: &str,
) -> Result<tack_core::CalibrationArtifact, Box<dyn std::error::Error>> {
    let mut text = String::new();
    File::open(path)?
        .take(1_048_577)
        .read_to_string(&mut text)?;
    if text.len() > 1_048_576 {
        return Err("calibration artifact exceeds 1 MiB".into());
    }
    let artifact = parse_json(&text).map_err(|_| "invalid calibration artifact JSON")?;
    Ok(artifact)
}

#[cfg(feature = "checkpoint")]
fn read_confidence_fit(
    path: &str,
) -> Result<tack_runtime::ConfidenceFit, Box<dyn std::error::Error>> {
    let mut text = String::new();
    File::open(path)?
        .take(2_097_153)
        .read_to_string(&mut text)?;
    if text.len() > 2_097_152 {
        return Err("confidence fit exceeds 2 MiB".into());
    }
    let fit: tack_runtime::ConfidenceFit =
        parse_json(&text).map_err(|_| "invalid confidence fit JSON")?;
    // Check the internal claims before assets. The runtime checks the loader's
    // actual identity again before tensors; this identity is not trusted here.
    fit.validate(&fit.calibration.model)?;
    if !fit.selection.feasible {
        return Err("confidence fit is infeasible".into());
    }
    Ok(fit)
}

#[cfg(feature = "checkpoint")]
fn print_development(
    local: &tack_runtime::LocalTokenizer,
    cases: Vec<Case>,
    data_digest: String,
) -> Result<(), Box<dyn std::error::Error>> {
    let scores = local.score_development(&cases)?;
    let selected: Vec<_> = cases
        .into_iter()
        .filter(|case| case.split == tack_core::Split::Development)
        .collect();
    if scores.inputs.len() != selected.len() {
        return Err("scored case count differs from development selection".into());
    }
    let predictions: Vec<_> = selected
        .iter()
        .zip(&scores.inputs)
        .map(|(case, input)| Prediction {
            case_id: case.id.clone(),
            answers: input
                .questions
                .iter()
                .map(|q| {
                    (
                        q.question_id.clone(),
                        Answer {
                            probabilities: q
                                .labels
                                .iter()
                                .map(|label| (label.label_id.clone(), label.probability))
                                .collect(),
                            abstained: false,
                        },
                    )
                })
                .collect(),
        })
        .collect();
    let mut report = evaluate(&selected, &predictions)?;
    report.input_sha256 = Some(InputDigests {
        data: data_digest,
        predictions: None,
    });
    let first = &scores.inputs[0].prepared;
    let mut output = serde_json::json!({
        "format": "tack-development-scoring-v1", "split": "development",
        "model": first.model, "revision": first.revision,
        "tokenizer_sha256": first.tokenizer_sha256, "template_sha256": first.template_sha256,
        "input_format": first.format, "tokenizer_version": first.tokenizer_version,
        "score_format": scores.format, "runtime": scores.runtime, "device": scores.device,
        "precision": scores.precision, "weights_sha256": scores.weights_sha256,
        "cpu_backend": scores.cpu_backend,
        "calibrated": scores.calibrated, "prefix_cache_reused": scores.prefix_cache_reused,
        "report": report, "predictions": predictions,
        "uniform_report": evaluate(&selected, &uniform_predictions(&selected))?,
    });
    if let Some(trained) = &first.trained {
        output["trained"] = serde_json::to_value(trained)?;
    }
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}

#[cfg(feature = "checkpoint")]
fn print_heldout(
    local: &tack_runtime::LocalTokenizer,
    cases: &[Case],
    data: String,
    fit: &tack_runtime::ConfidenceFit,
) -> Result<u8, Box<dyn std::error::Error>> {
    let mut result = local.score_test_fitted(cases, fit)?;
    result.report.input_sha256 = Some(InputDigests {
        data,
        predictions: None,
    });
    println!("{}", serde_json::to_string(&result)?);
    Ok(if result.point_estimate_pilot_passed {
        0
    } else {
        2
    })
}

fn uniform_predictions(cases: &[Case]) -> Vec<Prediction> {
    cases
        .iter()
        .map(|case| Prediction {
            case_id: case.id.clone(),
            answers: case
                .request
                .questions
                .iter()
                .map(|(id, q)| {
                    let labels = q.labels();
                    let probabilities: BTreeMap<_, _> = labels
                        .iter()
                        .map(|label| ((*label).to_string(), 1.0 / labels.len() as f64))
                        .collect();
                    (
                        id.clone(),
                        Answer {
                            probabilities,
                            abstained: false,
                        },
                    )
                })
                .collect(),
        })
        .collect()
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(code) => std::process::ExitCode::from(code),
        Err(error) => {
            eprintln!("tack: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
