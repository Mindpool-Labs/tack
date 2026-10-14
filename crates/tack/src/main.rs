#[cfg(feature = "server")]
mod server;

use std::collections::BTreeMap;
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
        [command, root, model, request] if command == "prepare" => {
            let mut text = String::new();
            File::open(request)?.take(131_073).read_to_string(&mut text)?;
            if text.len() > 131_072 { return Err("request exceeds 128 KiB".into()); }
            let request: tack_core::Request = parse_json(&text).map_err(|_| "invalid request JSON")?;
            let tokenizer = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            println!("{}", serde_json::to_string(&tokenizer.prepare(&request)?)?);
        }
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
        _ => return Err("usage: tack verify-trained EXPORT | tack prepare-trained EXPORT REQUEST | tack prepare MODEL_ROOT MODEL REQUEST | tack validate DATASET | tack uniform DATASET | tack evaluate DATASET PREDICTIONS | tack confidence-support-development DATASET PREDICTIONS\nWith --features checkpoint: tack score-test-fitted MODEL_ROOT MODEL DATASET FIT | tack score-test-fitted-trained EXPORT DATASET FIT | tack decide-fitted MODEL_ROOT MODEL INPUT FIT | tack decide-fitted-trained EXPORT INPUT FIT | tack fit-confidence MODEL_ROOT MODEL DATASET REQUIREMENTS | tack fit-confidence-trained EXPORT DATASET REQUIREMENTS | tack fit-calibration MODEL_ROOT MODEL DATASET | tack fit-calibration-trained EXPORT DATASET | tack decide-calibrated MODEL_ROOT MODEL INPUT CALIBRATION | tack decide-calibrated-trained EXPORT INPUT CALIBRATION | tack score-development-trained EXPORT DATASET | tack decide-trained EXPORT INPUT | tack check-checkpoint-trained EXPORT | tack check-forward-trained EXPORT REQUESTS | tack check-forward-cached-trained EXPORT REQUESTS | tack decide MODEL_ROOT MODEL INPUT | tack check-checkpoint MODEL_ROOT MODEL | tack check-forward MODEL_ROOT MODEL REQUESTS | tack check-forward-cached MODEL_ROOT MODEL REQUESTS | tack score-development MODEL_ROOT MODEL DATASET\nWith --features server: tack serve MODEL_ROOT MODEL FIT ADDRESS | tack serve-trained EXPORT FIT ADDRESS".into()),
    }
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
