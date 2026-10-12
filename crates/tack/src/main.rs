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

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        #[cfg(feature = "checkpoint")]
        [command, root, model, requests] if command == "check-forward" => {
            let mut text = String::new();
            File::open(requests)?.take(131_073).read_to_string(&mut text)?;
            if text.len() > 131_072 { return Err("forward fixture file exceeds 128 KiB".into()); }
            let requests: Vec<tack_core::Request> = parse_json(&text).map_err(|_| "invalid forward fixture JSON")?;
            let local = tack_runtime::LocalTokenizer::load(std::path::Path::new(root), model)?;
            println!("{}", serde_json::to_string(&local.check_forward(&requests)?)?);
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
            let predictions: Vec<_> = cases.iter().map(|case| Prediction {
                case_id: case.id.clone(),
                answers: case.request.questions.iter().map(|(id, q)| {
                    let labels = q.labels();
                    let probabilities: BTreeMap<_, _> = labels.iter().map(|label| ((*label).to_string(), 1.0 / labels.len() as f64)).collect();
                    (id.clone(), Answer { probabilities, abstained: false })
                }).collect(),
            }).collect();
            let mut report = evaluate(&cases, &predictions)?;
            report.input_sha256 = Some(InputDigests { data: data_digest, predictions: None });
            println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                "baseline": "uniform", "model": null, "report": report
            }))?);
        }
        [command, dataset, predictions] if command == "evaluate" => {
            let (cases, data_digest): (Vec<Case>, _) = read_jsonl(dataset)?;
            let (predictions, prediction_digest): (Vec<Prediction>, _) = read_jsonl(predictions)?;
            let mut report = evaluate(&cases, &predictions)?;
            report.input_sha256 = Some(InputDigests { data: data_digest, predictions: Some(prediction_digest) });
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        _ => return Err("usage: tack prepare MODEL_ROOT MODEL REQUEST | tack validate DATASET | tack uniform DATASET | tack evaluate DATASET PREDICTIONS\nWith --features checkpoint: tack check-checkpoint MODEL_ROOT MODEL | tack check-forward MODEL_ROOT MODEL REQUESTS\nNo calibrated decision backend is installed.".into()),
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("tack: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}
