use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        Self::with_nonce(nonce)
    }

    fn with_nonce(nonce: u128) -> Self {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "tack-cli-{}-{nonce}-{sequence}",
            std::process::id()
        ));
        std::fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn dataset(&self) -> PathBuf {
        let path = self.0.join("cases.jsonl");
        let case = serde_json::json!({
            "id": "one", "family": "refund", "split": "test",
            "source": {"kind": "synthetic", "dataset": "fixture", "revision": "v1", "license": "Apache-2.0", "url": "local:fixture"},
            "request": {"version": 1, "state": "Please refund the duplicate charge.", "questions": {
                "decision": {"type": "yes_no", "instructions": "Is a refund requested?"}
            }},
            "targets": {"decision": {"no": 0.0, "yes": 1.0}}
        });
        std::fs::write(&path, format!("{case}\n")).unwrap();
        path
    }
}

#[test]
fn fixture_directories_are_unique_when_clock_values_match() {
    let first = Fixture::with_nonce(123456);
    let second = Fixture::with_nonce(123456);
    assert_ne!(first.0, second.0);
    assert!(first.0.is_dir());
    assert!(second.0.is_dir());
}

#[cfg(feature = "checkpoint")]
#[test]
fn decide_rejects_invalid_controls_before_loading_assets_without_partial_output() {
    let fixture = Fixture::new();
    let input = fixture.0.join("decision.json");
    std::fs::write(&input, r#"{"request":{"version":1,"state":"ready","questions":{"one":{"type":"yes_no","instructions":"Ready?"}}},"controls":{"one":{"minimum_top_probability":1.1,"minimum_margin":0.0}}}"#).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_tack"))
        .args(["decide", "missing-model-root", "smollm2-360m-instruct"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("confidence thresholds"));
    std::fs::write(&input, r#"{"request":{},"request":{},"controls":{}}"#).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_tack"))
        .args(["decide", "missing-model-root", "smollm2-360m-instruct"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("invalid decision input JSON"));
    std::fs::write(&input, vec![b' '; 262_145]).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_tack"))
        .args(["decide", "missing-model-root", "smollm2-360m-instruct"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("256 KiB"));
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(command: &str, dataset: &Path, extra: Option<&Path>) -> Output {
    let mut process = Command::new(env!("CARGO_BIN_EXE_tack"));
    process.arg(command).arg(dataset);
    if let Some(path) = extra {
        process.arg(path);
    }
    process.output().unwrap()
}

#[test]
fn validates_dataset_and_labels_uniform_as_a_baseline() {
    let fixture = Fixture::new();
    let dataset = fixture.dataset();
    let validation = run("validate", &dataset, None);
    assert!(validation.status.success());
    let value: serde_json::Value = serde_json::from_slice(&validation.stdout).unwrap();
    assert_eq!(value["cases"], 1);
    let uniform = run("uniform", &dataset, None);
    assert!(uniform.status.success());
    let value: serde_json::Value = serde_json::from_slice(&uniform.stdout).unwrap();
    assert_eq!(value["baseline"], "uniform");
    assert!(value["model"].is_null());
    assert_eq!(
        value["report"]["groups"]["test/synthetic/fixture/yes_no"]["brier"],
        0.5
    );
}

#[test]
fn scores_perfect_supplied_predictions_without_claiming_inference() {
    let fixture = Fixture::new();
    let dataset = fixture.dataset();
    let predictions = fixture.0.join("predictions.jsonl");
    std::fs::write(&predictions, "{\"case_id\":\"one\",\"answers\":{\"decision\":{\"probabilities\":{\"no\":0.0,\"yes\":1.0},\"abstained\":false}}}\n").unwrap();
    let output = run("evaluate", &dataset, Some(&predictions));
    assert!(output.status.success());
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let metrics = &value["groups"]["test/synthetic/fixture/yes_no"];
    assert_eq!(metrics["accuracy"], 1.0);
    assert_eq!(metrics["brier"], 0.0);
    assert_eq!(metrics["log_loss"], 0.0);
}

#[test]
fn rejects_oversized_and_invalid_input_without_echoing_content() {
    let fixture = Fixture::new();
    let path = fixture.0.join("invalid.jsonl");
    std::fs::write(&path, "CONTENT_MUST_NOT_BE_LOGGED\n").unwrap();
    let output = run("validate", &path, None);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(!String::from_utf8_lossy(&output.stderr).contains("CONTENT_MUST_NOT_BE_LOGGED"));
    std::fs::write(&path, vec![b'x'; 1_048_577]).unwrap();
    let output = run("validate", &path, None);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("limit"));
}

#[test]
fn rejects_duplicate_keys_at_every_depth_including_escaped_keys() {
    let fixture = Fixture::new();
    let dataset = fixture.dataset();
    let original = std::fs::read_to_string(&dataset).unwrap();
    for (needle, replacement) in [
        (
            "\"state\":\"Please refund the duplicate charge.\"",
            "\"state\":{\"nested\":[{\"x\":1,\"x\":2}]}",
        ),
        ("\"no\":0.0", r#""no":0.0,"n\u006f":0.0"#),
        ("\"id\":\"one\"", "\"id\":\"one\",\"id\":\"one\""),
    ] {
        assert!(original.contains(needle));
        std::fs::write(&dataset, original.replace(needle, replacement)).unwrap();
        let output = run("validate", &dataset, None);
        assert!(!output.status.success(), "duplicate was accepted");
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn report_binds_input_bytes_and_structured_records() {
    let fixture = Fixture::new();
    let dataset = fixture.dataset();
    let predictions = fixture.0.join("predictions.jsonl");
    let p = r#"{"case_id":"one","answers":{"decision":{"probabilities":{"no":0.0,"yes":1.0},"abstained":false}}}"#;
    std::fs::write(&predictions, p).unwrap();
    let output = run("evaluate", &dataset, Some(&predictions));
    assert!(output.status.success());
    let first: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(first["digests"]["data_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(
        first["digests"]["predictions_sha256"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    std::fs::write(&predictions, format!("{p}\n")).unwrap();
    let output = run("evaluate", &dataset, Some(&predictions));
    let second: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(first["digests"], second["digests"]);
    assert_ne!(
        first["input_sha256"]["predictions"],
        second["input_sha256"]["predictions"]
    );
    assert_ne!(
        first["input_sha256"]["predictions"],
        serde_json::Value::Null
    );
}

#[test]
fn prepare_rejects_duplicate_and_oversized_requests_before_loading_assets() {
    let fixture = Fixture::new();
    let path = fixture.0.join("request.json");
    for content in [
        r#"{"version":1,"state":{"x":1,"x":2},"questions":{}}"#.to_string(),
        "x".repeat(131_073),
    ] {
        std::fs::write(&path, content).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_tack"))
            .args(["prepare", "missing-assets", "qwen3-0.6b"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains("invalid request JSON") || error.contains("128 KiB"));
    }
}

#[test]
fn prepare_flags_are_optional_and_checked_before_the_request_and_assets() {
    let fixture = Fixture::new();
    let path = fixture.0.join("request.json");
    let request = r#"{"version":1,"state":"ready","questions":{"one":{"type":"yes_no","instructions":"Ready?"}}}"#;
    std::fs::write(&path, request).unwrap();
    let fail = |args: &[&str], expected: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_tack"))
            .arg("prepare")
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{args:?}: {stderr}");
    };
    let request_path = path.to_str().unwrap();
    let usage = "tack prepare MODEL_ROOT MODEL REQUEST [--v2] [--marker-choice]";
    fail(&["missing-assets", "qwen3-0.6b"], usage);
    fail(
        &["missing-assets", "qwen3-0.6b", request_path, "extra"],
        usage,
    );
    fail(
        &["missing-assets", "qwen3-0.6b", request_path, "--v3"],
        "unknown option --v3",
    );
    let flag_sets: [&[&str]; 5] = [
        &[],
        &["--v2"],
        &["--marker-choice"],
        &["--v2", "--marker-choice"],
        &["--marker-choice", "--v2"],
    ];
    for flags in flag_sets {
        std::fs::write(&path, request).unwrap();
        let mut args = vec!["missing-assets", "qwen3-0.6b", request_path];
        args.extend(flags);
        let output = Command::new(env!("CARGO_BIN_EXE_tack"))
            .arg("prepare")
            .args(&args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{flags:?}");
        assert!(output.stdout.is_empty(), "{flags:?}");
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(!stderr.contains("usage:"), "{flags:?}: {stderr}");
        assert!(!stderr.contains("unknown option"), "{flags:?}: {stderr}");
        std::fs::write(
            &path,
            r#"{"version":1,"state":{"x":1,"x":2},"questions":{}}"#,
        )
        .unwrap();
        fail(&args, "invalid request JSON");
        std::fs::write(&path, "x".repeat(131_073)).unwrap();
        fail(&args, "128 KiB");
    }
}

// Explicit opt-in: point TACK_TEST_MODEL_ROOT at verified local model assets; never downloads.
#[test]
fn prepare_default_is_v1_and_flags_select_v2_and_markers_when_assets_are_supplied() {
    let Some(root) = std::env::var_os("TACK_TEST_MODEL_ROOT") else {
        return;
    };
    let fixture = Fixture::new();
    let path = fixture.0.join("request.json");
    std::fs::write(
        &path,
        r#"{"version":1,"state":"ready","questions":{"one":{"type":"choice","instructions":"Pick.","options":[{"id":"second","description":"The second option."},{"id":"first","description":"The first option."}]}}}"#,
    )
    .unwrap();
    let prepare = |flags: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_tack"))
            .arg("prepare")
            .arg(&root)
            .arg("qwen3-0.6b")
            .arg(&path)
            .args(flags)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{flags:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        value
    };
    let v1 = prepare(&[]);
    assert_eq!(v1["format"], "tack-single-question-json-label-v1");
    let question = &v1["questions"][0];
    assert!(question.get("prefix_token_count").is_none());
    assert!(question.get("markers").is_none());
    assert!(question["messages"][1]["content"]
        .as_str()
        .unwrap()
        .contains("\"second\""));

    let v2 = prepare(&["--v2"]);
    assert_eq!(v2["format"], "tack-single-question-json-label-v2");
    assert!(v2["questions"][0]["prefix_token_count"].as_u64().unwrap() > 0);
    assert!(v2["questions"][0].get("markers").is_none());

    let marked_v1 = prepare(&["--marker-choice"]);
    assert_eq!(marked_v1["format"], "tack-single-question-json-label-v1");
    assert!(marked_v1["questions"][0]["markers"].is_array());

    let marked = prepare(&["--v2", "--marker-choice"]);
    assert_eq!(marked["format"], "tack-single-question-json-label-v2");
    let question = &marked["questions"][0];
    let markers = question["markers"].as_array().unwrap();
    assert_eq!(
        markers
            .iter()
            .map(|marker| marker["label_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["second", "first"]
    );
    assert_eq!(markers[0]["marker"], "A");
    assert_eq!(markers[1]["marker"], "B");
    assert_ne!(markers[0]["token_id"], markers[1]["token_id"]);
    let content = question["messages"][1]["content"].as_str().unwrap();
    assert!(!content.contains("\"second\"") && !content.contains("\"first\""));
    let prefix = question["prefix_token_count"].as_u64().unwrap();
    assert!(prefix > 0 && prefix < question["token_count"].as_u64().unwrap());
    assert_eq!(marked, prepare(&["--marker-choice", "--v2"]));
}

#[test]
fn trained_prepare_rejects_invalid_input_and_missing_completion_without_output() {
    let fixture = Fixture::new();
    let input = fixture.0.join("request.json");
    for (content, expected) in [
        (r#"{"version":1,"state":{"x":1,"x":2},"questions":{}}"#.to_string(), "invalid request JSON"),
        ("x".repeat(131_073), "128 KiB"),
        (r#"{"version":1,"state":"ready","questions":{"one":{"type":"yes_no","instructions":"Ready?"}}}"#.to_string(), "completion marker"),
    ] {
        std::fs::write(&input, content).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_tack"))
            .arg("prepare-trained").arg(&fixture.0).arg(&input).output().unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains(expected));
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn trained_decision_rejects_invalid_controls_before_loading_export() {
    let fixture = Fixture::new();
    let input = fixture.0.join("decision.json");
    std::fs::write(&input, r#"{"request":{"version":1,"state":"ready","questions":{"one":{"type":"yes_no","instructions":"Ready?"}}},"controls":{"one":{"minimum_top_probability":1.1,"minimum_margin":0.0}}}"#).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_tack"))
        .args(["decide-trained", "missing-export"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("confidence thresholds"));
}

#[test]
fn verify_trained_rejects_incomplete_and_duplicate_metadata_without_output() {
    let fixture = Fixture::new();
    for marker in [None, Some(r#"{"format":"x","format":"y"}"#)] {
        if let Some(text) = marker {
            std::fs::write(fixture.0.join("training.json"), text).unwrap();
        }
        let result = Command::new(env!("CARGO_BIN_EXE_tack"))
            .arg("verify-trained")
            .arg(&fixture.0)
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(error.contains("completion marker") || error.contains("metadata JSON"));
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn trained_development_rejects_invalid_dataset_before_loading_export() {
    let fixture = Fixture::new();
    let dataset = fixture.0.join("invalid.jsonl");
    std::fs::write(&dataset, "{\"id\":\"x\",\"id\":\"y\"}\n").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_tack"))
        .args(["score-development-trained", "missing-export"])
        .arg(&dataset)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("invalid JSON record"));
}

#[cfg(feature = "checkpoint")]
#[test]
fn calibrated_decisions_reject_bad_artifacts_before_loading_assets() {
    let fixture = Fixture::new();
    let input = fixture.0.join("input.json");
    let calibration = fixture.0.join("calibration.json");
    std::fs::write(&input, r#"{"request":{"version":1,"state":"ready","questions":{"q":{"type":"yes_no","instructions":"Ready?"}}},"controls":{"q":{"minimum_top_probability":0.8,"minimum_margin":0.0}}}"#).unwrap();
    for text in [
        r#"{"format":"one","format":"two"}"#.to_string(),
        " ".repeat(1_048_577),
    ] {
        std::fs::write(&calibration, text).unwrap();
        for command in ["decide-calibrated", "decide-calibrated-trained"] {
            let mut process = Command::new(env!("CARGO_BIN_EXE_tack"));
            process.args([command, "missing-model-root"]);
            if command == "decide-calibrated" {
                process.arg("smollm2-360m-instruct");
            }
            let result = process.arg(&input).arg(&calibration).output().unwrap();
            assert!(!result.status.success());
            assert!(result.stdout.is_empty());
            assert!(
                String::from_utf8_lossy(&result.stderr).contains("calibration"),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            assert!(!String::from_utf8_lossy(&result.stderr).contains("usage:"));
        }
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn fitted_decisions_reject_invalid_bundle_before_assets() {
    let fixture = Fixture::new();
    let input = fixture.0.join("input.json");
    let fit = fixture.0.join("fit.json");
    std::fs::write(&input, r#"{"request":{"version":1,"state":"ready","questions":{"q":{"type":"yes_no","instructions":"Ready?"}}},"controls":{"q":{"minimum_top_probability":0.8,"minimum_margin":0.0}}}"#).unwrap();
    for text in [
        r#"{"format":"one","format":"two"}"#.to_string(),
        " ".repeat(2_097_153),
    ] {
        std::fs::write(&fit, text).unwrap();
        for command in ["decide-fitted", "decide-fitted-trained"] {
            let mut process = Command::new(env!("CARGO_BIN_EXE_tack"));
            process.args([command, "missing-root"]);
            if command == "decide-fitted" {
                process.arg("smollm2-360m-instruct");
            }
            let result = process.arg(&input).arg(&fit).output().unwrap();
            assert_eq!(result.status.code(), Some(1));
            assert!(result.stdout.is_empty());
            assert!(String::from_utf8_lossy(&result.stderr).contains("confidence fit"));
        }
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn heldout_scoring_rejects_bad_fit_before_dataset_and_assets() {
    let fixture = Fixture::new();
    let fit = fixture.0.join("fit.json");
    std::fs::write(&fit, r#"{"format":"x","format":"y"}"#).unwrap();
    for command in ["score-test-fitted", "score-test-fitted-trained"] {
        let mut process = Command::new(env!("CARGO_BIN_EXE_tack"));
        process.args([command, "missing-root"]);
        if command == "score-test-fitted" {
            process.arg("smollm2-360m-instruct");
        }
        let output = process.arg("missing-dataset").arg(&fit).output().unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("confidence fit"));
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn calibration_fitting_validates_dataset_before_loading_model_assets() {
    let fixture = Fixture::new();
    let dataset = fixture.0.join("invalid.jsonl");
    std::fs::write(&dataset, "{\"id\":1,\"id\":2}\n").unwrap();
    for command in ["fit-calibration", "fit-calibration-trained"] {
        let mut process = Command::new(env!("CARGO_BIN_EXE_tack"));
        process.args([command, "missing-model-root"]);
        if command == "fit-calibration" {
            process.arg("smollm2-360m-instruct");
        }
        let result = process.arg(&dataset).output().unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains("invalid JSON record"));
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn confidence_fitting_admits_requirements_before_data_and_assets() {
    let fixture = Fixture::new();
    let requirements = fixture.0.join("requirements.json");
    for text in [
        r#"{"minimum_selective_accuracy":1.1,"minimum_coverage":0.8}"#.to_string(),
        r#"{"minimum_coverage":0.8,"minimum_coverage":0.8,"minimum_selective_accuracy":0.95}"#
            .to_string(),
        " ".repeat(16_385),
    ] {
        std::fs::write(&requirements, text).unwrap();
        for command in ["fit-confidence", "fit-confidence-trained"] {
            let mut process = Command::new(env!("CARGO_BIN_EXE_tack"));
            process.args([command, "missing-root"]);
            if command == "fit-confidence" {
                process.arg("smollm2-360m-instruct");
            }
            let result = process
                .arg("missing-dataset")
                .arg(&requirements)
                .output()
                .unwrap();
            assert!(!result.status.success());
            assert!(result.stdout.is_empty());
            assert!(String::from_utf8_lossy(&result.stderr).contains("threshold requirements"));
        }
    }
    std::fs::write(
        &requirements,
        r#"{"minimum_selective_accuracy":0.95,"minimum_coverage":0.8}"#,
    )
    .unwrap();
    let data = fixture.0.join("invalid.jsonl");
    std::fs::write(&data, "{\"id\":1,\"id\":2}\n").unwrap();
    for command in ["fit-confidence", "fit-confidence-trained"] {
        let mut process = Command::new(env!("CARGO_BIN_EXE_tack"));
        process.args([command, "missing-root"]);
        if command == "fit-confidence" {
            process.arg("smollm2-360m-instruct");
        }
        let result = process.arg(&data).arg(&requirements).output().unwrap();
        assert_eq!(result.status.code(), Some(1));
        assert!(result.stdout.is_empty());
        assert!(String::from_utf8_lossy(&result.stderr).contains("invalid JSON record"));
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn release_confidence_fitting_validates_usage_requirements_and_data_before_the_release() {
    use std::ffi::OsString;
    let fixture = Fixture::new();
    let fail = |args: Vec<OsString>, expected: &str| {
        let result = Command::new(env!("CARGO_BIN_EXE_tack"))
            .arg("fit-confidence-release")
            .args(&args)
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(1), "{args:?}");
        assert!(result.stdout.is_empty(), "{args:?}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(expected), "{args:?}: {stderr}");
    };
    let words = |items: &[&str]| items.iter().map(OsString::from).collect::<Vec<_>>();
    let usage = "tack fit-confidence-release RELEASE_DIR DATASET REQUIREMENTS [--marker-choice]";
    fail(words(&["release", "dataset"]), usage);
    fail(
        words(&["release", "dataset", "requirements", "extra"]),
        usage,
    );
    fail(
        words(&["release", "dataset", "requirements", "--markers"]),
        "unknown option --markers",
    );

    let release = fixture.0.join("release");
    let requirements = fixture.0.join("requirements.json");
    let invalid = fixture.0.join("invalid.jsonl");
    std::fs::write(&invalid, "{\"id\":1,\"id\":2}\n").unwrap();
    let dataset = fixture.dataset();
    for marker in [false, true] {
        let args = |data: &Path| {
            let mut args = vec![
                release.clone().into(),
                data.into(),
                requirements.clone().into(),
            ];
            if marker {
                args.push(OsString::from("--marker-choice"));
            }
            args
        };
        std::fs::write(
            &requirements,
            r#"{"minimum_selective_accuracy":1.1,"minimum_coverage":0.8}"#,
        )
        .unwrap();
        fail(args(Path::new("missing-dataset")), "threshold requirements");
        std::fs::write(
            &requirements,
            r#"{"minimum_selective_accuracy":0.95,"minimum_coverage":0.8}"#,
        )
        .unwrap();
        fail(args(&invalid), "invalid JSON record");
        let _ = std::fs::remove_dir_all(&release);
        fail(args(&dataset), "regular directory");
        std::fs::create_dir(&release).unwrap();
        std::fs::write(release.join("release.json"), "{}").unwrap();
        fail(args(&dataset), "invalid release manifest");
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn release_development_scoring_validates_usage_and_data_before_the_release() {
    use std::ffi::OsString;
    let fixture = Fixture::new();
    let fail = |args: Vec<OsString>, expected: &str| {
        let result = Command::new(env!("CARGO_BIN_EXE_tack"))
            .arg("score-development-release")
            .args(&args)
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(1), "{args:?}");
        assert!(result.stdout.is_empty(), "{args:?}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains(expected), "{args:?}: {stderr}");
    };
    let words = |items: &[&str]| items.iter().map(OsString::from).collect::<Vec<_>>();
    let usage = "tack score-development-release RELEASE_DIR DATASET [--marker-choice]";
    fail(words(&["release"]), usage);
    fail(words(&["release", "dataset", "extra"]), usage);
    fail(
        words(&["release", "dataset", "--markers"]),
        "unknown option --markers",
    );

    let release = fixture.0.join("release");
    let invalid = fixture.0.join("invalid.jsonl");
    std::fs::write(&invalid, "{\"id\":1,\"id\":2}\n").unwrap();
    let dataset = fixture.dataset();
    for marker in [false, true] {
        let args = |data: &Path| {
            let mut args: Vec<OsString> = vec![release.clone().into(), data.into()];
            if marker {
                args.push(OsString::from("--marker-choice"));
            }
            args
        };
        fail(args(&invalid), "invalid JSON record");
        let _ = std::fs::remove_dir_all(&release);
        fail(args(&dataset), "regular directory");
        std::fs::create_dir(&release).unwrap();
        std::fs::write(release.join("release.json"), "{}").unwrap();
        fail(args(&dataset), "invalid release manifest");
    }
}

#[cfg(feature = "checkpoint")]
#[test]
fn release_heldout_scoring_rejects_bad_fit_before_dataset_and_release() {
    let fixture = Fixture::new();
    let fit = fixture.0.join("fit.json");
    let run = |args: &[&std::ffi::OsStr]| {
        Command::new(env!("CARGO_BIN_EXE_tack"))
            .arg("score-test-fitted-release")
            .args(args)
            .output()
            .unwrap()
    };
    for text in [
        r#"{"format":"x","format":"y"}"#.to_string(),
        " ".repeat(2_097_153),
    ] {
        std::fs::write(&fit, text).unwrap();
        let output = run(&[
            "missing-release".as_ref(),
            "missing-dataset".as_ref(),
            fit.as_os_str(),
        ]);
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("confidence fit"));
    }
    for args in [
        vec!["missing-release".as_ref(), "missing-dataset".as_ref()],
        vec![
            "missing-release".as_ref(),
            "missing-dataset".as_ref(),
            fit.as_os_str(),
            "extra".as_ref(),
        ],
    ] {
        let output = run(&args);
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("usage:")
                && stderr.contains("tack score-test-fitted-release RELEASE_DIR DATASET FIT")
                && stderr.contains(
                    "tack score-development-release RELEASE_DIR DATASET [--marker-choice]"
                )
                && stderr
                    .contains("tack prepare MODEL_ROOT MODEL REQUEST [--v2] [--marker-choice]"),
            "{stderr}"
        );
    }
}

#[test]
fn development_confidence_cli_distinguishes_support_failure_and_invalid_input() {
    let fixture = Fixture::new();
    let dataset = fixture.dataset();
    let mut case: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&dataset).unwrap()).unwrap();
    case["split"] = serde_json::json!("development");
    std::fs::write(&dataset, format!("{case}\n")).unwrap();
    let predictions = fixture.0.join("predictions.jsonl");
    let mut prediction = serde_json::json!({"case_id":"one", "answers":{"decision": {
        "probabilities":{"no":0.1,"yes":0.9},"abstained":false}}});
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_tack"))
            .arg("confidence-support-development")
            .arg(&dataset)
            .arg(&predictions)
            .output()
            .unwrap()
    };
    std::fs::write(&predictions, format!("{prediction}\n")).unwrap();
    let output = run();
    assert_eq!(output.status.code(), Some(0));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["feasible"], true);
    assert_eq!(report["quality_accepted"], false);
    assert!(report["input_sha256"]["predictions"].is_string());
    prediction["answers"]["decision"]["probabilities"] = serde_json::json!({"no":0.5,"yes":0.5});
    std::fs::write(&predictions, format!("{prediction}\n")).unwrap();
    let output = run();
    assert_eq!(output.status.code(), Some(2));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["feasible"], false);
    for split in ["train", "calibration", "test"] {
        case["split"] = serde_json::json!(split);
        std::fs::write(&dataset, format!("{case}\n")).unwrap();
        let output = run();
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
    }
}
