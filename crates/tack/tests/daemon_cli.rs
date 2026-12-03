mod common;

use std::process::Command;

use common::*;

fn tack(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_tack"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn pack_validate_accepts_the_reference_pack() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../packs/triage-ci-v1.json");
    let output = tack(&["pack", "validate", path]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["valid"], true);
    assert_eq!(report["pack_id"], "triage-ci-v1");
    assert_eq!(report["allow_uncalibrated"], true);
    assert_eq!(report["bowline_signal_map"], true);
    assert_eq!(report["pack_sha256"].as_str().unwrap().len(), 64);
}

#[test]
fn pack_validate_rejects_an_unsafe_uncertain_projection_without_output() {
    let scratch = Scratch::new();
    let mut pack: serde_json::Value = serde_json::from_str(TRIAGE_PACK_JSON).unwrap();
    pack["bowline_signal_map"]["on_uncertain"] = serde_json::json!(["write"]);
    let path = scratch.path("unsafe.json");
    write(&path, &pack.to_string());
    let output = tack(&["pack", "validate", path.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("progress signals"));
}

#[test]
fn daemon_status_and_stop_report_a_missing_daemon() {
    let scratch = Scratch::new();
    let socket = scratch.socket();
    for sub in ["status", "stop"] {
        let output = tack(&["daemon", sub, "--socket", socket.to_str().unwrap()]);
        assert_eq!(output.status.code(), Some(1));
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["running"], false);
    }
    let output = tack(&["daemon", "restart"]);
    assert_eq!(output.status.code(), Some(1));
}

#[test]
fn triage_and_decide_pack_reject_bad_usage_without_a_daemon() {
    let scratch = Scratch::new();
    let socket = scratch.socket();
    let socket = socket.to_str().unwrap();
    for args in [
        vec!["triage"],
        vec!["triage", "--diagnostic", " "],
        vec!["triage", "--diagnostic", "x", "extra"],
        vec!["decide", "--pack"],
        vec!["decide", "--pack", "triage-ci-v1"],
        vec!["decide", "--pack", "triage-ci-v1", "a", "b"],
    ] {
        let mut full = args.clone();
        full.extend(["--socket", socket]);
        let output = tack(&full);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
    }
    let output = tack(&["triage", "--diagnostic", "error", "--socket", socket]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("not running"));
}

#[test]
fn verify_rejects_a_missing_or_invalid_release_without_output() {
    let scratch = Scratch::new();
    let missing = scratch.path("missing");
    let empty = scratch.path("empty");
    std::fs::create_dir(&empty).unwrap();
    std::fs::write(
        empty.join("release.json"),
        r#"{"format":"tack-release-v1"}"#,
    )
    .unwrap();
    for dir in [&missing, &empty] {
        let output = tack(&["verify", dir.to_str().unwrap()]);
        assert_eq!(output.status.code(), Some(1), "{dir:?}");
        assert!(output.stdout.is_empty());
    }
    let output = tack(&["verify"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("tack verify RELEASE_DIR"));
}

#[test]
fn verify_enforces_an_external_manifest_pin_without_output() {
    use sha2::{Digest, Sha256};
    let scratch = Scratch::new();
    let dir = scratch.path("release");
    std::fs::create_dir(&dir).unwrap();
    let manifest = br#"{"format":"tack-release-v1"}"#;
    std::fs::write(dir.join("release.json"), manifest).unwrap();
    let dir = dir.to_str().unwrap();
    let pin = format!("{:x}", Sha256::digest(manifest));
    let other = "0".repeat(64);
    let failure = |args: &[&str], expected: &str| {
        let output = tack(args);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{args:?}: {stderr}");
        stderr.into_owned()
    };
    // The matching pin passes; the unverified manifest then fails on its own content.
    let matching = failure(
        &["verify", dir, "--manifest-sha256", &pin],
        "invalid release manifest",
    );
    assert!(!matching.contains("external pin"));
    failure(
        &["verify", "--manifest-sha256", &pin, dir],
        "invalid release manifest",
    );
    failure(
        &["verify", dir, "--manifest-sha256", &other],
        "external pin",
    );
    failure(
        &["verify", dir, "--manifest-sha256", &pin.to_uppercase()],
        "lowercase SHA-256",
    );
    failure(&["verify", dir, "--manifest-sha256"], "needs a value");
    failure(
        &[
            "verify",
            dir,
            "--manifest-sha256",
            &pin,
            "--manifest-sha256",
            &pin,
        ],
        "only once",
    );
    failure(&["verify", dir, "--pin", &pin], "unknown option");
    failure(
        &["verify", dir, dir],
        "tack verify RELEASE_DIR [--manifest-sha256 SHA256]",
    );
}

#[test]
fn verify_requires_acceptance_and_fit_together_and_fails_closed_without_output() {
    let scratch = Scratch::new();
    let dir = scratch.path("release");
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("release.json"), r#"{"format":"tack-release-v1"}"#).unwrap();
    let dir = dir.to_str().unwrap();
    let acceptance = scratch.path("acceptance.json");
    write(&acceptance, "{}");
    let acceptance = acceptance.to_str().unwrap();
    let fit = scratch.path("fit.json");
    write(&fit, "{}");
    let fit = fit.to_str().unwrap();
    let failure = |args: &[&str], expected: &str| {
        let output = tack(args);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{args:?}: {stderr}");
    };
    failure(
        &["verify", dir, "--acceptance", acceptance],
        "--acceptance requires --fit",
    );
    failure(
        &["verify", dir, "--fit", fit],
        "--fit requires --acceptance",
    );
    failure(&["verify", dir, "--acceptance"], "needs a value");
    failure(
        &[
            "verify",
            dir,
            "--acceptance",
            acceptance,
            "--acceptance",
            acceptance,
            "--fit",
            fit,
        ],
        "only once",
    );
    failure(
        &[
            "verify",
            "--acceptance",
            acceptance,
            "--fit",
            fit,
            "--fit",
            fit,
            dir,
        ],
        "only once",
    );
    failure(
        &["verify", "--acceptance", acceptance, "--fit", fit],
        "[--acceptance FILE --fit FILE]",
    );
    #[cfg(not(feature = "checkpoint"))]
    failure(
        &["verify", dir, "--acceptance", acceptance, "--fit", fit],
        "--features checkpoint",
    );
    #[cfg(feature = "checkpoint")]
    {
        // The release fails before the fit and the acceptance can grant anything.
        failure(
            &["verify", dir, "--acceptance", acceptance, "--fit", fit],
            "invalid release manifest",
        );
        failure(
            &[
                "verify",
                dir,
                "--acceptance",
                acceptance,
                "--fit",
                "missing-fit.json",
            ],
            "cannot open confidence fit",
        );
        let large = scratch.path("large-fit.json");
        write(&large, &" ".repeat(1_048_577));
        failure(
            &[
                "verify",
                dir,
                "--acceptance",
                acceptance,
                "--fit",
                large.to_str().unwrap(),
            ],
            "confidence fit exceeds 1 MiB",
        );
    }
}

#[cfg(not(feature = "server"))]
#[test]
fn daemon_start_requires_the_server_feature() {
    let output = tack(&["daemon", "start"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("--features server"));
}

#[cfg(feature = "server")]
#[test]
fn daemon_start_rejects_bad_options_before_loading_assets() {
    let scratch = Scratch::new();
    let socket = scratch.socket();
    for args in [
        vec!["--queue-depth", "0"],
        vec!["--queue-depth", "33"],
        vec!["--bogus"],
        vec!["--fit", "missing-fit.json"],
        vec!["--release", "missing-release", "--fit", "missing-fit.json"],
        vec!["--release", "a", "--release", "b"],
    ] {
        let mut full = vec!["daemon", "start", "--socket", socket.to_str().unwrap()];
        full.extend(args.iter().copied());
        let output = tack(&full);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        assert!(output.stdout.is_empty());
    }
    assert!(!socket.exists());
}

#[cfg(feature = "server")]
#[test]
fn cli_status_decide_pack_and_stop_against_a_shared_daemon() {
    use std::sync::Arc;
    let scratch = Scratch::new();
    let handle = tack::daemon::spawn(
        tack::daemon::DaemonConfig::new(scratch.socket()),
        MockBackend::uncalibrated(Arc::new(MockStats::default())).factory(),
        vec![triage_pack()],
    )
    .unwrap();
    let socket = handle.socket_path().to_str().unwrap().to_owned();

    let output = tack(&["daemon", "status", "--socket", &socket]);
    assert!(output.status.success());
    let health: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(health["ready"], true);
    assert_eq!(health["loaded_packs"], serde_json::json!(["triage-ci-v1"]));

    let state = scratch.path("diagnostic.txt");
    write(&state, "pick:dependency-policy@0.92");
    let controls = scratch.path("controls.json");
    write(
        &controls,
        r#"{"cause":{"minimum_top_probability":0.9,"minimum_margin":0.2}}"#,
    );
    let output = tack(&[
        "decide-pack",
        "triage-ci-v1",
        state.to_str().unwrap(),
        "--text",
        "--controls",
        controls.to_str().unwrap(),
        "--socket",
        &socket,
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let outcome: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        outcome["decisions"]["cause"]["status"]["label"],
        "dependency-policy"
    );
    assert_eq!(
        outcome["bowline_signals"],
        serde_json::json!(["critical-error"])
    );
    assert_eq!(outcome["controls"]["cause"]["minimum_top_probability"], 0.9);

    let json_state = scratch.path("state.json");
    write(&json_state, "\"ambiguous\"");
    let output = tack(&[
        "decide-pack",
        "triage-ci-v1",
        json_state.to_str().unwrap(),
        "--socket",
        &socket,
    ]);
    let outcome: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        outcome["bowline_signals"],
        serde_json::json!(["no-progress"])
    );

    // `tack decide --pack` is the same run as `decide-pack`.
    let output = tack(&[
        "decide",
        "--pack",
        "triage-ci-v1",
        state.to_str().unwrap(),
        "--text",
        "--socket",
        &socket,
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let outcome: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(outcome["pack_id"], "triage-ci-v1");
    assert_eq!(
        outcome["decisions"]["cause"]["status"]["label"],
        "dependency-policy"
    );

    let output = tack(&[
        "triage",
        "--diagnostic",
        "pick:environment@0.9",
        "--socket",
        &socket,
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let outcome: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(outcome["pack_id"], "triage-ci-v1");
    assert_eq!(
        outcome["decisions"]["cause"]["status"]["label"],
        "environment"
    );
    assert_eq!(
        outcome["bowline_signals"],
        serde_json::json!(["tool-error"])
    );

    // `stop` always uses the private socket, even when the HTTP transport is configured.
    let output = Command::new(env!("CARGO_BIN_EXE_tack"))
        .args(["daemon", "stop"])
        .env("TACK_DAEMON_SOCKET", &socket)
        .env("TACK_DAEMON_HTTP", "127.0.0.1:9")
        .env("TACK_SERVER_TOKEN", "a".repeat(64))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report, serde_json::json!({"stopped": true}));
    // `stop` returns only after the daemon released its single-instance lock.
    let lock = tack::client::lock_path(std::path::Path::new(&socket)).unwrap();
    std::fs::File::open(&lock).unwrap().try_lock().unwrap();
    handle.join().unwrap();
    let output = tack(&["daemon", "status", "--socket", &socket]);
    assert_eq!(output.status.code(), Some(1));
}

#[cfg(feature = "server")]
#[test]
fn daemon_start_admits_an_acceptance_only_with_a_release_and_fails_before_binding() {
    let scratch = Scratch::new();
    let socket = scratch.socket();
    let acceptance = scratch.path("acceptance.json");
    write(&acceptance, "{}");
    let acceptance = acceptance.to_str().unwrap();
    let fit = scratch.path("fit.json");
    write(&fit, "{}");
    let fit = fit.to_str().unwrap();
    let large = scratch.path("large-fit.json");
    write(&large, &" ".repeat(1_048_577));
    let large = large.to_str().unwrap();
    let only_release = "--acceptance is valid only with --release";
    for (args, expected) in [
        (vec!["--acceptance", acceptance, "--fit", fit], only_release),
        (
            vec![
                "--acceptance",
                acceptance,
                "--export",
                "export",
                "--fit",
                fit,
            ],
            only_release,
        ),
        (
            vec![
                "--acceptance",
                acceptance,
                "--model-root",
                "root",
                "--model",
                "model",
                "--fit",
                fit,
            ],
            only_release,
        ),
        (
            vec![
                "--acceptance",
                acceptance,
                "--release",
                "release",
                "--export",
                "export",
                "--fit",
                fit,
            ],
            only_release,
        ),
        (
            vec!["--acceptance", acceptance, "--release", "missing-release"],
            "--fit is required",
        ),
        (
            vec![
                "--acceptance",
                acceptance,
                "--release",
                "missing-release",
                "--fit",
                "missing-fit.json",
            ],
            "cannot open confidence fit",
        ),
        (
            vec![
                "--acceptance",
                acceptance,
                "--release",
                "missing-release",
                "--fit",
                large,
            ],
            "confidence fit exceeds 1 MiB",
        ),
        (
            vec![
                "--acceptance",
                acceptance,
                "--acceptance",
                acceptance,
                "--release",
                "missing-release",
                "--fit",
                fit,
            ],
            "only once",
        ),
        (vec!["--acceptance"], "needs a value"),
    ] {
        let mut full = vec!["daemon", "start", "--socket", socket.to_str().unwrap()];
        full.extend(args.iter().copied());
        let output = tack(&full);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{args:?}: {stderr}");
        assert!(!socket.exists(), "{args:?}");
    }
    // A release that cannot load gives no daemon, whatever the acceptance says.
    let mut full = vec!["daemon", "start", "--socket", socket.to_str().unwrap()];
    full.extend([
        "--acceptance",
        acceptance,
        "--release",
        "missing-release",
        "--fit",
        fit,
    ]);
    let output = tack(&full);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(!socket.exists());
}
