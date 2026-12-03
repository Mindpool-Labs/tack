#![cfg(feature = "server")]

mod common;

use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use common::*;
use serde_json::json;
use tack::client::{Client, ClientErrorKind};
use tack::daemon::{spawn, DaemonConfig, DaemonHandle};

const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn start(
    scratch: &Scratch,
    backend: MockBackend,
    configure: impl FnOnce(&mut DaemonConfig),
) -> (DaemonHandle, Client) {
    let packs = if backend.identity.calibration_fit_sha256.is_some() {
        vec![triage_pack(), gate_pack()]
    } else {
        vec![triage_pack()]
    };
    let mut config = DaemonConfig::new(scratch.socket());
    configure(&mut config);
    let handle = spawn(config, backend.factory(), packs).unwrap();
    let client = Client::unix(handle.socket_path()).with_timeout(Duration::from_secs(20));
    (handle, client)
}

fn calibrated(stats: &Arc<MockStats>) -> MockBackend {
    MockBackend::calibrated(stats.clone(), controls(0.5, 0.05))
}

fn decide_body(state: &str) -> serde_json::Value {
    json!({"state": state, "questions": {"q": {"type": "yes_no", "instructions": "Ready?"}}})
}

#[test]
fn socket_is_private_and_health_reports_packs_queue_and_quality() {
    let scratch = Scratch::new();
    let stats = Arc::new(MockStats::default());
    let (handle, client) = start(&scratch, calibrated(&stats), |_| {});
    let socket = std::fs::symlink_metadata(handle.socket_path()).unwrap();
    assert!(socket.file_type().is_socket());
    assert_eq!(socket.permissions().mode() & 0o777, 0o600);
    let dir = std::fs::metadata(handle.socket_path().parent().unwrap()).unwrap();
    assert_eq!(dir.permissions().mode() & 0o777, 0o700);

    let health = client.health().unwrap();
    assert_eq!(health["ready"], true);
    assert_eq!(health["model_loaded"], true);
    assert_eq!(health["quality_accepted"], false);
    assert_eq!(health["calibrated"], true);
    assert_eq!(health["model_identity_sha256"], MODEL);
    assert_eq!(health["calibration_fit_sha256"], FIT);
    assert_eq!(health["loaded_packs"], json!(["gate-v1", "triage-ci-v1"]));
    assert_eq!(health["queue"]["capacity"], 8);
    assert_eq!(health["queue"]["available"], 8);
    assert_eq!(health["idle_timeout_secs"], 900.0);
    assert_eq!(health["device"], "cpu");
    assert_eq!(health["quantization"], "f32");
    drop(handle);
    assert!(
        !scratch.socket().exists(),
        "socket must be removed after drain"
    );
}

#[test]
fn health_reports_no_accepted_quality_for_a_backend_without_an_acceptance_proof() {
    // A mock backend cannot create the proof, so it cannot state accepted quality.
    let stats = Arc::new(MockStats::default());
    let scratch = Scratch::new();
    let backend = calibrated(&stats);
    assert!(backend.identity.acceptance.is_none());
    let (handle, client) = start(&scratch, backend, |_| {});
    let health = client.health().unwrap();
    assert_eq!(health["ready"], true);
    assert_eq!(health["quality_accepted"], false);
    assert!(health.get("acceptance_sha256").is_none());
    assert_eq!(health["calibration_fit_sha256"], FIT);
    drop(handle);
}

// Explicit opt-in: this test needs a local accepted release; it never downloads one.
// `TACK_TEST_ACCEPTED_RELEASE` names a directory that holds `release/`, `fit.json`, and
// `acceptance.json`. The proof comes from the same verification as `tack daemon start`.
#[test]
fn health_reports_accepted_quality_for_a_verified_release_acceptance() {
    use sha2::{Digest, Sha256};
    use tack::pack_runner::{accept_release, read_accepted_fit, DecisionBackend, RuntimeBackend};
    let Some(root) = std::env::var_os("TACK_TEST_ACCEPTED_RELEASE") else {
        return;
    };
    let root = std::path::Path::new(&root);
    let acceptance = root.join("acceptance.json");
    let fit_bytes = read_accepted_fit(&root.join("fit.json")).unwrap();
    let (local, accepted) = accept_release(
        tack_runtime::LocalTokenizer::load_release(&root.join("release")).unwrap(),
        &fit_bytes,
        &acceptance,
    )
    .unwrap();
    local.verify_release_weights().unwrap();
    let expected: String = Sha256::digest(std::fs::read(&acceptance).unwrap())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(accepted.verified_proof().acceptance_sha256(), expected);

    let scratch = Scratch::new();
    let factory: tack::daemon::BackendFactory = Box::new(move || {
        Ok(Box::new(RuntimeBackend::accepted(local, &accepted)?) as Box<dyn DecisionBackend>)
    });
    let handle = spawn(DaemonConfig::new(scratch.socket()), factory, vec![]).unwrap();
    let client = Client::unix(handle.socket_path()).with_timeout(Duration::from_secs(120));
    let health = client.health().unwrap();
    assert_eq!(health["ready"], true);
    assert_eq!(health["quality_accepted"], true);
    assert_eq!(health["acceptance_sha256"], expected.as_str());
    drop(handle);
}

#[test]
fn loose_existing_directory_is_refused_without_chmod() {
    let scratch = Scratch::new();
    let dir = scratch.socket().parent().unwrap().to_owned();
    std::fs::create_dir(&dir).unwrap();
    for loose in [0o755, 0o710, 0o701] {
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(loose)).unwrap();
        let error = spawn(
            DaemonConfig::new(scratch.socket()),
            calibrated(&Arc::new(MockStats::default())).factory(),
            vec![],
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("mode 0700"), "{error}");
        assert_eq!(
            std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
            loose,
            "startup must never change an existing directory's permissions"
        );
        assert!(!scratch.socket().exists());
        assert!(!scratch.socket().with_extension("sock.lock").exists());
    }
}

#[test]
fn symlinked_socket_directory_is_refused() {
    let scratch = Scratch::new();
    let real = scratch.path("real");
    std::fs::create_dir(&real).unwrap();
    std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o700)).unwrap();
    std::os::unix::fs::symlink(&real, scratch.socket().parent().unwrap()).unwrap();
    let error = spawn(
        DaemonConfig::new(scratch.socket()),
        calibrated(&Arc::new(MockStats::default())).factory(),
        vec![],
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("not a symlink"), "{error}");
    assert!(std::fs::read_dir(&real).unwrap().next().is_none());
}

#[test]
fn private_existing_directory_is_adopted() {
    let scratch = Scratch::new();
    let dir = scratch.socket().parent().unwrap().to_owned();
    std::fs::create_dir(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    let (handle, client) = start(
        &scratch,
        calibrated(&Arc::new(MockStats::default())),
        |_| {},
    );
    assert_eq!(client.health().unwrap()["ready"], true);
    drop(handle);
}

#[test]
fn concurrent_clients_share_one_daemon_and_one_model_load() {
    let scratch = Scratch::new();
    let stats = Arc::new(MockStats::default());
    let backend = calibrated(&stats).with_delay(Duration::from_millis(5));
    let (handle, client) = start(&scratch, backend, |_| {});
    let threads: Vec<_> = (0..6)
        .map(|index| {
            let client = client.clone();
            std::thread::spawn(move || {
                for _ in 0..5 {
                    let outcome = if index % 2 == 0 {
                        client.run_pack("triage-ci-v1", &json!({"state": "pick:build@0.95"}))
                    } else {
                        client.decide(&decide_body("pick:yes@0.9"))
                    }
                    .unwrap();
                    assert!(outcome["decisions"].is_object());
                }
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!(stats.loads.load(Ordering::SeqCst), 1);
    assert_eq!(stats.decides.load(Ordering::SeqCst), 30);
    // One worker: inference never overlaps.
    assert_eq!(stats.max_active.load(Ordering::SeqCst), 1);
    let health = client.health().unwrap();
    assert_eq!(health["queue"]["completed"], 30);
    assert_eq!(health["queue"]["rejected_full"], 0);
    assert_eq!(health["backend"]["loads"], 1);
    drop(handle);
}

#[test]
fn bounded_queue_rejects_excess_requests_without_work() {
    let scratch = Scratch::new();
    let stats = Arc::new(MockStats::default());
    let backend = calibrated(&stats).with_delay(Duration::from_millis(400));
    let (handle, client) = start(&scratch, backend, |config| config.queue_depth = 1);
    let busy = {
        let client = client.clone();
        std::thread::spawn(move || client.decide(&decide_body("pick:yes@0.9")))
    };
    assert!(wait_until(Duration::from_secs(5), || {
        client.health().is_ok_and(|h| h["queue"]["available"] == 0)
    }));
    let error = client.decide(&decide_body("pick:yes@0.9")).unwrap_err();
    assert_eq!(
        error.kind,
        ClientErrorKind::Rejected {
            status: 503,
            code: "queue_full".into()
        }
    );
    assert!(busy.join().unwrap().is_ok());
    let health = client.health().unwrap();
    assert_eq!(health["queue"]["rejected_full"], 1);
    assert_eq!(health["queue"]["completed"], 1);
    assert_eq!(stats.decides.load(Ordering::SeqCst), 1);
    drop(handle);
}

#[test]
fn queue_depth_is_bounded_to_1_through_32() {
    for depth in [0, 33] {
        let scratch = Scratch::new();
        let mut config = DaemonConfig::new(scratch.socket());
        config.queue_depth = depth;
        let backend = calibrated(&Arc::new(MockStats::default()));
        let error = spawn(config, backend.factory(), vec![]).err().unwrap();
        assert!(error.to_string().contains("1..=32"));
        assert!(!scratch.socket().exists());
    }
    assert_eq!(DaemonConfig::new("x").queue_depth, 8);
    assert!(DaemonConfig::new("x")
        .with_idle_timeout_secs(0)
        .idle_timeout
        .is_none());
}

#[test]
fn idle_timeout_unloads_weights_and_the_next_call_reloads() {
    let scratch = Scratch::new();
    let stats = Arc::new(MockStats::default());
    let (handle, client) = start(&scratch, calibrated(&stats), |config| {
        config.idle_timeout = Some(Duration::from_millis(150));
    });
    assert!(wait_until(Duration::from_secs(5), || {
        client.health().is_ok_and(|h| h["model_loaded"] == false)
    }));
    assert_eq!(stats.unloads.load(Ordering::SeqCst), 1);
    let outcome = client.decide(&decide_body("pick:yes@0.9")).unwrap();
    assert_eq!(outcome["decisions"]["q"]["status"]["status"], "selected");
    assert_eq!(stats.loads.load(Ordering::SeqCst), 2);
    let health = client.health().unwrap();
    assert_eq!(health["backend"]["loads"], 2);
    assert!(health["backend"]["unloads"].as_u64().unwrap() >= 1);
    drop(handle);
}

#[test]
fn invalid_requests_after_idle_unload_do_not_reload_weights() {
    let scratch = Scratch::new();
    let stats = Arc::new(MockStats::default());
    let (handle, client) = start(&scratch, calibrated(&stats), |config| {
        config.idle_timeout = Some(Duration::from_millis(150));
    });
    assert!(wait_until(Duration::from_secs(5), || {
        client.health().is_ok_and(|h| h["model_loaded"] == false)
    }));
    assert_eq!(stats.loads.load(Ordering::SeqCst), 1);
    let bad = |result: Result<serde_json::Value, tack::client::ClientError>| {
        assert_eq!(
            result.unwrap_err().kind,
            ClientErrorKind::Rejected {
                status: 422,
                code: "decision_failed".into()
            }
        );
    };
    // Unknown control question, out-of-range control, and a bad generic control set.
    bad(client.run_pack(
        "triage-ci-v1",
        &json!({"state": "pick:build@0.9", "controls": {"bogus": {"minimum_top_probability": 0.5, "minimum_margin": 0.1}}}),
    ));
    bad(client.run_pack(
        "triage-ci-v1",
        &json!({"state": "pick:build@0.9", "controls": {"cause": {"minimum_top_probability": 2, "minimum_margin": 0.1}}}),
    ));
    let mut body = decide_body("pick:yes@0.9");
    body["controls"] = json!({"other": {"minimum_top_probability": 0.5, "minimum_margin": 0.1}});
    bad(client.decide(&body));
    assert_eq!(
        stats.loads.load(Ordering::SeqCst),
        1,
        "invalid requests reloaded weights"
    );
    assert_eq!(stats.decides.load(Ordering::SeqCst), 0);
    let health = client.health().unwrap();
    assert_eq!(health["model_loaded"], false);
    assert_eq!(health["backend"]["loads"], 1);
    assert_eq!(health["queue"]["failed"], 3);
    // A valid request still reloads.
    client.decide(&decide_body("pick:yes@0.9")).unwrap();
    assert_eq!(stats.loads.load(Ordering::SeqCst), 2);
    drop(handle);
}

#[test]
fn second_daemon_on_the_same_socket_is_refused() {
    let scratch = Scratch::new();
    let (handle, client) = start(
        &scratch,
        calibrated(&Arc::new(MockStats::default())),
        |_| {},
    );
    let config = DaemonConfig::new(scratch.socket());
    let error = spawn(
        config,
        calibrated(&Arc::new(MockStats::default())).factory(),
        vec![],
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("another tackd"), "{error}");
    assert_eq!(client.health().unwrap()["ready"], true);
    drop(handle);
}

#[test]
fn startup_fails_closed_on_bad_binding_or_non_socket_path() {
    let scratch = Scratch::new();
    let mismatched = tack_core::DecisionPackV1::from_json_str(&gate_pack_json(OTHER, FIT)).unwrap();
    let error = spawn(
        DaemonConfig::new(scratch.socket()),
        calibrated(&Arc::new(MockStats::default())).factory(),
        vec![mismatched],
    )
    .err()
    .unwrap();
    assert!(
        error.to_string().contains("model_identity_sha256"),
        "{error}"
    );
    assert!(!scratch.socket().exists());

    // A calibrated pack cannot run on an uncalibrated backend.
    let error = spawn(
        DaemonConfig::new(scratch.socket()),
        MockBackend::uncalibrated(Arc::new(MockStats::default())).factory(),
        vec![gate_pack()],
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("calibration fit"), "{error}");

    write(&scratch.socket(), "not a socket");
    let error = spawn(
        DaemonConfig::new(scratch.socket()),
        calibrated(&Arc::new(MockStats::default())).factory(),
        vec![],
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("not a socket"), "{error}");
}

#[test]
fn graceful_shutdown_drains_an_in_flight_request() {
    let scratch = Scratch::new();
    let stats = Arc::new(MockStats::default());
    let backend = calibrated(&stats).with_delay(Duration::from_millis(300));
    let (handle, client) = start(&scratch, backend, |_| {});
    let in_flight = {
        let client = client.clone();
        std::thread::spawn(move || {
            client.run_pack("triage-ci-v1", &json!({"state": "pick:build@0.9"}))
        })
    };
    assert!(wait_until(Duration::from_secs(5), || stats
        .active
        .load(Ordering::SeqCst)
        == 1));
    assert_eq!(client.shutdown().unwrap(), json!({"stopping": true}));
    let outcome = in_flight.join().unwrap().unwrap();
    assert_eq!(outcome["bowline_signals"], json!(["test-failed"]));
    handle.join().unwrap();
    assert!(!scratch.socket().exists());
    assert_eq!(
        client.health().unwrap_err().kind,
        ClientErrorKind::Unavailable
    );
}

#[test]
fn worker_panic_stops_the_daemon_instead_of_reporting_ready() {
    let scratch = Scratch::new();
    let (handle, client) = start(
        &scratch,
        calibrated(&Arc::new(MockStats::default())),
        |_| {},
    );
    let error = client.decide(&decide_body("panic")).unwrap_err();
    assert_eq!(
        error.kind,
        ClientErrorKind::Rejected {
            status: 503,
            code: "unavailable".into()
        }
    );
    // A daemon without a worker must not hold the lock and keep reporting ready.
    assert!(handle.join().is_err());
    assert!(!scratch.socket().exists());
    assert_eq!(
        client.health().unwrap_err().kind,
        ClientErrorKind::Unavailable
    );
}

#[test]
fn invalid_requests_fail_before_work_with_explicit_codes() {
    let scratch = Scratch::new();
    let stats = Arc::new(MockStats::default());
    let (handle, client) = start(&scratch, MockBackend::uncalibrated(stats.clone()), |_| {});
    let rejected = |result: Result<serde_json::Value, tack::client::ClientError>| match result
        .unwrap_err()
        .kind
    {
        ClientErrorKind::Rejected { status, code } => (status, code),
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(
        rejected(client.run_pack("missing-v1", &json!({"state": "x"}))),
        (404, "unknown_pack".into())
    );
    assert_eq!(
        rejected(client.run_pack("triage-ci-v1", &json!({"state": "x", "extra": 1}))),
        (400, "invalid_input".into())
    );
    assert_eq!(
        rejected(client.decide(&json!({"state": "x", "questions": {}}))),
        (400, "invalid_input".into())
    );
    // Uncalibrated daemon: generic decisions need explicit controls.
    let (status, code) = rejected(client.decide(&decide_body("pick:yes@0.9")));
    assert_eq!((status, code.as_str()), (422, "decision_failed"));
    // The gate pack is calibrated and is not registered on this uncalibrated daemon.
    assert_eq!(stats.decides.load(Ordering::SeqCst), 0);
    drop(handle);
}

#[test]
fn uncertain_pack_results_fail_closed_over_the_socket() {
    let scratch = Scratch::new();
    let (handle, client) = start(
        &scratch,
        calibrated(&Arc::new(MockStats::default())),
        |_| {},
    );
    let outcome = client
        .run_pack(
            "triage-ci-v1",
            &json!({"state": "ambiguous log", "controls": {"cause": {"minimum_top_probability": 0, "minimum_margin": 0}}}),
        )
        .unwrap();
    assert_eq!(
        outcome["decisions"]["cause"]["status"]["status"],
        "uncertain"
    );
    assert_eq!(
        outcome["controls"]["cause"]["minimum_top_probability"],
        0.75
    );
    assert_eq!(outcome["bowline_signals"], json!(["no-progress"]));
    assert_eq!(outcome["calibrated"], false);
    let gate = client
        .run_pack("gate-v1", &json!({"state": "pick:yes@0.58"}))
        .unwrap();
    assert_eq!(gate["decisions"]["passed"]["status"]["status"], "uncertain");
    assert_eq!(gate["bowline_signals"], json!([]));
    assert_eq!(gate["calibrated"], true);
    assert!(outcome.get("state").is_none(), "responses never echo state");
    drop(handle);
}

#[test]
fn loopback_http_transport_requires_the_token_and_cannot_stop_the_daemon() {
    let scratch = Scratch::new();
    let mut config = DaemonConfig::new(scratch.socket());
    config.http = Some(tack::server::Config::new("127.0.0.1:0", TOKEN).unwrap());
    let handle = match spawn(
        config,
        calibrated(&Arc::new(MockStats::default())).factory(),
        vec![triage_pack()],
    ) {
        Ok(handle) => handle,
        Err(error) if error.to_string().contains("Operation not permitted") => {
            eprintln!("skipping: loopback bind is not permitted here");
            return;
        }
        Err(error) => panic!("{error}"),
    };
    let address = handle.http_address().unwrap().to_string();
    let http = Client::http(&address, TOKEN).unwrap();
    assert_eq!(http.health().unwrap()["ready"], true);
    let outcome = http
        .run_pack("triage-ci-v1", &json!({"state": "pick:environment@0.9"}))
        .unwrap();
    assert_eq!(outcome["bowline_signals"], json!(["tool-error"]));
    let wrong = Client::http(&address, &"f".repeat(64)).unwrap();
    assert_eq!(
        wrong.health().unwrap_err().kind,
        ClientErrorKind::Rejected {
            status: 401,
            code: "access_denied".into()
        }
    );
    assert_eq!(
        http.shutdown().unwrap_err().kind,
        ClientErrorKind::Rejected {
            status: 404,
            code: "not_found".into()
        }
    );
    drop(handle);
}
