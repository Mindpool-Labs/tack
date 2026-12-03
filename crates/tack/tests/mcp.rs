#![cfg(feature = "server")]

mod common;

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use common::*;
use serde_json::{json, Value};
use tack::client::Client;
use tack::daemon::{spawn, DaemonConfig, DaemonHandle};

struct Mcp {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Mcp {
    fn start(socket: &std::path::Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_tack-mcp"))
            .arg("--socket")
            .arg(socket)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        }
    }

    fn send_raw(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
    }

    fn read(&mut self) -> Value {
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or_else(|_| panic!("not JSON: {line:?}"))
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send_raw(
            &json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}).to_string(),
        );
        let reply = self.read();
        assert_eq!(reply["jsonrpc"], "2.0");
        assert_eq!(reply["id"], id);
        reply
    }

    fn call(&mut self, name: &str, arguments: Value) -> Value {
        let reply = self.request("tools/call", json!({"name": name, "arguments": arguments}));
        let result = reply["result"].clone();
        assert!(result.is_object(), "{reply}");
        result
    }

    fn initialize(&mut self) -> Value {
        let reply = self.request(
            "initialize",
            json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}),
        );
        self.send_raw(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
        reply
    }

    fn finish(mut self) {
        drop(self.stdin);
        let status = self.child.wait().unwrap();
        assert!(status.success());
    }
}

fn daemon(scratch: &Scratch, backend: MockBackend) -> DaemonHandle {
    spawn(
        DaemonConfig::new(scratch.socket()),
        backend.factory(),
        vec![triage_pack(), gate_pack()],
    )
    .unwrap()
}

#[test]
fn stdio_initialize_list_and_call_round_trip() {
    let scratch = Scratch::new();
    let stats = Arc::new(MockStats::default());
    let handle = daemon(
        &scratch,
        MockBackend::calibrated(stats.clone(), controls(0.9, 0.0)),
    );
    let mut mcp = Mcp::start(handle.socket_path());

    let init = mcp.initialize();
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(init["result"]["serverInfo"]["name"], "tack-mcp");
    assert_eq!(
        init["result"]["capabilities"]["tools"]["listChanged"],
        false
    );
    // The notification produced no reply: the next reply belongs to the ping.
    assert_eq!(mcp.request("ping", json!({}))["result"], json!({}));

    let tools = mcp.request("tools/list", json!({}))["result"]["tools"].clone();
    let names: Vec<_> = tools
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].clone())
        .collect();
    assert_eq!(
        names,
        vec!["tack_decide", "tack_run_pack", "triage_failed_check"]
    );
    for tool in tools.as_array().unwrap() {
        assert_eq!(tool["annotations"]["readOnlyHint"], true);
        assert_eq!(tool["annotations"]["openWorldHint"], false);
    }

    // Calibrated controls are on by default: 0.85 is below the fitted 0.9 floor.
    let questions = json!({"q": {"type": "yes_no", "instructions": "Ready?"}});
    let result = mcp.call(
        "tack_decide",
        json!({"state": "pick:yes@0.85", "questions": questions}),
    );
    assert_eq!(result["isError"], false);
    let decided = &result["structuredContent"];
    assert_eq!(decided["calibrated"], true);
    assert_eq!(decided["controls"]["q"]["minimum_top_probability"], 0.9);
    assert_eq!(
        decided["decisions"]["q"]["status"]["reason"],
        "below_probability"
    );
    let text: Value = serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(&text, decided);
    let result = mcp.call(
        "tack_decide",
        json!({"state": "pick:yes@0.95", "questions": questions}),
    );
    assert_eq!(
        result["structuredContent"]["decisions"]["q"]["status"]["label"],
        "yes"
    );

    let ran = mcp.call(
        "tack_run_pack",
        json!({"pack_id": "gate-v1", "state": "pick:yes@0.95"}),
    );
    assert_eq!(ran["structuredContent"]["pack_id"], "gate-v1");
    assert_eq!(ran["structuredContent"]["calibrated"], true);
    assert_eq!(
        ran["structuredContent"]["bowline_signals"],
        json!(["test-passed"])
    );

    // Weaker caller controls cannot unlock a confident label.
    let weak = mcp.call(
        "tack_run_pack",
        json!({"pack_id": "triage-ci-v1", "state": "pick:build@0.7",
               "controls": {"cause": {"minimum_top_probability": 0, "minimum_margin": 0}}}),
    );
    assert_eq!(
        weak["structuredContent"]["decisions"]["cause"]["status"]["status"],
        "uncertain"
    );
    assert_eq!(
        weak["structuredContent"]["bowline_signals"],
        json!(["no-progress"])
    );

    let triage = mcp.call(
        "triage_failed_check",
        json!({"diagnostic": "pick:build@0.97"}),
    );
    let summary = &triage["structuredContent"];
    assert_eq!(summary["category"], "build");
    assert_eq!(summary["status"], "selected");
    assert_eq!(summary["bowline_signals"], json!(["test-failed"]));
    assert!(summary.get("uncertain_reason").is_none());
    assert_eq!(summary["calibrated"], false);

    let unclear = mcp.call(
        "triage_failed_check",
        json!({"diagnostic": "something flaky happened"}),
    );
    let summary = &unclear["structuredContent"];
    assert_eq!(summary["category"], "unclear");
    assert_eq!(summary["status"], "uncertain");
    assert!(summary["uncertain_reason"].is_string());
    assert!(summary["confidence"].as_f64().unwrap() < 0.95);
    assert!(summary["margin"].is_number());
    assert_eq!(summary["bowline_signals"], json!(["no-progress"]));

    let missing = mcp.call(
        "tack_run_pack",
        json!({"pack_id": "missing-v1", "state": "x"}),
    );
    assert_eq!(missing["isError"], true);
    assert!(missing["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("unknown_pack"));
    let extra = mcp.call(
        "triage_failed_check",
        json!({"diagnostic": "x", "controls": {}}),
    );
    assert_eq!(extra["isError"], true);
    let unknown = mcp.request("tools/call", json!({"name": "write_file", "arguments": {}}));
    assert_eq!(unknown["error"]["code"], -32602);
    mcp.send_raw("{not json");
    assert_eq!(mcp.read()["error"]["code"], -32700);
    assert_eq!(
        mcp.request("resources/list", json!({}))["error"]["code"],
        -32601
    );
    mcp.finish();
    assert_eq!(stats.loads.load(Ordering::SeqCst), 1);
    drop(handle);
}

#[test]
fn two_concurrent_mcp_clients_share_one_daemon() {
    let scratch = Scratch::new();
    let stats = Arc::new(MockStats::default());
    let backend = MockBackend::calibrated(stats.clone(), controls(0.5, 0.05))
        .with_delay(Duration::from_millis(5));
    let handle = daemon(&scratch, backend);
    let socket = handle.socket_path().to_owned();
    let clients: Vec<_> = (0..2)
        .map(|_| {
            let socket = socket.clone();
            std::thread::spawn(move || {
                let mut mcp = Mcp::start(&socket);
                mcp.initialize();
                for _ in 0..5 {
                    let triage = mcp.call(
                        "triage_failed_check",
                        json!({"diagnostic": "pick:test@0.9"}),
                    );
                    assert_eq!(triage["structuredContent"]["category"], "test");
                }
                mcp.finish();
            })
        })
        .collect();
    for client in clients {
        client.join().unwrap();
    }
    // One daemon, one model load, every call served by the shared worker.
    assert_eq!(stats.loads.load(Ordering::SeqCst), 1);
    assert_eq!(stats.decides.load(Ordering::SeqCst), 10);
    let health = Client::unix(&socket).health().unwrap();
    assert_eq!(health["queue"]["completed"], 10);
    drop(handle);
}

#[test]
fn unreachable_daemon_returns_tool_errors_and_the_server_stays_up() {
    let scratch = Scratch::new();
    let mut mcp = Mcp::start(&scratch.socket());
    // Tools are refused until `initialize` completes.
    assert_eq!(
        mcp.request("tools/list", json!({}))["error"]["code"],
        -32002
    );
    assert_eq!(
        mcp.request("initialize", json!({}))["error"]["code"],
        -32602
    );
    assert_eq!(mcp.initialize()["result"]["serverInfo"]["name"], "tack-mcp");
    let result = mcp.call("triage_failed_check", json!({"diagnostic": "error"}));
    assert_eq!(result["isError"], true);
    assert!(result["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("not running"));
    assert_eq!(mcp.request("ping", json!({}))["result"], json!({}));
    mcp.finish();
}
