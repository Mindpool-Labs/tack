//! Thin stdio MCP server (JSON-RPC 2.0, one message per line) backed by `tackd`.
//!
//! Holds no model. Every tool is read-only and forwards to the shared daemon, which applies
//! calibrated confidence controls by default; callers can only tighten them.

use std::io::{BufRead, Write};

use serde_json::{json, Map, Value};
use tack::client::{Client, ClientError};
use tack::pack_runner::{TRIAGE_PACK_ID, TRIAGE_QUESTION_ID, TRIAGE_UNCLEAR_LABEL};

const MAX_LINE_BYTES: usize = 1024 * 1024;
const MAX_DIAGNOSTIC_BYTES: usize = 65_536;
const LATEST_PROTOCOL: &str = "2025-06-18";
/// Neither revision requires JSON-RPC batch arrays, which this server does not accept.
const SUPPORTED_PROTOCOLS: [&str; 2] = ["2025-06-18", "2024-11-05"];
/// Progress signals that an `unclear` triage result must never carry.
const PROGRESS_SIGNALS: [&str; 2] = ["write", "test-passed"];

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const NOT_INITIALIZED: i64 = -32002;

fn annotations(title: &str) -> Value {
    json!({
        "title": title,
        "readOnlyHint": true,
        "destructiveHint": false,
        "idempotentHint": true,
        "openWorldHint": false,
    })
}

fn controls_schema() -> Value {
    json!({
        "type": "object",
        "description": "Optional per-question floors. They can only tighten the pack, fitted, and default thresholds.",
        "additionalProperties": {
            "type": "object",
            "properties": {
                "minimum_top_probability": {"type": "number", "minimum": 0, "maximum": 1},
                "minimum_margin": {"type": "number", "minimum": 0, "maximum": 1}
            },
            "required": ["minimum_top_probability", "minimum_margin"],
            "additionalProperties": false
        }
    })
}

fn tools() -> Value {
    json!([
        {
            "name": "tack_decide",
            "description": "Typed System 1 decision (choice, ordered score, or yes_no) over local JSON state. Returns calibrated probabilities and an explicit uncertain status when confidence controls are not met.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "state": {"description": "Local JSON state to decide over."},
                    "questions": {"type": "object", "description": "Question ID to typed question (choice, score, or yes_no)."},
                    "controls": controls_schema()
                },
                "required": ["state", "questions"],
                "additionalProperties": false
            },
            "annotations": annotations("Tack typed decision"),
        },
        {
            "name": "tack_run_pack",
            "description": "Run an installed DecisionPackV1 by pack_id. Returns decisions, calibrated, pack_id, and fail-closed bowline_signals when the pack declares a signal map.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "pack_id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9._-]{0,63}$"},
                    "state": {"description": "Local JSON state to decide over."},
                    "controls": controls_schema()
                },
                "required": ["pack_id", "state"],
                "additionalProperties": false
            },
            "annotations": annotations("Run Tack decision pack"),
        },
        {
            "name": "triage_failed_check",
            "description": "Classify one failed coding or CI check with the installed triage-ci-v1 pack. An uncertain result reports category unclear with uncertain_reason, confidence, and margin; escalate those to deeper reasoning.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "diagnostic": {"type": "string", "minLength": 1, "maxLength": MAX_DIAGNOSTIC_BYTES}
                },
                "required": ["diagnostic"],
                "additionalProperties": false
            },
            "annotations": annotations("Triage failed check"),
        }
    ])
}

fn rpc_result(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

fn tool_result(value: Value) -> Value {
    json!({
        "content": [{"type": "text", "text": value.to_string()}],
        "structuredContent": value,
        "isError": false,
    })
}

fn tool_error(message: &str) -> Value {
    json!({
        "content": [{"type": "text", "text": message}],
        "isError": true,
    })
}

fn object_args(
    arguments: &Map<String, Value>,
    allowed: &[&str],
    required: &[&str],
) -> Result<(), String> {
    if let Some(key) = arguments
        .keys()
        .find(|key| !allowed.contains(&key.as_str()))
    {
        return Err(format!("unknown argument {key}"));
    }
    if let Some(key) = required.iter().find(|key| !arguments.contains_key(**key)) {
        return Err(format!("missing argument {key}"));
    }
    Ok(())
}

fn forward_body(arguments: &Map<String, Value>, keys: &[&str]) -> Value {
    Value::Object(
        keys.iter()
            .filter_map(|key| arguments.get(*key).map(|v| ((*key).to_owned(), v.clone())))
            .collect(),
    )
}

/// Reduce a `triage-ci-v1` pack outcome. `Uncertain` becomes `unclear`, never a label.
/// Signals must come from the `cause` question, and an `unclear` cause carries no progress
/// signal; otherwise the whole result is refused.
fn triage_summary(outcome: &Value) -> Result<Value, String> {
    let decision = outcome
        .get("decisions")
        .and_then(|d| d.get(TRIAGE_QUESTION_ID))
        .ok_or("triage pack outcome lacks the cause decision")?;
    let status = decision
        .get("status")
        .ok_or("triage decision lacks a status")?;
    let (category, reason) = match status.get("status").and_then(Value::as_str) {
        Some("selected") => (
            status
                .get("label")
                .and_then(Value::as_str)
                .ok_or("selected triage decision lacks a label")?
                .to_owned(),
            Value::Null,
        ),
        Some("uncertain") => (
            TRIAGE_UNCLEAR_LABEL.to_owned(),
            status.get("reason").cloned().unwrap_or(Value::Null),
        ),
        _ => return Err("triage decision has an unknown status".into()),
    };
    let mut summary = json!({
        "category": category,
        "status": status["status"],
        "confidence": decision.get("top_probability").cloned().unwrap_or(Value::Null),
        "margin": decision.get("margin").cloned().unwrap_or(Value::Null),
        "calibrated": outcome.get("calibrated").cloned().unwrap_or(Value::Bool(false)),
        "pack_id": outcome.get("pack_id").cloned().unwrap_or(Value::Null),
        "pack_sha256": outcome.get("pack_sha256").cloned().unwrap_or(Value::Null),
    });
    if !reason.is_null() {
        summary["uncertain_reason"] = reason;
    }
    if let Some(signals) = outcome.get("bowline_signals") {
        if outcome
            .get("bowline_signal_question_id")
            .and_then(Value::as_str)
            != Some(TRIAGE_QUESTION_ID)
        {
            return Err("triage pack signal map does not target the cause question".into());
        }
        let signals = signals
            .as_array()
            .ok_or("triage bowline_signals must be an array")?;
        let unclear = category == TRIAGE_UNCLEAR_LABEL || status["status"] == "uncertain";
        if unclear
            && signals.iter().any(|signal| {
                signal
                    .as_str()
                    .is_none_or(|s| PROGRESS_SIGNALS.contains(&s))
            })
        {
            return Err("unclear triage result carried a progress signal".into());
        }
        summary["bowline_signals"] = Value::Array(signals.clone());
    }
    Ok(summary)
}

fn daemon_error(error: ClientError) -> String {
    error.message
}

fn call_tool(client: &Client, name: &str, arguments: &Map<String, Value>) -> Value {
    let outcome = match name {
        "tack_decide" => object_args(
            arguments,
            &["state", "questions", "controls"],
            &["state", "questions"],
        )
        .and_then(|()| {
            client
                .decide(&forward_body(
                    arguments,
                    &["state", "questions", "controls"],
                ))
                .map_err(daemon_error)
        }),
        "tack_run_pack" => object_args(
            arguments,
            &["pack_id", "state", "controls"],
            &["pack_id", "state"],
        )
        .and_then(|()| {
            let pack_id = arguments["pack_id"]
                .as_str()
                .ok_or_else(|| "pack_id must be a string".to_owned())?;
            client
                .run_pack(pack_id, &forward_body(arguments, &["state", "controls"]))
                .map_err(daemon_error)
        }),
        "triage_failed_check" => {
            object_args(arguments, &["diagnostic"], &["diagnostic"]).and_then(|()| {
                let diagnostic = arguments["diagnostic"]
                    .as_str()
                    .filter(|text| !text.trim().is_empty())
                    .ok_or_else(|| "diagnostic must be a non-empty string".to_owned())?;
                if diagnostic.len() > MAX_DIAGNOSTIC_BYTES {
                    return Err("diagnostic exceeds 64 KiB".into());
                }
                let outcome = client
                    .run_pack(TRIAGE_PACK_ID, &json!({"state": diagnostic}))
                    .map_err(daemon_error)?;
                triage_summary(&outcome)
            })
        }
        _ => unreachable!("tool names are checked before dispatch"),
    };
    match outcome {
        Ok(value) => tool_result(value),
        Err(message) => tool_error(&message),
    }
}

/// Per-connection MCP lifecycle state.
#[derive(Default)]
struct Session {
    initialized: bool,
}

/// Validate `initialize` params and choose the revision to answer with.
fn negotiate(params: &Value) -> Result<&'static str, &'static str> {
    let params = params
        .as_object()
        .ok_or("initialize params must be an object")?;
    let requested = params
        .get("protocolVersion")
        .and_then(Value::as_str)
        .ok_or("initialize needs a string protocolVersion")?;
    if params
        .get("capabilities")
        .is_some_and(|capabilities| !capabilities.is_object())
    {
        return Err("initialize capabilities must be an object");
    }
    Ok(SUPPORTED_PROTOCOLS
        .into_iter()
        .find(|version| *version == requested)
        .unwrap_or(LATEST_PROTOCOL))
}

/// Handle one JSON-RPC message. Returns `None` for notifications.
fn handle_message(line: &str, client: &Client, session: &mut Session) -> Option<Value> {
    let message: Value = match serde_json::from_str(line) {
        Ok(message) => message,
        Err(_) => return Some(rpc_error(Value::Null, PARSE_ERROR, "parse error")),
    };
    let Some(object) = message.as_object() else {
        return Some(rpc_error(Value::Null, INVALID_REQUEST, "invalid request"));
    };
    let id = object.get("id").cloned();
    let valid_id = id
        .as_ref()
        .is_none_or(|id| id.is_string() || id.is_number());
    let method = object.get("method").and_then(Value::as_str);
    if object.get("jsonrpc") != Some(&json!("2.0")) || !valid_id || method.is_none() {
        return Some(rpc_error(
            if valid_id {
                id.unwrap_or(Value::Null)
            } else {
                Value::Null
            },
            INVALID_REQUEST,
            "invalid request",
        ));
    }
    let method = method.unwrap_or_default();
    let id = id?; // Notifications get no response.
    let params = object.get("params").cloned().unwrap_or(json!({}));
    if matches!(method, "tools/list" | "tools/call") && !session.initialized {
        return Some(rpc_error(id, NOT_INITIALIZED, "server not initialized"));
    }
    Some(match method {
        "initialize" => {
            let version = match negotiate(&params) {
                Ok(version) => version,
                Err(message) => return Some(rpc_error(id, INVALID_PARAMS, message)),
            };
            session.initialized = true;
            rpc_result(
                id,
                json!({
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {"name": "tack-mcp", "version": env!("CARGO_PKG_VERSION")},
                    "instructions": "Read-only typed System 1 decisions from the local tackd daemon. Treat uncertain results as a signal to escalate.",
                }),
            )
        }
        "ping" => rpc_result(id, json!({})),
        "tools/list" => rpc_result(id, json!({"tools": tools()})),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str);
            let arguments = match params.get("arguments") {
                None => Some(Map::new()),
                Some(Value::Object(arguments)) => Some(arguments.clone()),
                Some(_) => None,
            };
            match (name, arguments) {
                (Some(name), Some(arguments))
                    if ["tack_decide", "tack_run_pack", "triage_failed_check"].contains(&name) =>
                {
                    rpc_result(id, call_tool(client, name, &arguments))
                }
                (Some(_), Some(_)) => rpc_error(id, INVALID_PARAMS, "unknown tool"),
                _ => rpc_error(
                    id,
                    INVALID_PARAMS,
                    "tools/call needs name and object arguments",
                ),
            }
        }
        _ => rpc_error(id, METHOD_NOT_FOUND, "method not found"),
    })
}

/// Read one `\n`-terminated line of at most `MAX_LINE_BYTES`. Oversized lines are discarded.
fn read_line(input: &mut impl BufRead) -> std::io::Result<Option<Result<String, ()>>> {
    let mut line = Vec::new();
    let mut oversized = false;
    loop {
        let buffer = input.fill_buf()?;
        if buffer.is_empty() {
            return Ok(if line.is_empty() && !oversized {
                None
            } else if oversized {
                Some(Err(()))
            } else {
                Some(String::from_utf8(line).map_err(|_| ()))
            });
        }
        let (chunk, done) = match buffer.iter().position(|b| *b == b'\n') {
            Some(end) => (&buffer[..end], Some(end + 1)),
            None => (buffer, None),
        };
        if !oversized {
            if line.len() + chunk.len() > MAX_LINE_BYTES {
                oversized = true;
                line.clear();
            } else {
                line.extend_from_slice(chunk);
            }
        }
        let consumed = done.unwrap_or(buffer.len());
        input.consume(consumed);
        if done.is_some() {
            return Ok(Some(if oversized {
                Err(())
            } else {
                String::from_utf8(line).map_err(|_| ())
            }));
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let client = match args.as_slice() {
        [] => Client::from_environment()?,
        [flag, path] if flag == "--socket" => Client::unix(path),
        _ => return Err("usage: tack-mcp [--socket PATH]".into()),
    };
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let stdout = std::io::stdout();
    let mut session = Session::default();
    while let Some(line) = read_line(&mut input)? {
        let reply = match line {
            Ok(line) if line.trim().is_empty() => continue,
            Ok(line) => handle_message(line.trim_end_matches('\r'), &client, &mut session),
            Err(()) => Some(rpc_error(
                Value::Null,
                PARSE_ERROR,
                "message too large or not UTF-8",
            )),
        };
        if let Some(reply) = reply {
            let mut out = stdout.lock();
            writeln!(out, "{reply}")?;
            out.flush()?;
        }
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("tack-mcp: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offline() -> Client {
        Client::unix("/nonexistent/tack/tackd.sock")
    }

    fn initialized() -> Session {
        Session { initialized: true }
    }

    #[test]
    fn invalid_messages_get_standard_errors_and_notifications_get_none() {
        let client = offline();
        let mut session = initialized();
        let mut handle = |line: &str| handle_message(line, &client, &mut session);
        assert_eq!(handle("{").unwrap()["error"]["code"], PARSE_ERROR);
        assert_eq!(handle("[]").unwrap()["error"]["code"], INVALID_REQUEST);
        assert_eq!(
            handle(r#"{"jsonrpc":"1.0","id":1,"method":"ping"}"#).unwrap()["error"]["code"],
            INVALID_REQUEST
        );
        assert!(handle(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());
        assert_eq!(
            handle(r#"{"jsonrpc":"2.0","id":2,"method":"nope"}"#).unwrap()["error"]["code"],
            METHOD_NOT_FOUND
        );
    }

    #[test]
    fn tools_are_refused_until_initialize_succeeds() {
        let client = offline();
        let mut session = Session::default();
        for line in [
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"tack_decide","arguments":{}}}"#,
        ] {
            let reply = handle_message(line, &client, &mut session).unwrap();
            assert_eq!(reply["error"]["code"], NOT_INITIALIZED, "{reply}");
        }
        // Ping is allowed before initialization.
        let ping = r#"{"jsonrpc":"2.0","id":3,"method":"ping"}"#;
        assert_eq!(
            handle_message(ping, &client, &mut session).unwrap()["result"],
            json!({})
        );
        for bad in [
            r#"{"jsonrpc":"2.0","id":4,"method":"initialize"}"#,
            r#"{"jsonrpc":"2.0","id":5,"method":"initialize","params":{}}"#,
            r#"{"jsonrpc":"2.0","id":6,"method":"initialize","params":{"protocolVersion":7}}"#,
            r#"{"jsonrpc":"2.0","id":7,"method":"initialize","params":[]}"#,
            r#"{"jsonrpc":"2.0","id":8,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":1}}"#,
        ] {
            let reply = handle_message(bad, &client, &mut session).unwrap();
            assert_eq!(reply["error"]["code"], INVALID_PARAMS, "{bad}");
            assert!(!session.initialized);
        }
        let init = r#"{"jsonrpc":"2.0","id":9,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}"#;
        let reply = handle_message(init, &client, &mut session).unwrap();
        assert_eq!(reply["result"]["protocolVersion"], "2024-11-05");
        assert!(session.initialized);
        let list = r#"{"jsonrpc":"2.0","id":10,"method":"tools/list"}"#;
        assert!(handle_message(list, &client, &mut session).unwrap()["result"]["tools"].is_array());
    }

    #[test]
    fn only_batch_free_protocol_revisions_are_negotiated() {
        for (requested, answered) in [
            ("2025-06-18", "2025-06-18"),
            ("2024-11-05", "2024-11-05"),
            ("2025-03-26", LATEST_PROTOCOL),
            ("1999-01-01", LATEST_PROTOCOL),
        ] {
            assert_eq!(
                negotiate(&json!({"protocolVersion": requested})).unwrap(),
                answered
            );
        }
        assert!(!SUPPORTED_PROTOCOLS.contains(&"2025-03-26"));
    }

    #[test]
    fn every_tool_is_read_only_and_closed_world() {
        for tool in tools().as_array().unwrap() {
            assert_eq!(tool["annotations"]["readOnlyHint"], true);
            assert_eq!(tool["annotations"]["openWorldHint"], false);
            assert_eq!(tool["inputSchema"]["additionalProperties"], false);
        }
    }

    #[test]
    fn unreachable_daemon_is_a_tool_error_not_a_crash() {
        let reply = handle_message(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"triage_failed_check","arguments":{"diagnostic":"error[E0308]"}}}"#,
            &offline(),
            &mut initialized(),
        )
        .unwrap();
        assert_eq!(reply["result"]["isError"], true);
    }

    fn triage_outcome(status: Value, signals: Value, target: Value) -> Value {
        json!({
            "pack_id": "triage-ci-v1", "pack_sha256": "x", "calibrated": false,
            "decisions": {"cause": {"status": status,
                "probabilities": {}, "top_probability": 0.5, "margin": 0.05, "expected_score": null}},
            "bowline_signals": signals,
            "bowline_signal_question_id": target,
        })
    }

    #[test]
    fn uncertain_triage_reports_unclear_with_reason() {
        let outcome = triage_outcome(
            json!({"status": "uncertain", "reason": "below_margin"}),
            json!(["no-progress"]),
            json!("cause"),
        );
        let summary = triage_summary(&outcome).unwrap();
        assert_eq!(summary["category"], "unclear");
        assert_eq!(summary["uncertain_reason"], "below_margin");
        assert_eq!(summary["bowline_signals"], json!(["no-progress"]));
    }

    #[test]
    fn unclear_triage_never_carries_progress_signals() {
        let uncertain = json!({"status": "uncertain", "reason": "below_margin"});
        let unclear_label = json!({"status": "selected", "label": "unclear"});
        for status in [&uncertain, &unclear_label] {
            for progress in ["write", "test-passed"] {
                let outcome = triage_outcome(
                    status.clone(),
                    json!(["no-progress", progress]),
                    json!("cause"),
                );
                let error = triage_summary(&outcome).unwrap_err();
                assert!(error.contains("progress signal"), "{error}");
            }
            let malformed = triage_outcome(status.clone(), json!([7]), json!("cause"));
            assert!(triage_summary(&malformed).is_err());
        }
        // A confident label may carry a progress signal.
        let selected = triage_outcome(
            json!({"status": "selected", "label": "test"}),
            json!(["test-passed"]),
            json!("cause"),
        );
        assert_eq!(triage_summary(&selected).unwrap()["category"], "test");
    }

    #[test]
    fn triage_signals_from_another_question_are_refused() {
        let status = json!({"status": "selected", "label": "build"});
        for target in [json!("severity"), Value::Null] {
            let outcome = triage_outcome(status.clone(), json!(["test-failed"]), target);
            let error = triage_summary(&outcome).unwrap_err();
            assert!(error.contains("cause question"), "{error}");
        }
        // No signals at all is still a valid summary.
        let mut outcome = triage_outcome(status, Value::Null, Value::Null);
        outcome.as_object_mut().unwrap().remove("bowline_signals");
        assert!(triage_summary(&outcome).is_ok());
    }

    #[test]
    fn oversized_lines_are_discarded_without_desynchronizing() {
        let mut data = vec![b'x'; MAX_LINE_BYTES + 10];
        data.extend_from_slice(b"\n{\"ok\":1}\n");
        let mut input = std::io::Cursor::new(data);
        assert_eq!(read_line(&mut input).unwrap(), Some(Err(())));
        assert_eq!(
            read_line(&mut input).unwrap(),
            Some(Ok("{\"ok\":1}".into()))
        );
        assert_eq!(read_line(&mut input).unwrap(), None);
    }
}
