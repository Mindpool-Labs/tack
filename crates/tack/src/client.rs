//! Thin blocking client for `tackd` over its private Unix socket or loopback HTTP.
//! Uses only `std`; it starts instantly and holds no model state.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Environment override for the daemon socket path.
pub const SOCKET_ENV: &str = "TACK_DAEMON_SOCKET";
/// Environment selector for the loopback HTTP transport (`127.0.0.1:<port>`).
pub const HTTP_ENV: &str = "TACK_DAEMON_HTTP";
/// Bearer token for the loopback HTTP transport (64 hexadecimal characters).
pub const TOKEN_ENV: &str = "TACK_SERVER_TOKEN";
/// Socket file name inside the private runtime directory.
pub const SOCKET_NAME: &str = "tackd.sock";
/// Largest response the client accepts.
pub const MAX_RESPONSE_BYTES: u64 = 4 * 1024 * 1024;
/// Default deadline for one request, including queue wait and inference.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);

/// `$XDG_RUNTIME_DIR/tack/tackd.sock`, else `$HOME/.cache/tack/tackd.sock`.
pub fn default_socket_path() -> Result<PathBuf, ClientError> {
    if let Some(runtime) = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(runtime).join("tack").join(SOCKET_NAME));
    }
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .ok_or_else(|| ClientError::config("HOME or XDG_RUNTIME_DIR is required"))?;
    Ok(PathBuf::from(home)
        .join(".cache")
        .join("tack")
        .join(SOCKET_NAME))
}

/// `<socket>.lock` beside the socket: the daemon holds an exclusive `flock` on it while it runs.
pub fn lock_path(socket: &Path) -> Option<PathBuf> {
    let mut name = socket.file_name()?.to_owned();
    name.push(".lock");
    Some(socket.with_file_name(name))
}

/// Socket path from `TACK_DAEMON_SOCKET`, else [`default_socket_path`].
pub fn socket_path_from_environment() -> Result<PathBuf, ClientError> {
    match std::env::var_os(SOCKET_ENV).filter(|v| !v.is_empty()) {
        Some(path) => Ok(PathBuf::from(path)),
        None => default_socket_path(),
    }
}

/// Valid `pack_id`: 1..=64 of `[a-z0-9._-]`, starting with a letter or digit.
pub fn is_valid_pack_id(value: &str) -> bool {
    (1..=64).contains(&value.len())
        && value.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
        })
        && value
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClientErrorKind {
    /// Bad client configuration or argument.
    Config,
    /// The daemon is not reachable on the configured transport.
    Unavailable,
    /// The daemon answered with a non-success status and error code.
    Rejected { status: u16, code: String },
    /// The response is malformed or exceeds limits.
    Protocol,
    /// The Unix-socket peer is not this effective user, or its credentials are unreadable.
    Untrusted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientError {
    pub kind: ClientErrorKind,
    pub message: String,
}

impl ClientError {
    fn config(message: impl Into<String>) -> Self {
        Self {
            kind: ClientErrorKind::Config,
            message: message.into(),
        }
    }
    fn unavailable(message: impl Into<String>) -> Self {
        Self {
            kind: ClientErrorKind::Unavailable,
            message: message.into(),
        }
    }
    fn protocol(message: impl Into<String>) -> Self {
        Self {
            kind: ClientErrorKind::Protocol,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for ClientError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ClientError {}

#[derive(Clone)]
enum Endpoint {
    Unix(PathBuf),
    Http { address: SocketAddr, token: String },
}

impl std::fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unix(path) => f.debug_tuple("Unix").field(path).finish(),
            Self::Http { address, .. } => f
                .debug_struct("Http")
                .field("address", address)
                .field("token", &"<redacted>")
                .finish(),
        }
    }
}

/// Blocking `tackd` client. Each call opens one connection and sends one request.
#[derive(Clone)]
pub struct Client {
    endpoint: Endpoint,
    timeout: Duration,
}

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("endpoint", &self.endpoint)
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl Client {
    pub fn unix(path: impl Into<PathBuf>) -> Self {
        Self {
            endpoint: Endpoint::Unix(path.into()),
            timeout: DEFAULT_TIMEOUT,
        }
    }

    /// Loopback-only HTTP client with the daemon bearer token.
    pub fn http(address: &str, token: &str) -> Result<Self, ClientError> {
        let address: SocketAddr = address
            .parse()
            .map_err(|_| ClientError::config("invalid daemon HTTP address"))?;
        if !address.ip().is_loopback() {
            return Err(ClientError::config("daemon HTTP address must be loopback"));
        }
        if token.len() != 64 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(ClientError::config(
                "TACK_SERVER_TOKEN must contain 64 hexadecimal characters",
            ));
        }
        Ok(Self {
            endpoint: Endpoint::Http {
                address,
                token: token.to_owned(),
            },
            timeout: DEFAULT_TIMEOUT,
        })
    }

    /// `TACK_DAEMON_HTTP` + `TACK_SERVER_TOKEN` if set, else the Unix socket.
    pub fn from_environment() -> Result<Self, ClientError> {
        if let Some(address) = std::env::var(HTTP_ENV).ok().filter(|v| !v.is_empty()) {
            let token = std::env::var(TOKEN_ENV)
                .map_err(|_| ClientError::config("TACK_SERVER_TOKEN is required"))?;
            return Self::http(&address, &token);
        }
        Ok(Self::unix(socket_path_from_environment()?))
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Socket path for the Unix transport.
    pub fn socket_path(&self) -> Option<&Path> {
        match &self.endpoint {
            Endpoint::Unix(path) => Some(path),
            Endpoint::Http { .. } => None,
        }
    }

    pub fn health(&self) -> Result<serde_json::Value, ClientError> {
        self.call("GET", "/health", None)
    }

    /// `body` is `{state, questions, controls?}`.
    pub fn decide(&self, body: &serde_json::Value) -> Result<serde_json::Value, ClientError> {
        self.call("POST", "/v1/decide", Some(body))
    }

    /// `body` is `{state, controls?}`.
    pub fn run_pack(
        &self,
        pack_id: &str,
        body: &serde_json::Value,
    ) -> Result<serde_json::Value, ClientError> {
        if !is_valid_pack_id(pack_id) {
            return Err(ClientError::config("invalid pack_id"));
        }
        self.call("POST", &format!("/v1/pack/{pack_id}"), Some(body))
    }

    /// Ask the daemon to drain and exit. Only the Unix transport accepts this.
    pub fn shutdown(&self) -> Result<serde_json::Value, ClientError> {
        self.call("POST", "/v1/shutdown", Some(&serde_json::json!({})))
    }

    fn call(
        &self,
        method: &str,
        path: &str,
        body: Option<&serde_json::Value>,
    ) -> Result<serde_json::Value, ClientError> {
        let body = body
            .map(serde_json::to_vec)
            .transpose()
            .map_err(|_| ClientError::config("cannot encode request body"))?;
        let (status, bytes) = self.exchange(method, path, body.as_deref())?;
        let value: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|_| ClientError::protocol("daemon response is not JSON"))?;
        if (200..300).contains(&status) {
            return Ok(value);
        }
        let code = value
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let detail = value
            .get("detail")
            .and_then(|v| v.as_str())
            .map(|detail| format!(": {detail}"))
            .unwrap_or_default();
        Err(ClientError {
            message: format!("tackd rejected the request ({status} {code}){detail}"),
            kind: ClientErrorKind::Rejected { status, code },
        })
    }

    fn exchange(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
    ) -> Result<(u16, Vec<u8>), ClientError> {
        let mut head = format!("{method} {path} HTTP/1.1\r\n");
        match &self.endpoint {
            Endpoint::Unix(_) => head.push_str("Host: localhost\r\n"),
            Endpoint::Http { address, token } => {
                head.push_str(&format!(
                    "Host: {address}\r\nAuthorization: Bearer {token}\r\n"
                ));
            }
        }
        head.push_str("Connection: close\r\n");
        if let Some(body) = body {
            head.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body.len()
            ));
        }
        head.push_str("\r\n");
        let mut message = head.into_bytes();
        message.extend_from_slice(body.unwrap_or_default());
        // One budget for connect, send, queue wait, inference, and the full reply.
        let deadline = Deadline(Instant::now() + self.timeout);
        let response = match &self.endpoint {
            Endpoint::Unix(path) => {
                let stream = UnixStream::connect(path).map_err(|_| {
                    ClientError::unavailable(format!("tackd is not running at {}", path.display()))
                })?;
                verify_peer(&stream)?;
                round_trip(stream, &message, deadline)?
            }
            Endpoint::Http { address, .. } => {
                let connect = deadline.remaining()?.min(Duration::from_secs(5));
                let stream = TcpStream::connect_timeout(address, connect).map_err(|_| {
                    ClientError::unavailable(format!("tackd is not reachable at {address}"))
                })?;
                round_trip(stream, &message, deadline)?
            }
        };
        parse_response(&response)
    }
}

/// Refuse a socket whose server is not this effective user, before any request byte is sent.
fn verify_peer(stream: &UnixStream) -> Result<(), ClientError> {
    let untrusted = |message: &str| ClientError {
        kind: ClientErrorKind::Untrusted,
        message: message.to_owned(),
    };
    let peer = crate::peer::peer_uid(stream)
        .map_err(|_| untrusted("cannot read the tackd socket peer credentials"))?;
    if peer != crate::peer::effective_uid() {
        return Err(untrusted(
            "tackd socket peer is not owned by the current effective user",
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Deadline(Instant);

impl Deadline {
    fn remaining(self) -> Result<Duration, ClientError> {
        self.0
            .checked_duration_since(Instant::now())
            .filter(|left| !left.is_zero())
            .ok_or_else(|| ClientError::unavailable("tackd request exceeded its deadline"))
    }
}

/// A stream whose per-call timeouts can be clamped to the remaining request budget.
trait TimedStream: Read + Write {
    fn set_write_deadline(&self, timeout: Duration) -> std::io::Result<()>;
    fn set_read_deadline(&self, timeout: Duration) -> std::io::Result<()>;
}

impl TimedStream for UnixStream {
    fn set_write_deadline(&self, timeout: Duration) -> std::io::Result<()> {
        self.set_write_timeout(Some(timeout))
    }

    fn set_read_deadline(&self, timeout: Duration) -> std::io::Result<()> {
        self.set_read_timeout(Some(timeout))
    }
}

impl TimedStream for TcpStream {
    fn set_write_deadline(&self, timeout: Duration) -> std::io::Result<()> {
        self.set_write_timeout(Some(timeout))
    }

    fn set_read_deadline(&self, timeout: Duration) -> std::io::Result<()> {
        self.set_read_timeout(Some(timeout))
    }
}

fn round_trip<S: TimedStream>(
    mut stream: S,
    message: &[u8],
    deadline: Deadline,
) -> Result<Vec<u8>, ClientError> {
    let initial = deadline.remaining()?;
    stream
        .set_write_deadline(initial)
        .and_then(|()| stream.set_read_deadline(initial))
        .map_err(|_| ClientError::unavailable("cannot configure tackd connection"))?;
    let send_failed = || ClientError::unavailable("cannot send request to tackd");
    let mut sent = 0;
    while sent < message.len() {
        let left = deadline.remaining()?;
        let _ = stream.set_write_deadline(left);
        match stream.write(&message[sent..]) {
            Ok(0) => return Err(send_failed()),
            Ok(written) => sent += written,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return Err(send_failed()),
        }
    }
    let _ = stream.set_write_deadline(deadline.remaining()?);
    stream.flush().map_err(|_| send_failed())?;
    let mut response = Vec::new();
    let mut chunk = [0u8; 16_384];
    loop {
        let left = deadline.remaining()?;
        // On macOS, setsockopt(SO_RCVTIMEO) can return EINVAL once the peer has closed a Unix
        // socket (`Connection: close`), even while response bytes remain buffered for read().
        // The initial timeout is already armed and every iteration enforces `deadline.remaining()`.
        let _ = stream.set_read_deadline(left);
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                response.extend_from_slice(&chunk[..read]);
                if response.len() as u64 > MAX_RESPONSE_BYTES {
                    return Err(ClientError::protocol("tackd response exceeds 4 MiB"));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => {
                return Err(ClientError::unavailable(
                    "tackd closed or timed out before replying",
                ))
            }
        }
    }
    Ok(response)
}

/// Parse a `Connection: close` HTTP/1.1 response with a `Content-Length` body.
fn parse_response(response: &[u8]) -> Result<(u16, Vec<u8>), ClientError> {
    let split = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| ClientError::protocol("incomplete tackd response"))?;
    let head = std::str::from_utf8(&response[..split])
        .map_err(|_| ClientError::protocol("invalid tackd response head"))?;
    let body = &response[split + 4..];
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.strip_prefix("HTTP/1.1 "))
        .and_then(|rest| rest.get(..3))
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| ClientError::protocol("invalid tackd status line"))?;
    let mut length = None;
    for line in lines {
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| ClientError::protocol("invalid tackd response header"))?;
        if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(ClientError::protocol("unsupported tackd transfer encoding"));
        }
        if name.eq_ignore_ascii_case("content-length") {
            if length.is_some() {
                return Err(ClientError::protocol("duplicate tackd content-length"));
            }
            length = Some(
                value
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| ClientError::protocol("invalid tackd content-length"))?,
            );
        }
    }
    let length = length.ok_or_else(|| ClientError::protocol("missing tackd content-length"))?;
    if body.len() != length {
        return Err(ClientError::protocol("truncated tackd response body"));
    }
    Ok((status, body.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bounded_responses_and_rejects_malformed_ones() {
        let ok =
            b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 2\r\n\r\n{}";
        assert_eq!(parse_response(ok).unwrap(), (200, b"{}".to_vec()));
        for bad in [
            &b"HTTP/1.1 200 OK\r\ncontent-length: 5\r\n\r\n{}"[..],
            b"HTTP/1.1 200 OK\r\n\r\n{}",
            b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
            b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\ncontent-length: 2\r\n\r\n{}",
            b"garbage",
        ] {
            assert_eq!(
                parse_response(bad).unwrap_err().kind,
                ClientErrorKind::Protocol
            );
        }
    }

    #[test]
    fn http_client_is_loopback_and_token_only() {
        let token = "a".repeat(64);
        assert!(Client::http("127.0.0.1:9", &token).is_ok());
        assert!(Client::http("[::1]:9", &token).is_ok());
        assert!(Client::http("192.0.2.1:9", &token).is_err());
        assert!(Client::http("127.0.0.1:9", "short").is_err());
    }

    #[test]
    fn pack_ids_cannot_escape_the_route() {
        assert!(is_valid_pack_id("triage-ci-v1"));
        for bad in ["", "../health", "Triage", "a/b", "-x", &"a".repeat(65)] {
            assert!(!is_valid_pack_id(bad));
        }
        let client = Client::unix("/nonexistent/tackd.sock");
        let error = client.run_pack("../x", &serde_json::json!({})).unwrap_err();
        assert_eq!(error.kind, ClientErrorKind::Config);
    }

    #[test]
    fn debug_output_never_contains_the_bearer_token() {
        let token = "a".repeat(64);
        let client = Client::http("127.0.0.1:9", &token).unwrap();
        let debug = format!("{client:?}");
        assert!(!debug.contains(&token), "{debug}");
        assert!(debug.contains("<redacted>"), "{debug}");
        assert!(!format!("{client:#?}").contains(&token));
    }

    #[test]
    fn a_slow_drip_peer_cannot_outlast_the_overall_deadline() {
        let (client_end, mut server_end) = UnixStream::pair().unwrap();
        let drip = std::thread::spawn(move || {
            let mut request = [0u8; 64];
            let _ = server_end.read(&mut request);
            // One byte every 50 ms: each read finishes well inside a per-call timeout.
            for _ in 0..40 {
                if server_end.write_all(b"x").is_err() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let started = Instant::now();
        let deadline = Deadline(started + Duration::from_millis(300));
        let error = round_trip(client_end, b"GET / HTTP/1.1\r\n\r\n", deadline).unwrap_err();
        assert_eq!(error.kind, ClientErrorKind::Unavailable);
        assert!(started.elapsed() < Duration::from_millis(1_000));
        drip.join().unwrap();
    }

    #[test]
    fn lock_path_sits_beside_the_socket() {
        assert_eq!(
            lock_path(Path::new("/run/tack/tackd.sock")).unwrap(),
            PathBuf::from("/run/tack/tackd.sock.lock")
        );
    }

    #[test]
    fn missing_socket_reports_unavailable() {
        let client = Client::unix("/nonexistent/tack/tackd.sock");
        assert_eq!(
            client.health().unwrap_err().kind,
            ClientErrorKind::Unavailable
        );
    }
}
