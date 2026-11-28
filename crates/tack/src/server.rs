use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use http_body_util::{BodyExt, Full, Limited};
use hyper::body::{Body, Bytes};
use hyper::http::{header, HeaderMap, Method, Request, Response, StatusCode};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};

pub(crate) const MAX_BODY: usize = 131_072;
pub(crate) const IO_TIMEOUT: Duration = Duration::from_secs(5);
pub(crate) const CONNECTION_TIMEOUT: Duration = Duration::from_secs(300);
pub(crate) type Reply = Response<Full<Bytes>>;

pub struct Config {
    address: SocketAddr,
    token_hash: [u8; 32],
}

impl Config {
    pub fn new(address: &str, token: &str) -> Result<Self, &'static str> {
        let address: SocketAddr = address.parse().map_err(|_| "invalid server address")?;
        if !address.ip().is_loopback() {
            return Err("server requires a loopback address");
        }
        if token.len() != 64 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("TACK_SERVER_TOKEN must contain 64 hexadecimal characters");
        }
        Ok(Self {
            address,
            token_hash: Sha256::digest(token.as_bytes()).into(),
        })
    }

    pub fn from_environment(address: &str) -> Result<Self, &'static str> {
        let token =
            std::env::var("TACK_SERVER_TOKEN").map_err(|_| "TACK_SERVER_TOKEN is required")?;
        Self::new(address, &token)
    }

    pub(crate) fn address(&self) -> SocketAddr {
        self.address
    }

    pub(crate) fn token_hash(&self) -> [u8; 32] {
        self.token_hash
    }
}

struct Work {
    input: tack_core::DecisionInput,
    reply: oneshot::Sender<Result<Vec<u8>, ()>>,
    // Retain the slot until inference ends, even if the HTTP caller disconnects.
    _permit: OwnedSemaphorePermit,
}

struct State {
    host: String,
    token_hash: [u8; 32],
    work: mpsc::Sender<Work>,
    slots: Arc<Semaphore>,
}

pub(crate) fn response(status: StatusCode, body: Vec<u8>) -> Reply {
    let mut response = Response::new(Full::new(Bytes::from(body)));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    response
        .headers_mut()
        .insert(header::CONNECTION, "close".parse().unwrap());
    response
}

pub(crate) fn failure(status: StatusCode, code: &'static str) -> Reply {
    response(
        status,
        serde_json::to_vec(&serde_json::json!({"error":code})).unwrap(),
    )
}

pub(crate) fn single_header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let mut values = headers.get_all(name).iter();
    let value = values.next()?.to_str().ok()?;
    if values.next().is_some() {
        return None;
    }
    Some(value)
}

fn authorize(headers: &HeaderMap, state: &State) -> Result<(), StatusCode> {
    check_access(headers, &state.host, &state.token_hash)
}

/// Reject browser-originated requests, require the exact `Host`, then check the bearer token.
pub(crate) fn check_access(
    headers: &HeaderMap,
    host: &str,
    token_hash: &[u8; 32],
) -> Result<(), StatusCode> {
    if headers.contains_key(header::ORIGIN) || headers.contains_key("sec-fetch-site") {
        return Err(StatusCode::FORBIDDEN);
    }
    if single_header(headers, "host") != Some(host) {
        return Err(StatusCode::FORBIDDEN);
    }
    let token = single_header(headers, "authorization")
        .and_then(|value| value.strip_prefix("Bearer "))
        .filter(|value| value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or(StatusCode::UNAUTHORIZED)?;
    let hash: [u8; 32] = Sha256::digest(token.as_bytes()).into();
    if !bool::from(hash.ct_eq(token_hash)) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    Ok(())
}

async fn handle<B>(request: Request<B>, state: Arc<State>) -> Reply
where
    B: Body<Data = Bytes> + Unpin,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    if let Err(status) = authorize(request.headers(), &state) {
        return failure(status, "access_denied");
    }
    if request.uri().authority().is_some() {
        return failure(StatusCode::BAD_REQUEST, "invalid_uri");
    }
    let path = request
        .uri()
        .path_and_query()
        .map(|p| p.as_str())
        .unwrap_or("");
    if path == "/health" && request.method() == Method::GET {
        let ready = !state.work.is_closed();
        return response(
            if ready {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            },
            serde_json::to_vec(&serde_json::json!({"ready":ready,"quality_accepted":false}))
                .unwrap(),
        );
    }
    if path != "/v1/decide" {
        return failure(StatusCode::NOT_FOUND, "not_found");
    }
    if request.method() != Method::POST {
        return failure(StatusCode::METHOD_NOT_ALLOWED, "method_not_allowed");
    }
    if request.headers().contains_key(header::CONTENT_ENCODING)
        || single_header(request.headers(), "content-type").map(|value| {
            value
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("application/json")
        }) != Some(true)
    {
        return failure(StatusCode::UNSUPPORTED_MEDIA_TYPE, "json_required");
    }
    let permit = match state.slots.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => return failure(StatusCode::SERVICE_UNAVAILABLE, "busy"),
    };
    let body = match tokio::time::timeout(
        IO_TIMEOUT,
        Limited::new(request.into_body(), MAX_BODY).collect(),
    )
    .await
    {
        Err(_) => return failure(StatusCode::REQUEST_TIMEOUT, "body_timeout"),
        Ok(Err(_)) => return failure(StatusCode::PAYLOAD_TOO_LARGE, "body_rejected"),
        Ok(Ok(body)) => body.to_bytes(),
    };
    let input: tack_core::DecisionInput = match std::str::from_utf8(&body)
        .ok()
        .and_then(|text| tack_core::parse_json(text).ok())
    {
        Some(input) => input,
        None => return failure(StatusCode::BAD_REQUEST, "invalid_input"),
    };
    if input.validate().is_err() {
        return failure(StatusCode::BAD_REQUEST, "invalid_input");
    }
    let (reply, result) = oneshot::channel();
    if state
        .work
        .try_send(Work {
            input,
            reply,
            _permit: permit,
        })
        .is_err()
    {
        return failure(StatusCode::SERVICE_UNAVAILABLE, "unavailable");
    }
    match result.await {
        Ok(Ok(body)) => response(StatusCode::OK, body),
        Ok(Err(())) => failure(StatusCode::UNPROCESSABLE_ENTITY, "decision_failed"),
        Err(_) => failure(StatusCode::SERVICE_UNAVAILABLE, "unavailable"),
    }
}

pub fn run(
    config: Config,
    local: tack_runtime::LocalTokenizer,
    fit: tack_runtime::ConfidenceFit,
) -> Result<(), Box<dyn std::error::Error>> {
    // Bind before tensor loading; accept nothing until the session is ready.
    let listener = std::net::TcpListener::bind(config.address)?;
    listener.set_nonblocking(true)?;
    let address = listener.local_addr()?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let (work, mut jobs) = mpsc::channel::<Work>(1);
    let (ready, started) = std::sync::mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        let mut session = match local.session(&fit) {
            Ok(session) => session,
            Err(_) => {
                let _ = ready.send(false);
                return;
            }
        };
        if ready.send(true).is_err() {
            return;
        }
        while let Some(job) = jobs.blocking_recv() {
            if job.reply.is_closed() {
                continue;
            }
            let result = session
                .decide(&job.input)
                .ok()
                .and_then(|value| serde_json::to_vec(&value).ok())
                .ok_or(());
            let _ = job.reply.send(result);
        }
    });
    if started.recv() != Ok(true) {
        let _ = worker.join();
        return Err("cannot start fixed-model inference session".into());
    }
    let state = Arc::new(State {
        host: address.to_string(),
        token_hash: config.token_hash,
        work,
        slots: Arc::new(Semaphore::new(1)),
    });
    eprintln!("tack: local HTTP ready at {address}; quality acceptance remains pending");
    let result = runtime.block_on(serve(listener, state));
    let joined = worker.join();
    result?;
    joined.map_err(|_| "inference worker failed")?;
    Ok(())
}

async fn serve(
    listener: std::net::TcpListener,
    state: Arc<State>,
) -> Result<(), Box<dyn std::error::Error>> {
    serve_until(listener, state, tokio::signal::ctrl_c()).await
}

async fn serve_until<F>(
    listener: std::net::TcpListener,
    state: Arc<State>,
    signal: F,
) -> Result<(), Box<dyn std::error::Error>>
where
    F: std::future::Future<Output = std::io::Result<()>>,
{
    serve_with_connections(listener, state, signal, Arc::new(Semaphore::new(16))).await
}

async fn serve_with_connections<F>(
    listener: std::net::TcpListener,
    state: Arc<State>,
    signal: F,
    connections: Arc<Semaphore>,
) -> Result<(), Box<dyn std::error::Error>>
where
    F: std::future::Future<Output = std::io::Result<()>>,
{
    let listener = tokio::net::TcpListener::from_std(listener)?;
    let mut tasks = tokio::task::JoinSet::new();
    tokio::pin!(signal);
    let result = loop {
        tokio::select! {
            signal = &mut signal => break signal.map_err(Into::into),
            connection = listener.accept() => {
                let (socket, _) = match connection { Ok(connection) => connection, Err(error) => break Err(error.into()) };
                let Ok(permit) = connections.clone().try_acquire_owned() else { continue; };
                let state = state.clone();
                tasks.spawn(async move {
                    let _permit = permit;
                    let service = service_fn(move |request| {
                        let state = state.clone();
                        async move { Ok::<_, std::convert::Infallible>(handle(request, state).await) }
                    });
                    let mut http = http1::Builder::new();
                    http.keep_alive(false).max_buf_size(16_384).timer(TokioTimer::new()).header_read_timeout(IO_TIMEOUT);
                    let _ = tokio::time::timeout(CONNECTION_TIMEOUT, http.serve_connection(TokioIo::new(socket), service)).await;
                });
            }
            _ = tasks.join_next(), if !tasks.is_empty() => {}
        }
    };
    drop(listener);
    // Stop accepting, finish open responses, then close the worker channel.
    while tasks.join_next().await.is_some() {}
    drop(state);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    fn state() -> (Arc<State>, mpsc::Receiver<Work>) {
        let (work, jobs) = mpsc::channel(1);
        (
            Arc::new(State {
                host: "127.0.0.1:9000".into(),
                token_hash: Sha256::digest(TOKEN.as_bytes()).into(),
                work,
                slots: Arc::new(Semaphore::new(1)),
            }),
            jobs,
        )
    }
    fn request(body: impl Into<Bytes>) -> Request<Full<Bytes>> {
        Request::builder()
            .method("POST")
            .uri("/v1/decide")
            .header("host", "127.0.0.1:9000")
            .header("authorization", format!("Bearer {TOKEN}"))
            .header("content-type", "application/json")
            .body(Full::new(body.into()))
            .unwrap()
    }
    #[test]
    fn configuration_rejects_external_addresses_and_bad_tokens() {
        assert!(Config::new("0.0.0.0:9000", TOKEN).is_err());
        assert!(Config::new("192.0.2.1:9000", TOKEN).is_err());
        assert!(Config::new("localhost:9000", TOKEN).is_err());
        assert!(Config::new("127.0.0.1:9000", "short").is_err());
        assert!(Config::new("127.0.0.1:0", TOKEN).is_ok());
        assert!(Config::new("[::1]:9000", TOKEN).is_ok());
    }
    #[tokio::test]
    async fn access_is_checked_before_body_and_work() {
        let (state, mut jobs) = state();
        for (header, value, status) in [
            ("authorization", "Bearer wrong", StatusCode::UNAUTHORIZED),
            ("host", "evil.invalid", StatusCode::FORBIDDEN),
            ("origin", "https://evil.invalid", StatusCode::FORBIDDEN),
        ] {
            let mut input = request("invalid");
            input.headers_mut().insert(header, value.parse().unwrap());
            assert_eq!(handle(input, state.clone()).await.status(), status);
        }
        let mut input = request("invalid");
        input
            .headers_mut()
            .append("authorization", format!("Bearer {TOKEN}").parse().unwrap());
        assert_eq!(
            handle(input, state.clone()).await.status(),
            StatusCode::UNAUTHORIZED
        );
        assert!(jobs.try_recv().is_err());
    }
    #[tokio::test]
    async fn strict_input_limits_and_busy_fail_without_work() {
        let (state, mut jobs) = state();
        for body in [
            "{\"request\":{},\"request\":{}}".to_string(),
            "x".repeat(MAX_BODY + 1),
            "invalid".into(),
        ] {
            let result = handle(request(body.clone()), state.clone()).await;
            assert_eq!(
                result.status(),
                if body.len() > MAX_BODY {
                    StatusCode::PAYLOAD_TOO_LARGE
                } else {
                    StatusCode::BAD_REQUEST
                }
            );
        }
        let _permit = state.slots.clone().acquire_owned().await.unwrap();
        assert_eq!(
            handle(request("invalid"), state.clone()).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert!(jobs.try_recv().is_err());
    }
    #[tokio::test]
    async fn decision_reply_and_worker_disconnect_are_explicit() {
        let (state, mut jobs) = state();
        let body = r#"{"request":{"version":1,"state":"authored","questions":{"q":{"type":"yes_no","instructions":"Yes?"}}},"controls":{"q":{"minimum_top_probability":0,"minimum_margin":0}}}"#;
        let task = tokio::spawn(handle(request(body), state.clone()));
        let job = jobs.recv().await.unwrap();
        assert_eq!(state.slots.available_permits(), 0);
        job.reply.send(Ok(b"{\"fixture\":true}".to_vec())).unwrap();
        drop(job._permit);
        let result = task.await.unwrap();
        assert_eq!(result.status(), StatusCode::OK);
        assert_eq!(
            result.into_body().collect().await.unwrap().to_bytes(),
            Bytes::from_static(b"{\"fixture\":true}")
        );
        drop(jobs);
        assert_eq!(
            handle(request(body), state).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
    #[tokio::test]
    async fn wire_protocol_keeps_health_private_and_shuts_down() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let (work, _jobs) = mpsc::channel(1);
        let state = Arc::new(State {
            host: address.to_string(),
            token_hash: Sha256::digest(TOKEN.as_bytes()).into(),
            work,
            slots: Arc::new(Semaphore::new(1)),
        });
        let (stop, stopped) = oneshot::channel();
        let client = tokio::task::spawn_blocking(move || {
            use std::io::{Read, Write};
            for (authorization, origin, expected) in [
                ("", "", "401"),
                (TOKEN, "Origin: https://evil.invalid\r\n", "403"),
                (TOKEN, "", "200"),
            ] {
                let mut socket = std::net::TcpStream::connect(address).unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .unwrap();
                write!(socket, "GET /health HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {authorization}\r\n{origin}Connection: close\r\n\r\n").unwrap();
                let mut reply = String::new();
                socket.read_to_string(&mut reply).unwrap();
                assert!(
                    reply.starts_with(&format!("HTTP/1.1 {expected}")),
                    "unexpected status"
                );
                if expected == "200" {
                    assert!(reply.contains("\"ready\":true"));
                    assert!(reply.contains("\"quality_accepted\":false"));
                }
                assert!(reply.contains("cache-control: no-store"));
            }
            stop.send(()).unwrap();
        });
        serve_until(listener, state, async {
            let _ = stopped.await;
            Ok(())
        })
        .await
        .unwrap();
        client.await.unwrap();
        assert!(std::net::TcpStream::connect(address).is_err());
    }
    #[tokio::test]
    async fn caller_disconnect_does_not_release_worker_slot() {
        let (state, mut jobs) = state();
        let body = r#"{"request":{"version":1,"state":"authored","questions":{"q":{"type":"yes_no","instructions":"Yes?"}}},"controls":{"q":{"minimum_top_probability":0,"minimum_margin":0}}}"#;
        let task = tokio::spawn(handle(request(body), state.clone()));
        let job = jobs.recv().await.unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(job.reply.is_closed());
        assert_eq!(state.slots.available_permits(), 0);
        assert_eq!(
            handle(request(body), state.clone()).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        drop(job);
        assert_eq!(state.slots.available_permits(), 1);
    }
    fn listener_state() -> (
        std::net::TcpListener,
        SocketAddr,
        Arc<State>,
        mpsc::Receiver<Work>,
    ) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let (work, jobs) = mpsc::channel(1);
        let state = Arc::new(State {
            host: address.to_string(),
            token_hash: Sha256::digest(TOKEN.as_bytes()).into(),
            work,
            slots: Arc::new(Semaphore::new(1)),
        });
        (listener, address, state, jobs)
    }

    #[tokio::test]
    async fn connection_limit_closes_excess_connections_without_a_response() {
        let (listener, address, state, _jobs) = listener_state();
        let connections = Arc::new(Semaphore::new(16));
        let observed = connections.clone();
        let (stop, stopped) = oneshot::channel();
        let control = async move {
            let sockets = tokio::task::spawn_blocking(move || {
                (0..16)
                    .map(|_| std::net::TcpStream::connect(address).unwrap())
                    .collect::<Vec<_>>()
            })
            .await
            .unwrap();
            tokio::time::timeout(Duration::from_secs(2), async {
                while observed.available_permits() != 0 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap();
            tokio::task::spawn_blocking(move || {
                use std::io::{Read, Write};
                let mut excess = std::net::TcpStream::connect(address).unwrap();
                excess.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                let _ = write!(excess, "GET /health HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {TOKEN}\r\n\r\n");
                let mut bytes = [0; 1];
                match excess.read(&mut bytes) {
                    Ok(0) => {},
                    Err(error) if error.kind() == std::io::ErrorKind::ConnectionReset => {},
                    _ => panic!("excess connection was served or left open"),
                }
                drop(sockets);
            }).await.unwrap();
            stop.send(()).unwrap();
        };
        let server = serve_with_connections(
            listener,
            state,
            async {
                let _ = stopped.await;
                Ok(())
            },
            connections,
        );
        let (result, ()) = tokio::join!(server, control);
        result.unwrap();
    }

    #[tokio::test]
    async fn incomplete_headers_and_bodies_have_read_deadlines() {
        let (listener, address, state, mut jobs) = listener_state();
        let (stop, stopped) = oneshot::channel();
        let control = async move {
            let mut clients = Vec::new();
            for body in [false, true] {
                clients.push(tokio::task::spawn_blocking(move || {
                    use std::io::{Read, Write};
                    let mut socket = std::net::TcpStream::connect(address).unwrap();
                    socket.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                    if body {
                        write!(socket, "POST /v1/decide HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{{").unwrap();
                    } else { socket.write_all(b"GET /health HTTP/1.1\r\nHost:").unwrap(); }
                    let mut reply = String::new();
                    socket.read_to_string(&mut reply).unwrap();
                    if body { assert!(reply.starts_with("HTTP/1.1 408")); assert!(reply.contains("body_timeout")); }
                    else { assert!(reply.is_empty()); }
                }));
            }
            for client in clients {
                client.await.unwrap();
            }
            assert!(jobs.try_recv().is_err());
            stop.send(()).unwrap();
        };
        let (result, ()) = tokio::join!(
            serve_until(listener, state, async {
                let _ = stopped.await;
                Ok(())
            }),
            control
        );
        result.unwrap();
    }

    #[tokio::test]
    async fn shutdown_waits_for_an_active_decision_response() {
        let (listener, address, state, mut jobs) = listener_state();
        let (stop, stopped) = oneshot::channel();
        let (done, mut completed) = oneshot::channel();
        let client = tokio::task::spawn_blocking(move || {
            use std::io::{Read, Write};
            let body = r#"{"request":{"version":1,"state":"authored","questions":{"q":{"type":"yes_no","instructions":"Yes?"}}},"controls":{"q":{"minimum_top_probability":0,"minimum_margin":0}}}"#;
            let mut socket = std::net::TcpStream::connect(address).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            write!(socket, "POST /v1/decide HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {TOKEN}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut reply = String::new();
            socket.read_to_string(&mut reply).unwrap();
            assert!(reply.starts_with("HTTP/1.1 200"));
            assert!(reply.contains("fixture"));
        });
        let server = async {
            serve_until(listener, state, async {
                let _ = stopped.await;
                Ok(())
            })
            .await
            .unwrap();
            done.send(()).unwrap();
        };
        let control = async {
            let job = jobs.recv().await.unwrap();
            stop.send(()).unwrap();
            assert!(
                tokio::time::timeout(Duration::from_millis(30), &mut completed)
                    .await
                    .is_err()
            );
            job.reply.send(Ok(b"{\"fixture\":true}".to_vec())).unwrap();
            drop(job._permit);
            client.await.unwrap();
            completed.await.unwrap();
            assert!(jobs.recv().await.is_none());
        };
        tokio::join!(server, control);
    }
}
