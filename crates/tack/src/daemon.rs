//! `tackd`: one shared local decision daemon per user.
//!
//! The daemon owns one [`DecisionBackend`] on one worker thread and serves it over a
//! private Unix socket (mode `0600` inside a mode `0700` directory owned by the effective
//! UID, peer UID checked) and, optionally, the hardened loopback HTTP transport from
//! [`crate::server`]. Each transport has its own connection pool.
//! A bounded queue admits up to `queue_depth` requests; excess requests get `503`.
//! After `idle_timeout` without work the worker unloads weights; the next valid request
//! reloads them. Requests are validated before any reload.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{DirBuilder, File, OpenOptions, TryLockError};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::time::Duration;

use http_body_util::{BodyExt, Limited};
use hyper::body::{Body, Bytes};
use hyper::http::{header, Method, Request, StatusCode};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use serde::Deserialize;
use tack_core::{ConfidenceControls, DecisionPackV1, Question, ValidationError};
use tokio::sync::{oneshot, Notify, OwnedSemaphorePermit, Semaphore};

use crate::pack_runner::{
    prepare_decide, prepare_pack, BackendIdentity, DecisionBackend, PackRegistry, PreparedDecide,
    PreparedPack,
};
use crate::server::{
    check_access, failure, response, single_header, Reply, CONNECTION_TIMEOUT, IO_TIMEOUT, MAX_BODY,
};

pub const DEFAULT_QUEUE_DEPTH: usize = 8;
pub const MAX_QUEUE_DEPTH: usize = 32;
pub const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 900;
/// Connections on the peer-verified private socket. Never shared with HTTP.
const MAX_UNIX_CONNECTIONS: usize = 32;
/// Connections on the loopback HTTP transport, which accepts before the token check.
const MAX_HTTP_CONNECTIONS: usize = 32;
// `sockaddr_un.sun_path` is 104 bytes on macOS and 108 on Linux, including the NUL.
const MAX_SOCKET_PATH: usize = 100;

pub type DaemonError = Box<dyn std::error::Error + Send + Sync>;

/// Builds the backend on the worker thread, so a backend need not be `Send`.
pub type BackendFactory =
    Box<dyn FnOnce() -> Result<Box<dyn DecisionBackend>, ValidationError> + Send>;

pub struct DaemonConfig {
    pub socket_path: PathBuf,
    /// Admitted requests (queued plus in flight). `1..=32`.
    pub queue_depth: usize,
    /// `None` keeps the weights resident.
    pub idle_timeout: Option<Duration>,
    /// Optional loopback HTTP transport with bearer token.
    pub http: Option<crate::server::Config>,
    /// Serve OIPS v1.0.0-draft decision responses: flat `status` with `label` or `reason`,
    /// and neutral `signals` / `signal_question_id` next to the Bowline fields.
    pub oips_v1: bool,
}

impl DaemonConfig {
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            queue_depth: DEFAULT_QUEUE_DEPTH,
            idle_timeout: Some(Duration::from_secs(DEFAULT_IDLE_TIMEOUT_SECS)),
            http: None,
            oips_v1: false,
        }
    }

    /// `0` keeps the weights resident.
    pub fn with_idle_timeout_secs(mut self, secs: u64) -> Self {
        self.idle_timeout = (secs > 0).then(|| Duration::from_secs(secs));
        self
    }

    pub fn validate(&self) -> Result<(), DaemonError> {
        if !(1..=MAX_QUEUE_DEPTH).contains(&self.queue_depth) {
            return Err("queue depth must be in 1..=32".into());
        }
        if self.idle_timeout.is_some_and(|timeout| timeout.is_zero()) {
            return Err("idle timeout must be positive; use None to stay resident".into());
        }
        if self.socket_path.as_os_str().len() > MAX_SOCKET_PATH {
            return Err("socket path exceeds 100 bytes".into());
        }
        Ok(())
    }
}

#[derive(Default)]
struct Stats {
    queued: AtomicUsize,
    in_flight: AtomicUsize,
    completed: AtomicU64,
    failed: AtomicU64,
    rejected_full: AtomicU64,
    loads: AtomicU64,
    unloads: AtomicU64,
    loaded: AtomicBool,
}

enum Work {
    Decide {
        request: tack_core::Request,
        controls: Option<BTreeMap<String, ConfidenceControls>>,
    },
    Pack {
        pack_id: String,
        state: serde_json::Value,
        controls: Option<BTreeMap<String, ConfidenceControls>>,
    },
}

struct Job {
    work: Work,
    reply: oneshot::Sender<Result<Vec<u8>, String>>,
    // Held until inference ends, even if the caller disconnects.
    permit: OwnedSemaphorePermit,
}

struct Shared {
    jobs: std_mpsc::SyncSender<Job>,
    slots: Arc<Semaphore>,
    queue_depth: usize,
    idle_timeout: Option<Duration>,
    identity: BackendIdentity,
    packs: BTreeSet<String>,
    stats: Arc<Stats>,
    stopping: AtomicBool,
    stop: Arc<Notify>,
}

enum Transport {
    Unix,
    Http { host: String, token_hash: [u8; 32] },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecideBody {
    state: serde_json::Value,
    questions: BTreeMap<String, Question>,
    #[serde(default)]
    controls: Option<BTreeMap<String, ConfidenceControls>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackBody {
    state: serde_json::Value,
    #[serde(default)]
    controls: Option<BTreeMap<String, ConfidenceControls>>,
}

fn json_reply(status: StatusCode, value: serde_json::Value) -> Reply {
    response(status, serde_json::to_vec(&value).unwrap_or_default())
}

fn health(shared: &Shared) -> Reply {
    let stats = &shared.stats;
    let ready = !shared.stopping.load(Ordering::SeqCst);
    let mut body = serde_json::json!({
        "ready": ready,
        "model_loaded": stats.loaded.load(Ordering::SeqCst),
        "model_identity_sha256": shared.identity.model_identity_sha256,
        "device": shared.identity.device,
        "quantization": shared.identity.precision,
        "calibrated": shared.identity.calibration_fit_sha256.is_some(),
        "calibration_fit_sha256": shared.identity.calibration_fit_sha256,
        "quality_accepted": shared.identity.quality_accepted(),
        "loaded_packs": shared.packs,
        "idle_timeout_secs": shared.idle_timeout.map(|t| t.as_secs_f64()).unwrap_or(0.0),
        "queue": {
            "capacity": shared.queue_depth,
            "available": shared.slots.available_permits(),
            "queued": stats.queued.load(Ordering::SeqCst),
            "in_flight": stats.in_flight.load(Ordering::SeqCst),
            "completed": stats.completed.load(Ordering::SeqCst),
            "failed": stats.failed.load(Ordering::SeqCst),
            "rejected_full": stats.rejected_full.load(Ordering::SeqCst),
        },
        "backend": {
            "loads": stats.loads.load(Ordering::SeqCst),
            "unloads": stats.unloads.load(Ordering::SeqCst),
        },
    });
    if let Some(digest) = shared.identity.acceptance_sha256() {
        body["acceptance_sha256"] = digest.into();
    }
    json_reply(
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        body,
    )
}

/// The worker has exited (for example, the backend panicked). Drain and exit so the
/// single-instance lock is released instead of reporting ready with no worker.
fn worker_gone(shared: &Shared) -> Reply {
    shared.stopping.store(true, Ordering::SeqCst);
    shared.stop.notify_one();
    failure(StatusCode::SERVICE_UNAVAILABLE, "unavailable")
}

fn json_content(request: &Request<impl Body>) -> bool {
    !request.headers().contains_key(header::CONTENT_ENCODING)
        && single_header(request.headers(), "content-type").map(|value| {
            value
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .eq_ignore_ascii_case("application/json")
        }) == Some(true)
}

async fn handle<B>(request: Request<B>, shared: Arc<Shared>, transport: Arc<Transport>) -> Reply
where
    B: Body<Data = Bytes> + Unpin,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    match transport.as_ref() {
        Transport::Http { host, token_hash } => {
            if let Err(status) = check_access(request.headers(), host, token_hash) {
                return failure(status, "access_denied");
            }
        }
        Transport::Unix => {
            if request.headers().contains_key(header::ORIGIN)
                || request.headers().contains_key("sec-fetch-site")
            {
                return failure(StatusCode::FORBIDDEN, "access_denied");
            }
        }
    }
    if request.uri().authority().is_some() {
        return failure(StatusCode::BAD_REQUEST, "invalid_uri");
    }
    let path = request
        .uri()
        .path_and_query()
        .map(|p| p.as_str().to_owned())
        .unwrap_or_default();
    let pack_id = path.strip_prefix("/v1/pack/").map(str::to_owned);
    let known =
        matches!(path.as_str(), "/health" | "/v1/decide" | "/v1/shutdown") || pack_id.is_some();
    if !known {
        return failure(StatusCode::NOT_FOUND, "not_found");
    }
    if path == "/health" {
        if request.method() != Method::GET {
            return failure(StatusCode::METHOD_NOT_ALLOWED, "method_not_allowed");
        }
        return health(&shared);
    }
    if request.method() != Method::POST {
        return failure(StatusCode::METHOD_NOT_ALLOWED, "method_not_allowed");
    }
    if path == "/v1/shutdown" {
        // Only the peer-verified private socket can stop the daemon.
        if !matches!(transport.as_ref(), Transport::Unix) {
            return failure(StatusCode::NOT_FOUND, "not_found");
        }
        shared.stopping.store(true, Ordering::SeqCst);
        shared.stop.notify_one();
        return json_reply(StatusCode::OK, serde_json::json!({"stopping": true}));
    }
    if let Some(id) = &pack_id {
        if !shared.packs.contains(id) {
            return failure(StatusCode::NOT_FOUND, "unknown_pack");
        }
    }
    if !json_content(&request) {
        return failure(StatusCode::UNSUPPORTED_MEDIA_TYPE, "json_required");
    }
    if shared.stopping.load(Ordering::SeqCst) {
        return failure(StatusCode::SERVICE_UNAVAILABLE, "stopping");
    }
    let permit = match shared.slots.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            shared.stats.rejected_full.fetch_add(1, Ordering::SeqCst);
            return failure(StatusCode::SERVICE_UNAVAILABLE, "queue_full");
        }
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
    let Ok(text) = std::str::from_utf8(&body) else {
        return failure(StatusCode::BAD_REQUEST, "invalid_input");
    };
    let work = match pack_id {
        Some(pack_id) => match tack_core::parse_json::<PackBody>(text) {
            Ok(body) => Work::Pack {
                pack_id,
                state: body.state,
                controls: body.controls,
            },
            Err(_) => return failure(StatusCode::BAD_REQUEST, "invalid_input"),
        },
        None => match tack_core::parse_json::<DecideBody>(text) {
            Ok(body) => {
                let request = tack_core::Request {
                    version: 1,
                    state: body.state,
                    questions: body.questions,
                };
                if request.validate().is_err() {
                    return failure(StatusCode::BAD_REQUEST, "invalid_input");
                }
                Work::Decide {
                    request,
                    controls: body.controls,
                }
            }
            Err(_) => return failure(StatusCode::BAD_REQUEST, "invalid_input"),
        },
    };
    let (reply, result) = oneshot::channel();
    shared.stats.queued.fetch_add(1, Ordering::SeqCst);
    if shared
        .jobs
        .try_send(Job {
            work,
            reply,
            permit,
        })
        .is_err()
    {
        // Permits bound the channel, so a send fails only when the worker is gone.
        shared.stats.queued.fetch_sub(1, Ordering::SeqCst);
        return worker_gone(&shared);
    }
    match result.await {
        Ok(Ok(body)) => response(StatusCode::OK, body),
        Ok(Err(detail)) => json_reply(
            StatusCode::UNPROCESSABLE_ENTITY,
            serde_json::json!({"error": "decision_failed", "detail": detail}),
        ),
        Err(_) => worker_gone(&shared),
    }
}

enum Prepared<'a> {
    Decide(PreparedDecide),
    Pack(PreparedPack<'a>),
}

/// Look up the pack and validate the input and controls. Needs no model weights.
fn prepare_job<'a>(
    backend: &dyn DecisionBackend,
    packs: &'a PackRegistry,
    work: Work,
) -> Result<Prepared<'a>, String> {
    match work {
        Work::Decide { request, controls } => prepare_decide(backend, request, controls)
            .map(Prepared::Decide)
            .map_err(|e| e.0),
        Work::Pack {
            pack_id,
            state,
            controls,
        } => {
            let pack = packs
                .get(&pack_id)
                .ok_or_else(|| "unknown decision pack".to_owned())?;
            prepare_pack(backend, pack, state, controls.as_ref())
                .map(Prepared::Pack)
                .map_err(|e| e.0)
        }
    }
}

/// Rewrite a serialized Tack v1.0 outcome into the OIPS v1.0.0-draft shape in place.
fn to_oips_v1(value: &mut serde_json::Value) {
    let Some(outcome) = value.as_object_mut() else {
        return;
    };
    if let Some(decisions) = outcome
        .get_mut("decisions")
        .and_then(serde_json::Value::as_object_mut)
    {
        for decision in decisions.values_mut() {
            let Some(decision) = decision.as_object_mut() else {
                continue;
            };
            let Some(nested) = decision
                .get("status")
                .and_then(serde_json::Value::as_object)
            else {
                continue;
            };
            let detail = match nested.get("status").and_then(serde_json::Value::as_str) {
                Some("selected") => "label",
                Some("uncertain") => "reason",
                _ => continue,
            };
            let Some(field) = nested.get(detail).cloned() else {
                continue;
            };
            let status = nested["status"].clone();
            decision.insert("status".to_owned(), status);
            decision.insert(detail.to_owned(), field);
        }
    }
    if let Some(signals) = outcome.get("bowline_signals").cloned() {
        outcome.insert("signals".to_owned(), signals);
        if let Some(question) = outcome.get("bowline_signal_question_id").cloned() {
            outcome.insert("signal_question_id".to_owned(), question);
        }
    }
}

fn encode_outcome(outcome: &impl serde::Serialize, oips_v1: bool) -> Result<Vec<u8>, String> {
    let encoded = if oips_v1 {
        serde_json::to_value(outcome).and_then(|mut value| {
            to_oips_v1(&mut value);
            serde_json::to_vec(&value)
        })
    } else {
        serde_json::to_vec(outcome)
    };
    encoded.map_err(|_| "cannot encode decision".to_owned())
}

fn execute_job(
    backend: &mut dyn DecisionBackend,
    prepared: Prepared<'_>,
    oips_v1: bool,
) -> Result<Vec<u8>, String> {
    match prepared {
        Prepared::Decide(prepared) => {
            encode_outcome(&prepared.run(backend).map_err(|e| e.0)?, oips_v1)
        }
        Prepared::Pack(prepared) => {
            encode_outcome(&prepared.run(backend).map_err(|e| e.0)?, oips_v1)
        }
    }
}

/// Validate first, then load weights only for a request that can run.
fn run_job(
    backend: &mut dyn DecisionBackend,
    packs: &PackRegistry,
    stats: &Stats,
    work: Work,
    oips_v1: bool,
) -> Result<Vec<u8>, String> {
    let prepared = prepare_job(&*backend, packs, work)?;
    if !backend.is_loaded() {
        backend
            .load()
            .map_err(|error| format!("cannot load model: {error}"))?;
        stats.loads.fetch_add(1, Ordering::SeqCst);
    }
    execute_job(backend, prepared, oips_v1)
}

type Ready = Result<(BackendIdentity, BTreeSet<String>), String>;

fn worker(
    factory: BackendFactory,
    packs: Vec<DecisionPackV1>,
    idle_timeout: Option<Duration>,
    oips_v1: bool,
    jobs: std_mpsc::Receiver<Job>,
    stats: Arc<Stats>,
    ready: std_mpsc::SyncSender<Ready>,
) {
    let mut backend = match factory() {
        Ok(backend) => backend,
        Err(error) => {
            let _ = ready.send(Err(format!("cannot create backend: {error}")));
            return;
        }
    };
    let registry = match PackRegistry::bind_all(packs, backend.identity()) {
        Ok(registry) => registry,
        Err(error) => {
            let _ = ready.send(Err(error.0));
            return;
        }
    };
    if let Err(error) = backend.load() {
        let _ = ready.send(Err(format!("cannot load model: {error}")));
        return;
    }
    stats.loads.fetch_add(1, Ordering::SeqCst);
    stats.loaded.store(true, Ordering::SeqCst);
    let ids = registry.ids().into_iter().collect();
    if ready.send(Ok((backend.identity().clone(), ids))).is_err() {
        return;
    }
    loop {
        let next = match idle_timeout {
            Some(timeout) if backend.is_loaded() => jobs.recv_timeout(timeout),
            _ => jobs
                .recv()
                .map_err(|_| std_mpsc::RecvTimeoutError::Disconnected),
        };
        let job = match next {
            Ok(job) => job,
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                backend.unload();
                stats.unloads.fetch_add(1, Ordering::SeqCst);
                stats.loaded.store(false, Ordering::SeqCst);
                continue;
            }
            Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
        };
        stats.queued.fetch_sub(1, Ordering::SeqCst);
        let Job {
            work,
            reply,
            permit,
        } = job;
        if reply.is_closed() {
            continue;
        }
        stats.in_flight.fetch_add(1, Ordering::SeqCst);
        let result = run_job(backend.as_mut(), &registry, &stats, work, oips_v1);
        stats.loaded.store(backend.is_loaded(), Ordering::SeqCst);
        stats.in_flight.fetch_sub(1, Ordering::SeqCst);
        let counter = if result.is_ok() {
            &stats.completed
        } else {
            &stats.failed
        };
        counter.fetch_add(1, Ordering::SeqCst);
        drop(permit);
        let _ = reply.send(result);
    }
    backend.unload();
    stats.loaded.store(false, Ordering::SeqCst);
}

/// Owns the socket path and the single-instance lock. Removes the socket on drop.
struct SocketGuard {
    path: PathBuf,
    _lock: File,
}

impl Drop for SocketGuard {
    fn drop(&mut self) {
        if std::fs::symlink_metadata(&self.path).is_ok_and(|meta| meta.file_type().is_socket()) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// An existing socket directory is adopted only as-is: a real directory (not a symlink)
/// owned by `euid` with mode exactly `0700`. Its permissions are never changed.
fn check_private_dir(dir: &Path, meta: &std::fs::Metadata, euid: u32) -> Result<(), DaemonError> {
    if !meta.file_type().is_dir() {
        return Err(format!(
            "socket directory {} must be a real directory, not a symlink",
            dir.display()
        )
        .into());
    }
    if meta.uid() != euid {
        return Err(format!(
            "socket directory {} must be owned by the current effective user",
            dir.display()
        )
        .into());
    }
    if meta.mode() & 0o777 != 0o700 {
        return Err(format!(
            "socket directory {} must have mode 0700 (found {:04o}); tackd never changes it",
            dir.display(),
            meta.mode() & 0o777
        )
        .into());
    }
    Ok(())
}

/// Create (mode `0700`) or adopt the private socket directory, take the single-instance lock,
/// and bind. Returns the listener, its guard, and the daemon's effective UID.
fn bind_private_socket(
    path: &Path,
) -> Result<(std::os::unix::net::UnixListener, SocketGuard, u32), DaemonError> {
    let euid = crate::peer::effective_uid();
    let dir = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .ok_or("socket path needs a parent directory")?;
    let lock_path = crate::client::lock_path(path).ok_or("socket path needs a file name")?;
    match std::fs::symlink_metadata(dir) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
        }
        Err(error) => return Err(error.into()),
    }
    check_private_dir(dir, &std::fs::symlink_metadata(dir)?, euid)?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(&lock_path)?;
    let lock_meta = std::fs::symlink_metadata(&lock_path)?;
    let opened = lock.metadata()?;
    if !lock_meta.file_type().is_file()
        || lock_meta.uid() != euid
        || (opened.dev(), opened.ino()) != (lock_meta.dev(), lock_meta.ino())
    {
        return Err("socket lock file must be a regular file owned by the current user".into());
    }
    // Re-check after the open in case the directory was swapped meanwhile.
    check_private_dir(dir, &std::fs::symlink_metadata(dir)?, euid)?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            return Err(format!("another tackd already owns {}", path.display()).into())
        }
        Err(TryLockError::Error(error)) => return Err(error.into()),
    }
    match std::fs::symlink_metadata(path) {
        Ok(existing) if existing.file_type().is_socket() => std::fs::remove_file(path)?,
        Ok(_) => return Err("socket path exists and is not a socket".into()),
        Err(_) => {}
    }
    let listener = std::os::unix::net::UnixListener::bind(path)?;
    let guard = SocketGuard {
        path: path.to_owned(),
        _lock: lock,
    };
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    listener.set_nonblocking(true)?;
    Ok((listener, guard, euid))
}

fn spawn_connection<S>(
    tasks: &mut tokio::task::JoinSet<()>,
    stream: S,
    permit: OwnedSemaphorePermit,
    shared: Arc<Shared>,
    transport: Arc<Transport>,
) where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    tasks.spawn(async move {
        let _permit = permit;
        let service = service_fn(move |request| {
            let shared = shared.clone();
            let transport = transport.clone();
            async move { Ok::<_, std::convert::Infallible>(handle(request, shared, transport).await) }
        });
        let mut http = http1::Builder::new();
        http.keep_alive(false)
            .max_buf_size(16_384)
            .timer(TokioTimer::new())
            .header_read_timeout(IO_TIMEOUT);
        let _ = tokio::time::timeout(
            CONNECTION_TIMEOUT,
            http.serve_connection(TokioIo::new(stream), service),
        )
        .await;
    });
}

async fn shutdown_signal(stop: Arc<Notify>, signals: bool) {
    if !signals {
        return stop.notified().await;
    }
    let mut terminate =
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(terminate) => terminate,
            Err(_) => return stop.notified().await,
        };
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = terminate.recv() => {}
        _ = stop.notified() => {}
    }
}

async fn serve(
    unix: std::os::unix::net::UnixListener,
    tcp: Option<(std::net::TcpListener, [u8; 32])>,
    uid: u32,
    shared: Arc<Shared>,
    signals: bool,
) -> Result<(), DaemonError> {
    let unix = tokio::net::UnixListener::from_std(unix)?;
    let (tcp, http_transport) = match tcp {
        Some((listener, token_hash)) => {
            let host = listener.local_addr()?.to_string();
            (
                Some(tokio::net::TcpListener::from_std(listener)?),
                Some(Arc::new(Transport::Http { host, token_hash })),
            )
        }
        None => (None, None),
    };
    let unix_transport = Arc::new(Transport::Unix);
    // Separate pools: unauthenticated HTTP connections cannot starve the private socket.
    let unix_connections = Arc::new(Semaphore::new(MAX_UNIX_CONNECTIONS));
    let http_connections = Arc::new(Semaphore::new(MAX_HTTP_CONNECTIONS));
    let mut tasks = tokio::task::JoinSet::new();
    let shutdown = shutdown_signal(shared.stop.clone(), signals);
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            _ = &mut shutdown => break,
            accepted = unix.accept() => {
                let Ok((stream, _)) = accepted else { continue };
                // The socket mode already restricts access; the peer check is a second gate.
                if !stream.peer_cred().is_ok_and(|cred| cred.uid() == uid) { continue; }
                let Ok(permit) = unix_connections.clone().try_acquire_owned() else { continue };
                spawn_connection(&mut tasks, stream, permit, shared.clone(), unix_transport.clone());
            }
            accepted = async { tcp.as_ref().expect("guarded").accept().await }, if tcp.is_some() => {
                let Ok((stream, _)) = accepted else { continue };
                let Ok(permit) = http_connections.clone().try_acquire_owned() else { continue };
                let transport = http_transport.clone().expect("set with tcp");
                spawn_connection(&mut tasks, stream, permit, shared.clone(), transport);
            }
            _ = tasks.join_next(), if !tasks.is_empty() => {}
        }
    }
    shared.stopping.store(true, Ordering::SeqCst);
    drop(unix);
    drop(tcp);
    // Stop accepting, finish admitted requests, then close the worker queue.
    while tasks.join_next().await.is_some() {}
    Ok(())
}

/// Everything bound and loaded, ready to accept connections.
struct Started {
    unix: std::os::unix::net::UnixListener,
    tcp: Option<(std::net::TcpListener, [u8; 32])>,
    uid: u32,
    guard: SocketGuard,
    shared: Arc<Shared>,
    worker: std::thread::JoinHandle<()>,
    http_address: Option<std::net::SocketAddr>,
}

fn start(
    config: DaemonConfig,
    factory: BackendFactory,
    packs: Vec<DecisionPackV1>,
    stop: Arc<Notify>,
) -> Result<Started, DaemonError> {
    config.validate()?;
    // Bind both transports and take the lock before any tensor loading.
    let (unix, guard, uid) = bind_private_socket(&config.socket_path)?;
    let tcp = match &config.http {
        Some(http) => {
            let listener = std::net::TcpListener::bind(http.address())?;
            listener.set_nonblocking(true)?;
            Some((listener, http.token_hash()))
        }
        None => None,
    };
    let http_address = tcp
        .as_ref()
        .map(|(listener, _)| listener.local_addr())
        .transpose()?;
    let (jobs, queue) = std_mpsc::sync_channel(config.queue_depth);
    let (ready, started) = std_mpsc::sync_channel(1);
    let stats = Arc::new(Stats::default());
    let worker_stats = stats.clone();
    let idle_timeout = config.idle_timeout;
    let oips_v1 = config.oips_v1;
    let worker = std::thread::Builder::new()
        .name("tackd-worker".into())
        .spawn(move || {
            worker(
                factory,
                packs,
                idle_timeout,
                oips_v1,
                queue,
                worker_stats,
                ready,
            )
        })?;
    let (identity, ids) = match started.recv() {
        Ok(Ok(ready)) => ready,
        Ok(Err(error)) => {
            let _ = worker.join();
            return Err(error.into());
        }
        Err(_) => {
            let _ = worker.join();
            return Err("tackd worker stopped during startup".into());
        }
    };
    let shared = Arc::new(Shared {
        jobs,
        slots: Arc::new(Semaphore::new(config.queue_depth)),
        queue_depth: config.queue_depth,
        idle_timeout,
        identity,
        packs: ids,
        stats,
        stopping: AtomicBool::new(false),
        stop,
    });
    Ok(Started {
        unix,
        tcp,
        uid,
        guard,
        shared,
        worker,
        http_address,
    })
}

fn serve_started(started: Started, signals: bool) -> Result<(), DaemonError> {
    let Started {
        unix,
        tcp,
        uid,
        guard,
        shared,
        worker,
        http_address: _,
    } = started;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(serve(unix, tcp, uid, shared, signals));
    drop(runtime);
    let joined = worker.join();
    drop(guard);
    result?;
    joined.map_err(|_| "tackd worker failed")?;
    Ok(())
}

/// Run `tackd` in the foreground until SIGINT, SIGTERM, or `POST /v1/shutdown`.
pub fn run(
    config: DaemonConfig,
    factory: BackendFactory,
    packs: Vec<DecisionPackV1>,
) -> Result<(), DaemonError> {
    let socket = config.socket_path.clone();
    let started = start(config, factory, packs, Arc::new(Notify::new()))?;
    match started.shared.identity.acceptance_sha256() {
        Some(digest) => eprintln!(
            "tackd: ready at {}; release acceptance {digest} verified",
            socket.display()
        ),
        _ => eprintln!(
            "tackd: ready at {}; quality acceptance remains pending",
            socket.display()
        ),
    }
    serve_started(started, true)
}

/// Handle to an in-process daemon started by [`spawn`]. Dropping it stops the daemon.
pub struct DaemonHandle {
    socket_path: PathBuf,
    http_address: Option<std::net::SocketAddr>,
    stop: Arc<Notify>,
    thread: Option<std::thread::JoinHandle<Result<(), DaemonError>>>,
}

impl DaemonHandle {
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Bound loopback HTTP address, when the HTTP transport is enabled.
    pub fn http_address(&self) -> Option<std::net::SocketAddr> {
        self.http_address
    }

    /// Request a graceful drain. Admitted requests still complete.
    pub fn stop(&self) {
        self.stop.notify_one();
    }

    /// Wait for the daemon to exit (after [`DaemonHandle::stop`] or `POST /v1/shutdown`).
    pub fn join(mut self) -> Result<(), DaemonError> {
        match self.thread.take() {
            Some(thread) => thread.join().map_err(|_| "tackd thread panicked")?,
            None => Ok(()),
        }
    }
}

impl Drop for DaemonHandle {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.stop.notify_one();
            let _ = thread.join();
        }
    }
}

/// Start `tackd` on a background thread without signal handlers. Returns once the
/// socket is bound, packs are bound, and the backend is loaded.
pub fn spawn(
    config: DaemonConfig,
    factory: BackendFactory,
    packs: Vec<DecisionPackV1>,
) -> Result<DaemonHandle, DaemonError> {
    let socket_path = config.socket_path.clone();
    let stop = Arc::new(Notify::new());
    let thread_stop = stop.clone();
    let (ready, started) =
        std_mpsc::sync_channel::<Result<Option<std::net::SocketAddr>, String>>(1);
    let thread = std::thread::Builder::new()
        .name("tackd".into())
        .spawn(move || match start(config, factory, packs, thread_stop) {
            Ok(started) => {
                let _ = ready.send(Ok(started.http_address));
                serve_started(started, false)
            }
            Err(error) => {
                let _ = ready.send(Err(error.to_string()));
                Err(error)
            }
        })?;
    match started.recv() {
        Ok(Ok(http_address)) => Ok(DaemonHandle {
            socket_path,
            http_address,
            stop,
            thread: Some(thread),
        }),
        Ok(Err(error)) => {
            let _ = thread.join();
            Err(error.into())
        }
        Err(_) => {
            let _ = thread.join();
            Err("tackd stopped during startup".into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack_runner::{DecideOutcome, PackOutcome};
    use serde_json::json;
    use tack_core::{BowlineSignal, DecisionResult, DecisionStatus, UncertainReason};

    fn decision(status: DecisionStatus) -> DecisionResult {
        DecisionResult {
            status,
            probabilities: BTreeMap::from([("a".to_owned(), 0.75), ("b".to_owned(), 0.25)]),
            top_probability: 0.75,
            margin: 0.5,
            expected_score: None,
        }
    }

    fn decisions() -> BTreeMap<String, DecisionResult> {
        BTreeMap::from([
            (
                "cause".to_owned(),
                decision(DecisionStatus::Selected { label: "a".into() }),
            ),
            (
                "risk".to_owned(),
                decision(DecisionStatus::Uncertain {
                    reason: UncertainReason::BelowMargin,
                }),
            ),
        ])
    }

    fn pack_outcome() -> PackOutcome {
        PackOutcome {
            pack_id: "triage".into(),
            pack_sha256: "00".repeat(32),
            calibrated: true,
            model_identity_sha256: "11".repeat(32),
            controls: BTreeMap::from([
                ("cause".to_owned(), ConfidenceControls::default()),
                ("risk".to_owned(), ConfidenceControls::default()),
            ]),
            decisions: decisions(),
            bowline_signals: Some(vec![BowlineSignal::TestFailed]),
            bowline_signal_question_id: Some("cause".into()),
        }
    }

    fn encoded(outcome: &impl serde::Serialize, oips_v1: bool) -> serde_json::Value {
        serde_json::from_slice(&encode_outcome(outcome, oips_v1).unwrap()).unwrap()
    }

    #[test]
    fn default_encoding_is_unchanged() {
        let outcome = pack_outcome();
        let bytes = encode_outcome(&outcome, false).unwrap();
        assert_eq!(bytes, serde_json::to_vec(&outcome).unwrap());
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            value["decisions"]["cause"]["status"],
            json!({"status": "selected", "label": "a"})
        );
        assert_eq!(
            value["decisions"]["risk"]["status"],
            json!({"status": "uncertain", "reason": "below_margin"})
        );
        assert!(value["decisions"]["cause"].get("label").is_none());
        assert!(value["decisions"]["risk"].get("reason").is_none());
        assert_eq!(value["bowline_signals"], json!(["test-failed"]));
        assert_eq!(value["bowline_signal_question_id"], json!("cause"));
        assert!(value.get("signals").is_none());
        assert!(value.get("signal_question_id").is_none());
    }

    #[test]
    fn oips_v1_flattens_selected_status() {
        let value = encoded(&pack_outcome(), true);
        let cause = &value["decisions"]["cause"];
        assert_eq!(cause["status"], json!("selected"));
        assert_eq!(cause["label"], json!("a"));
        assert!(cause.get("reason").is_none());
        assert_eq!(cause["top_probability"], json!(0.75));
    }

    #[test]
    fn oips_v1_flattens_uncertain_status() {
        let value = encoded(&pack_outcome(), true);
        let risk = &value["decisions"]["risk"];
        assert_eq!(risk["status"], json!("uncertain"));
        assert_eq!(risk["reason"], json!("below_margin"));
        assert!(risk.get("label").is_none());
    }

    #[test]
    fn oips_v1_emits_neutral_signals() {
        let value = encoded(&pack_outcome(), true);
        assert_eq!(value["signals"], json!(["test-failed"]));
        assert_eq!(value["signal_question_id"], json!("cause"));
        assert_eq!(value["bowline_signals"], json!(["test-failed"]));
        assert_eq!(value["bowline_signal_question_id"], json!("cause"));
    }

    #[test]
    fn oips_v1_omits_signals_without_bowline_signals() {
        let mut outcome = pack_outcome();
        outcome.bowline_signals = None;
        outcome.bowline_signal_question_id = None;
        let value = encoded(&outcome, true);
        assert!(value.get("signals").is_none());
        assert!(value.get("signal_question_id").is_none());
        assert_eq!(value["decisions"]["cause"]["status"], json!("selected"));
    }

    #[test]
    fn oips_v1_flattens_decide_outcome() {
        let outcome = DecideOutcome {
            calibrated: true,
            model_identity_sha256: "11".repeat(32),
            controls: BTreeMap::new(),
            decisions: decisions(),
        };
        let value = encoded(&outcome, true);
        assert_eq!(value["decisions"]["cause"]["status"], json!("selected"));
        assert_eq!(value["decisions"]["cause"]["label"], json!("a"));
        assert_eq!(value["decisions"]["risk"]["status"], json!("uncertain"));
        assert_eq!(value["decisions"]["risk"]["reason"], json!("below_margin"));
        assert!(value.get("signals").is_none());
    }

    #[test]
    fn oips_v1_defaults_off() {
        assert!(!DaemonConfig::new("/tmp/tackd.sock").oips_v1);
    }
}
