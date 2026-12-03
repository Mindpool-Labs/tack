//! Developer surfaces for Tack: Decision Pack runner, the shared `tackd` daemon,
//! and thin local clients. No surface grants dispatch, billing, or promotion authority.

pub mod client;
pub mod pack_runner;
pub mod peer;

#[cfg(feature = "server")]
pub mod daemon;
#[cfg(feature = "server")]
pub mod server;
