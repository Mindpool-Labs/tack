//! Closed wire schemas for advisory packs. Only the validated state reaches inference.
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{require, DecisionPackV1, ValidationError};

const COMPACTION: &str = "compaction-advisory-v1";
const INTERRUPT: &str = "interrupt-triage-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackAuthority {
    ObserveOnly,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompactionInput {
    context_fill_ppm: u32,
    turns_since_last_compaction: u32,
    recent_error_count: u32,
    recent_tool_turns: u32,
    stage_code: StageCode,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum StageCode {
    Capable,
    Efficient,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct InterruptInput {
    event_source_code: EventSourceCode,
    exit_class_code: ExitClassCode,
    consecutive_failures: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    browser_guard_reason_code: Option<BrowserGuardReasonCode>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum EventSourceCode {
    ToolCmd,
    BrowserGuard,
    BudgetMonitor,
    LeaseTimer,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ExitClassCode {
    Ok,
    NonzeroExit,
    Timeout,
    Oom,
    Blocked,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum BrowserGuardReasonCode {
    OriginNotAllowed,
    MethodNotAllowed,
    NavigationBlocked,
    DownloadBlocked,
    FormSubmitRequiresApproval,
    MutationRequiresApproval,
    CredentialBoundaryBlocked,
    DomInjectionSuspected,
    BudgetExhausted,
    GrantExpired,
    GrantRevoked,
    TakeoverActive,
    InputAmbiguous,
    InvalidSignature,
    InvalidGrant,
    InvalidApproval,
    DeadlineExpired,
    Replay,
    InvalidLedger,
    LedgerFull,
    BackgroundRequestDenied,
    UninspectableRequestBody,
    ReadOnly,
    ActionDenied,
    StaleElement,
    InvalidRequest,
}

// Serde also accepts positional structs and externally tagged unit variants.
// Require the exact object and string forms, with absent optional fields omitted.
fn decode<T: serde::de::DeserializeOwned + Serialize>(state: &Value) -> Result<T, ValidationError> {
    let invalid = || ValidationError("invalid advisory state".into());
    let input: T = T::deserialize(state).map_err(|_| invalid())?;
    if serde_json::to_value(&input).map_err(|_| invalid())? != *state {
        return Err(invalid());
    }
    Ok(input)
}

impl DecisionPackV1 {
    pub(crate) fn validate_advisory_state(&self, state: &Value) -> Result<(), ValidationError> {
        match self.pack_id.as_str() {
            COMPACTION => require(
                decode::<CompactionInput>(state)?.context_fill_ppm <= 1_000_000,
                "context_fill_ppm exceeds 1000000",
            ),
            INTERRUPT => decode::<InterruptInput>(state).map(|_| ()),
            _ => Ok(()),
        }
    }

    pub(crate) fn validate_advisory_manifest(&self) -> Result<(), ValidationError> {
        // Pin the entire question, label order, controls and authority independently
        // of the digest supplied by the manifest author.
        let expected = match self.pack_id.as_str() {
            COMPACTION => "aa9673531254a58bb5e5f7d064ebffaa8e03aa337bfca10a45a34b80e2bd0b52",
            INTERRUPT => "53751f8a3d50a5090c60ff6d1070caa785b39cd9e0c170795a08ff0df6e762f2",
            _ => {
                return require(
                    self.authority.is_none() && self.manifest_sha256.is_none(),
                    "unknown advisory pack",
                )
            }
        };
        require(
            self.authority == Some(PackAuthority::ObserveOnly)
                && self.bowline_signal_map.is_none()
                && self.manifest_sha256.as_deref() == Some(expected)
                && self.manifest_digest()? == expected,
            "invalid observe-only advisory manifest",
        )
    }
}
