//! Operator-supplied release acceptance. A release manifest and a confidence fit never
//! claim accepted quality themselves. Quality acceptance exists only while a separate
//! `tack-release-acceptance-v1` artifact verifies against the exact loaded release and
//! the exact confidence fit bytes.
//!
//! The artifact is bound by SHA-256 digests; it carries no signature. The binding proves
//! which release, weights, and fit the acceptance names. It does not prove who wrote the
//! artifact, so the operator must obtain it from a source they trust.
use super::{digest, error, read_regular_file, RegularFileError, ReleaseIdentity};
use serde::{Deserialize, Serialize};
use std::path::Path;
use tack_core::ValidationError;

pub const RELEASE_ACCEPTANCE_FORMAT: &str = "tack-release-acceptance-v1";
pub const MAX_RELEASE_ACCEPTANCE_BYTES: usize = 1_048_576;

pub const MIN_TRACK_A_TEST_CASES: usize = 100;
pub const MIN_TRACK_A_SELECTIVE_ACCURACY: f64 = 0.95;
pub const MIN_TRACK_A_COVERAGE: f64 = 0.80;
pub const MIN_TRACK_A_OPTION_ORDER_AGREEMENT: f64 = 0.98;
pub const MAX_TRACK_A_OPTION_ORDER_MEAN_TV: f64 = 0.02;

/// Summary of the frozen Track A gates on the reserved test split.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrackASummary {
    pub point_estimate_pilot_passed: bool,
    pub test_cases: usize,
    pub min_group_selective_accuracy: f64,
    pub min_group_coverage: f64,
    pub min_option_order_agreement: f64,
    pub max_option_order_mean_tv: f64,
    pub critical_error_false_confident: usize,
}

impl TrackASummary {
    pub fn validate(&self) -> Result<(), ValidationError> {
        if !self.point_estimate_pilot_passed {
            return Err(error(
                "release acceptance needs a passed point-estimate pilot",
            ));
        }
        if self.test_cases < MIN_TRACK_A_TEST_CASES {
            return Err(error("release acceptance needs at least 100 test cases"));
        }
        // Range checks are written so that NaN fails every gate.
        if !(MIN_TRACK_A_SELECTIVE_ACCURACY..=1.0).contains(&self.min_group_selective_accuracy) {
            return Err(error(
                "release acceptance min_group_selective_accuracy must be in [0.95, 1]",
            ));
        }
        if !(MIN_TRACK_A_COVERAGE..=1.0).contains(&self.min_group_coverage) {
            return Err(error(
                "release acceptance min_group_coverage must be in [0.80, 1]",
            ));
        }
        if !(MIN_TRACK_A_OPTION_ORDER_AGREEMENT..=1.0).contains(&self.min_option_order_agreement) {
            return Err(error(
                "release acceptance min_option_order_agreement must be in [0.98, 1]",
            ));
        }
        if !(0.0..=MAX_TRACK_A_OPTION_ORDER_MEAN_TV).contains(&self.max_option_order_mean_tv) {
            return Err(error(
                "release acceptance max_option_order_mean_tv must be in [0, 0.02]",
            ));
        }
        if self.critical_error_false_confident != 0 {
            return Err(error(
                "release acceptance allows no false-confident critical error",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseAcceptanceV1 {
    pub format: String,
    /// SHA-256 of the exact `release.json` bytes.
    pub release_manifest_sha256: String,
    /// The release weight identity that calibration binds.
    pub weights_sha256: String,
    /// SHA-256 of the exact confidence fit file bytes.
    pub fit_sha256: String,
    pub test_cases_sha256: String,
    pub heldout_report_sha256: String,
    pub track_a_gates_sha256: String,
    pub track_a_summary: TrackASummary,
}

/// What a release acceptance must name: the loaded release, the weight identity of the
/// loaded confidence fit, and the SHA-256 of the exact confidence fit file bytes.
#[derive(Debug, Clone, Copy)]
pub struct AcceptanceBinding<'a> {
    pub release: &'a ReleaseIdentity,
    pub fit_weights_sha256: &'a str,
    pub fit_sha256: &'a str,
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl ReleaseAcceptanceV1 {
    /// Check the format, every digest field, and every Track A threshold. This does not
    /// bind the artifact to a release; use [`ReleaseAcceptanceV1::verify`] for that.
    pub fn validate(&self) -> Result<(), ValidationError> {
        if self.format != RELEASE_ACCEPTANCE_FORMAT {
            return Err(error("unsupported release acceptance format"));
        }
        if ![
            &self.release_manifest_sha256,
            &self.weights_sha256,
            &self.fit_sha256,
            &self.test_cases_sha256,
            &self.heldout_report_sha256,
            &self.track_a_gates_sha256,
        ]
        .iter()
        .all(|value| is_sha256(value))
        {
            return Err(error("release acceptance needs lowercase SHA-256 digests"));
        }
        self.track_a_summary.validate()
    }

    /// Validate the artifact, then require that it names exactly `binding`.
    pub fn verify(&self, binding: &AcceptanceBinding<'_>) -> Result<(), ValidationError> {
        self.validate()?;
        if !is_sha256(binding.fit_sha256) {
            return Err(error("confidence fit digest must be a lowercase SHA-256"));
        }
        if self.release_manifest_sha256 != binding.release.release_manifest_sha256 {
            return Err(error(
                "release acceptance release_manifest_sha256 does not match the loaded release",
            ));
        }
        if self.weights_sha256 != binding.release.weights_sha256 {
            return Err(error(
                "release acceptance weights_sha256 does not match the loaded release",
            ));
        }
        if self.weights_sha256 != binding.fit_weights_sha256 {
            return Err(error(
                "release acceptance weights_sha256 does not match the confidence fit",
            ));
        }
        if self.fit_sha256 != binding.fit_sha256 {
            return Err(error(
                "release acceptance fit_sha256 does not match the confidence fit bytes",
            ));
        }
        Ok(())
    }
}

/// A release acceptance that verified against one binding. Only the loaders in this
/// module construct it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VerifiedAcceptance {
    acceptance: ReleaseAcceptanceV1,
    acceptance_sha256: String,
}

impl VerifiedAcceptance {
    pub fn acceptance(&self) -> &ReleaseAcceptanceV1 {
        &self.acceptance
    }

    /// SHA-256 of the exact acceptance artifact bytes.
    pub fn acceptance_sha256(&self) -> &str {
        &self.acceptance_sha256
    }

    /// Check again that this acceptance names `binding`.
    pub fn verify(&self, binding: &AcceptanceBinding<'_>) -> Result<(), ValidationError> {
        self.acceptance.verify(binding)
    }
}

/// Parse bounded acceptance bytes with duplicate-key rejection, then verify the
/// thresholds and the binding. Any failure returns an error and no acceptance.
pub fn parse_release_acceptance(
    bytes: &[u8],
    binding: &AcceptanceBinding<'_>,
) -> Result<VerifiedAcceptance, ValidationError> {
    if bytes.len() > MAX_RELEASE_ACCEPTANCE_BYTES {
        return Err(error("release acceptance exceeds 1 MiB"));
    }
    let text = std::str::from_utf8(bytes).map_err(|_| error("invalid release acceptance JSON"))?;
    let acceptance: ReleaseAcceptanceV1 =
        tack_core::parse_json(text).map_err(|_| error("invalid release acceptance JSON"))?;
    acceptance.verify(binding)?;
    Ok(VerifiedAcceptance {
        acceptance,
        acceptance_sha256: digest(bytes),
    })
}

/// Read a release acceptance file and verify it against `binding`. The path must be a
/// regular file, not a symlink or a FIFO, of at most 1 MiB.
pub fn load_release_acceptance(
    path: &Path,
    binding: &AcceptanceBinding<'_>,
) -> Result<VerifiedAcceptance, ValidationError> {
    let bytes = read_regular_file(path, MAX_RELEASE_ACCEPTANCE_BYTES).map_err(|kind| {
        error(match kind {
            RegularFileError::NotRegularFile => "release acceptance must be a regular file",
            RegularFileError::TooLarge => "release acceptance exceeds 1 MiB",
            RegularFileError::Read => "cannot read release acceptance",
        })
    })?;
    parse_release_acceptance(&bytes, binding)
}

/// Proof that a release acceptance verified against a loaded release and the exact
/// bytes of a feasible confidence fit. The field is private and the type has no public
/// constructor and no `Deserialize`: only `AcceptedFit::verified_proof` creates a value,
/// so code outside this crate cannot state accepted quality without that verification.
///
/// ```compile_fail
/// let _ = tack_runtime::VerifiedReleaseAcceptance {
///     acceptance_sha256: "0".repeat(64),
/// };
/// ```
///
/// ```compile_fail
/// let _: tack_runtime::VerifiedReleaseAcceptance =
///     serde_json::from_str(r#"{"acceptance_sha256":""}"#).unwrap();
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VerifiedReleaseAcceptance {
    acceptance_sha256: String,
}

impl VerifiedReleaseAcceptance {
    #[cfg(feature = "checkpoint")]
    pub(crate) fn from_verified(acceptance: &VerifiedAcceptance) -> Self {
        Self {
            acceptance_sha256: acceptance.acceptance_sha256.clone(),
        }
    }

    /// SHA-256 of the exact verified acceptance artifact bytes.
    pub fn acceptance_sha256(&self) -> &str {
        &self.acceptance_sha256
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn identity() -> ReleaseIdentity {
        ReleaseIdentity {
            format: crate::RELEASE_FORMAT,
            release_manifest_sha256: "1".repeat(64),
            quantization_format: "gguf-q8_0-v1".into(),
            weights_file_size: 1,
            weights_file_sha256: "2".repeat(64),
            source_weights_sha256: "3".repeat(64),
            weights_sha256: "4".repeat(64),
            training_manifest_sha256: None,
            merged_manifest_sha256: None,
            quality_accepted: false,
        }
    }

    pub(crate) fn document(release: &ReleaseIdentity, fit_sha256: &str) -> serde_json::Value {
        json!({
            "format": RELEASE_ACCEPTANCE_FORMAT,
            "release_manifest_sha256": release.release_manifest_sha256,
            "weights_sha256": release.weights_sha256,
            "fit_sha256": fit_sha256,
            "test_cases_sha256": "6".repeat(64),
            "heldout_report_sha256": "7".repeat(64),
            "track_a_gates_sha256": "8".repeat(64),
            "track_a_summary": {
                "point_estimate_pilot_passed": true,
                "test_cases": 100,
                "min_group_selective_accuracy": 0.95,
                "min_group_coverage": 0.80,
                "min_option_order_agreement": 0.98,
                "max_option_order_mean_tv": 0.02,
                "critical_error_false_confident": 0
            }
        })
    }

    fn fit_sha256() -> String {
        "5".repeat(64)
    }

    fn check(value: &serde_json::Value) -> Result<VerifiedAcceptance, ValidationError> {
        let release = identity();
        let fit = fit_sha256();
        parse_release_acceptance(
            value.to_string().as_bytes(),
            &AcceptanceBinding {
                release: &release,
                fit_weights_sha256: &release.weights_sha256,
                fit_sha256: &fit,
            },
        )
    }

    fn rejected(value: &serde_json::Value, expected: &str) {
        let message = check(value).unwrap_err().0;
        assert!(message.contains(expected), "{message}");
    }

    #[test]
    fn valid_acceptance_verifies_at_every_threshold_and_binds_its_own_bytes() {
        let value = document(&identity(), &fit_sha256());
        let verified = check(&value).unwrap();
        assert_eq!(
            verified.acceptance_sha256(),
            digest(value.to_string().as_bytes())
        );
        assert_eq!(verified.acceptance().track_a_summary.test_cases, 100);
        let mut best = value.clone();
        best["track_a_summary"]["min_group_selective_accuracy"] = json!(1);
        best["track_a_summary"]["min_group_coverage"] = json!(1.0);
        best["track_a_summary"]["min_option_order_agreement"] = json!(1.0);
        best["track_a_summary"]["max_option_order_mean_tv"] = json!(0);
        best["track_a_summary"]["test_cases"] = json!(50_000);
        assert_ne!(
            check(&best).unwrap().acceptance_sha256(),
            verified.acceptance_sha256()
        );
    }

    #[test]
    fn every_digest_mismatch_fails() {
        let value = document(&identity(), &fit_sha256());
        for (field, expected) in [
            ("release_manifest_sha256", "release_manifest_sha256"),
            ("weights_sha256", "weights_sha256"),
            ("fit_sha256", "fit_sha256"),
        ] {
            let mut changed = value.clone();
            changed[field] = json!("9".repeat(64));
            rejected(&changed, &format!("{expected} does not match"));
        }
        // The fit must carry the same weight identity as the release.
        let release = identity();
        let fit = fit_sha256();
        let message = parse_release_acceptance(
            value.to_string().as_bytes(),
            &AcceptanceBinding {
                release: &release,
                fit_weights_sha256: &"9".repeat(64),
                fit_sha256: &fit,
            },
        )
        .unwrap_err()
        .0;
        assert!(message.contains("does not match the confidence fit"));
        // The fit bytes digest is compared exactly.
        let other_fit = "9".repeat(64);
        assert!(parse_release_acceptance(
            value.to_string().as_bytes(),
            &AcceptanceBinding {
                release: &release,
                fit_weights_sha256: &release.weights_sha256,
                fit_sha256: &other_fit,
            },
        )
        .unwrap_err()
        .0
        .contains("fit_sha256 does not match"));
        // A release with another manifest or weight identity is not accepted.
        for change in [
            (|item: &mut ReleaseIdentity| item.release_manifest_sha256 = "9".repeat(64))
                as fn(&mut ReleaseIdentity),
            |item: &mut ReleaseIdentity| item.weights_sha256 = "9".repeat(64),
        ] {
            let mut other = identity();
            change(&mut other);
            assert!(parse_release_acceptance(
                value.to_string().as_bytes(),
                &AcceptanceBinding {
                    release: &other,
                    fit_weights_sha256: &release.weights_sha256,
                    fit_sha256: &fit,
                },
            )
            .is_err());
        }
    }

    #[test]
    fn malformed_digests_and_format_fail() {
        let value = document(&identity(), &fit_sha256());
        for field in [
            "release_manifest_sha256",
            "weights_sha256",
            "fit_sha256",
            "test_cases_sha256",
            "heldout_report_sha256",
            "track_a_gates_sha256",
        ] {
            for bad in [
                json!(""),
                json!("A".repeat(64)),
                json!("a".repeat(63)),
                json!("a".repeat(65)),
                json!("g".repeat(64)),
                json!(null),
            ] {
                let mut changed = value.clone();
                changed[field] = bad;
                assert!(check(&changed).is_err(), "{field}");
            }
        }
        let mut changed = value.clone();
        changed["format"] = json!("tack-release-acceptance-v2");
        rejected(&changed, "unsupported release acceptance format");
    }

    #[test]
    fn every_failed_track_a_threshold_fails() {
        let value = document(&identity(), &fit_sha256());
        for (field, bad, expected) in [
            (
                "min_group_selective_accuracy",
                json!(0.9499),
                "selective_accuracy",
            ),
            (
                "min_group_selective_accuracy",
                json!(1.0001),
                "selective_accuracy",
            ),
            ("min_group_coverage", json!(0.7999), "coverage"),
            ("min_group_coverage", json!(1.5), "coverage"),
            (
                "min_option_order_agreement",
                json!(0.9799),
                "option_order_agreement",
            ),
            (
                "min_option_order_agreement",
                json!(2),
                "option_order_agreement",
            ),
            (
                "max_option_order_mean_tv",
                json!(0.0201),
                "option_order_mean_tv",
            ),
            (
                "max_option_order_mean_tv",
                json!(-0.0001),
                "option_order_mean_tv",
            ),
            (
                "critical_error_false_confident",
                json!(1),
                "false-confident",
            ),
            (
                "point_estimate_pilot_passed",
                json!(false),
                "point-estimate pilot",
            ),
            ("test_cases", json!(99), "100 test cases"),
            ("test_cases", json!(0), "100 test cases"),
        ] {
            let mut changed = value.clone();
            changed["track_a_summary"][field] = bad;
            rejected(&changed, expected);
        }
        for (field, bad) in [
            ("test_cases", json!(-1)),
            ("test_cases", json!(100.5)),
            ("critical_error_false_confident", json!(-1)),
            ("point_estimate_pilot_passed", json!(1)),
            ("point_estimate_pilot_passed", json!("true")),
            ("min_group_coverage", json!("0.9")),
            ("min_group_coverage", json!(null)),
        ] {
            let mut changed = value.clone();
            changed["track_a_summary"][field] = bad;
            rejected(&changed, "invalid release acceptance JSON");
        }
    }

    #[test]
    fn non_finite_summary_values_fail() {
        let release = identity();
        let fit = fit_sha256();
        let binding = AcceptanceBinding {
            release: &release,
            fit_weights_sha256: &release.weights_sha256,
            fit_sha256: &fit,
        };
        let valid: ReleaseAcceptanceV1 = serde_json::from_value(document(&release, &fit)).unwrap();
        valid.verify(&binding).unwrap();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for change in [
                (|item: &mut TrackASummary, bad| item.min_group_selective_accuracy = bad)
                    as fn(&mut TrackASummary, f64),
                |item, bad| item.min_group_coverage = bad,
                |item, bad| item.min_option_order_agreement = bad,
                |item, bad| item.max_option_order_mean_tv = bad,
            ] {
                let mut changed = valid.clone();
                change(&mut changed.track_a_summary, bad);
                assert!(changed.verify(&binding).is_err());
            }
        }
    }

    #[test]
    fn missing_unknown_and_duplicate_fields_fail() {
        let value = document(&identity(), &fit_sha256());
        for field in [
            "format",
            "release_manifest_sha256",
            "weights_sha256",
            "fit_sha256",
            "test_cases_sha256",
            "heldout_report_sha256",
            "track_a_gates_sha256",
            "track_a_summary",
        ] {
            let mut changed = value.clone();
            changed.as_object_mut().unwrap().remove(field);
            rejected(&changed, "invalid release acceptance JSON");
        }
        for field in [
            "point_estimate_pilot_passed",
            "test_cases",
            "min_group_selective_accuracy",
            "min_group_coverage",
            "min_option_order_agreement",
            "max_option_order_mean_tv",
            "critical_error_false_confident",
        ] {
            let mut changed = value.clone();
            changed["track_a_summary"]
                .as_object_mut()
                .unwrap()
                .remove(field);
            rejected(&changed, "invalid release acceptance JSON");
        }
        let mut extra = value.clone();
        extra["quality_accepted"] = json!(true);
        rejected(&extra, "invalid release acceptance JSON");
        let mut extra = value.clone();
        extra["track_a_summary"]["note"] = json!("x");
        rejected(&extra, "invalid release acceptance JSON");

        let release = identity();
        let fit = fit_sha256();
        let binding = AcceptanceBinding {
            release: &release,
            fit_weights_sha256: &release.weights_sha256,
            fit_sha256: &fit,
        };
        let text = value.to_string();
        // A later duplicate must not replace a failing gate or a mismatched digest.
        let top = text.replacen('{', &format!("{{\"fit_sha256\":\"{}\",", "9".repeat(64)), 1);
        let nested = text.replacen(
            "\"track_a_summary\":{",
            "\"track_a_summary\":{\"test_cases\":1,",
            1,
        );
        let escaped = text.replacen('{', "{\"\\u0066ormat\":\"other\",", 1);
        for duplicate in [top, nested, escaped] {
            assert_ne!(duplicate, text);
            let message = parse_release_acceptance(duplicate.as_bytes(), &binding)
                .unwrap_err()
                .0;
            assert_eq!(message, "invalid release acceptance JSON");
        }
        for bad in [&b"\xff"[..], b"", b"[]", b"{} {}"] {
            assert!(parse_release_acceptance(bad, &binding).is_err());
        }
    }

    #[test]
    fn loader_rejects_oversized_symlinked_and_non_regular_files() {
        let release = identity();
        let fit = fit_sha256();
        let binding = AcceptanceBinding {
            release: &release,
            fit_weights_sha256: &release.weights_sha256,
            fit_sha256: &fit,
        };
        let folder = std::env::temp_dir().join(format!(
            "tack-acceptance-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let text = document(&release, &fit).to_string();
        let path = folder.join("acceptance.json");
        std::fs::write(&path, &text).unwrap();
        let verified = load_release_acceptance(&path, &binding).unwrap();
        assert_eq!(verified.acceptance_sha256(), digest(text.as_bytes()));

        // Trailing whitespace keeps the JSON valid; only the size makes it fail.
        let padded = format!("{text}{}", " ".repeat(MAX_RELEASE_ACCEPTANCE_BYTES));
        std::fs::write(&path, &padded).unwrap();
        assert!(load_release_acceptance(&path, &binding)
            .unwrap_err()
            .0
            .contains("exceeds 1 MiB"));
        let exact = format!(
            "{text}{}",
            " ".repeat(MAX_RELEASE_ACCEPTANCE_BYTES - text.len())
        );
        std::fs::write(&path, &exact).unwrap();
        load_release_acceptance(&path, &binding).unwrap();

        std::fs::write(&path, &text).unwrap();
        #[cfg(unix)]
        {
            let link = folder.join("link.json");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            let pipe = folder.join("pipe.json");
            assert!(std::process::Command::new("mkfifo")
                .arg(&pipe)
                .status()
                .unwrap()
                .success());
            for other in [link, pipe] {
                assert!(load_release_acceptance(&other, &binding)
                    .unwrap_err()
                    .0
                    .contains("regular file"));
            }
        }
        for other in [folder.clone(), folder.join("missing.json")] {
            assert!(load_release_acceptance(&other, &binding)
                .unwrap_err()
                .0
                .contains("regular file"));
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
