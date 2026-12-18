use serde_json::json;
use tack_core::DecisionPackV1;

#[test]
fn advisory_ids_cannot_bypass_the_manifest_pin() {
    for id in ["compaction-advisory-v1", "interrupt-triage-v1"] {
        let mut pack =
            DecisionPackV1::from_json_str(include_str!("../../../packs/triage-ci-v1.json"))
                .unwrap();
        pack.pack_id = id.into();
        assert!(pack.validate().is_err());
        assert!(pack.build_decision_input(json!("raw text"), None).is_err());
    }
}

const COMPACT: &str = include_str!("../../../packs/compaction-advisory-v1.json");
const INTERRUPT: &str = include_str!("../../../packs/interrupt-triage-v1.json");

#[test]
fn advisory_inputs_are_closed_objects() {
    let compact = json!({"context_fill_ppm":1000000,"turns_since_last_compaction":u32::MAX,"recent_error_count":0,"recent_tool_turns":1,"stage_code":"capable"});
    let interrupt = json!({"event_source_code":"browser_guard","exit_class_code":"blocked","consecutive_failures":u32::MAX,"browser_guard_reason_code":"dom_injection_suspected"});
    for (raw, mut state) in [(COMPACT, compact), (INTERRUPT, interrupt)] {
        let pack = DecisionPackV1::from_json_str(raw).unwrap();
        let accepts = |value| pack.build_decision_input(value, None).is_ok();
        assert!(accepts(state.clone()));
        for field in ["prompt", "stderr", "dom", "unknown"] {
            let mut bad = state.clone();
            bad[field] = json!("text");
            assert!(!accepts(bad));
        }
        for (field, value) in state.as_object().unwrap() {
            let mut bad = state.clone();
            bad.as_object_mut().unwrap().remove(field);
            assert_eq!(accepts(bad), field == "browser_guard_reason_code");
            for replacement in [
                json!(null),
                json!(-1),
                json!(4294967296u64),
                json!(1.5),
                json!("other"),
                json!({(value.to_string()):null}),
            ] {
                let mut bad = state.clone();
                bad[field] = replacement;
                assert!(!accepts(bad));
            }
        }
        assert!(!accepts(json!("text")));
        assert!(!accepts(json!([0, 1, 2, 3, "efficient"])));
        if raw == COMPACT {
            state["stage_code"] = json!("efficient");
            state["context_fill_ppm"] = json!(0);
            assert!(accepts(state.clone()));
            state["context_fill_ppm"] = json!(1000001);
            assert!(!accepts(state));
        }
    }
}

#[test]
fn advisory_pins_cover_authority_questions_and_controls() {
    for raw in [COMPACT, INTERRUPT] {
        let pack = DecisionPackV1::from_json_str(raw).unwrap();
        let manifest: serde_json::Value = serde_json::from_str(raw).unwrap();
        assert_eq!(manifest["manifest_sha256"], pack.digest().unwrap());
        for key in ["authority", "manifest_sha256"] {
            let mut bad = manifest.clone();
            bad.as_object_mut().unwrap().remove(key);
            assert!(DecisionPackV1::from_json_str(&bad.to_string()).is_err());
        }
        let mut bad = pack.clone();
        bad.default_controls
            .values_mut()
            .next()
            .unwrap()
            .minimum_margin = 0.0;
        assert!(bad.validate().is_err());
        let mut bad = pack.clone();
        let tack_core::Question::Choice { options, .. } =
            bad.questions.values_mut().next().unwrap()
        else {
            panic!()
        };
        options[0].id = "write".into();
        assert!(bad.validate().is_err());
        let mut bad = pack.clone();
        bad.bowline_signal_map = Some(tack_core::BowlineSignalMapV1 {
            schema_version: 1,
            question_id: pack.questions.keys().next().unwrap().clone(),
            on_selected: std::collections::BTreeMap::from([(
                pack.questions.values().next().unwrap().labels()[0].into(),
                vec![tack_core::BowlineSignal::Write],
            )]),
            on_uncertain: vec![],
        });
        assert!(bad.project_bowline_signals(&Default::default()).is_err());
        assert!(bad.validate().is_err());
    }
}
