//! `tack-marker-choice-v1` scoring on tiny deterministic F32 and Q8_0 Qwen3 models:
//! one prompt forward pass per question, exact prefix reuse, and strict fit binding.
use super::prefix_tests::{artifact, f32_model, q8_model, release};
use super::*;
use crate::test_support;
use crate::{
    digest, token_log_probability, InputFormat, MARKER_SCORE_FORMAT, MARKER_SYSTEM, SYSTEM,
};

fn marker_local(format: InputFormat) -> (LocalTokenizer, test_support::Folder) {
    let (local, guard) = test_support::local("qwen3");
    let local = local
        .with_input_format(format)
        .unwrap()
        .with_score_format(ScoreFormat::MarkerChoice)
        .unwrap();
    (local, guard)
}

/// A three-option choice whose caller IDs have unequal token lengths, and a yes/no
/// question that matches `test_support::with_choice`.
fn policy_request(state: &str) -> Request {
    test_support::request(
        state,
        serde_json::json!({
            "c":{"type":"choice","instructions":"Which fits?","options":[
                {"id":"dependency-policy","description":"policy gate"},
                {"id":"build","description":"compile error"},
                {"id":"test","description":"assertion"}]},
            "q":{"type":"yes_no","instructions":"Is the temperature at least 10?"}
        }),
    )
}

fn forward_calls() -> usize {
    FORWARD_CALLS.with(|calls| calls.get())
}

fn score(
    local: &LocalTokenizer,
    model: &mut Model,
    request: &Request,
    reuse: bool,
    cache: Option<&mut PrefixCache<Model>>,
) -> Vec<ScoredQuestion> {
    let admitted = local
        .admit_scoring_inputs(std::slice::from_ref(request), 1, 64)
        .unwrap();
    let mut batch = local
        .score_inputs_with_model(model, admitted, reuse, None, cache)
        .unwrap();
    assert_eq!(batch.format, MARKER_SCORE_FORMAT);
    batch.inputs.remove(0).questions
}

fn bits(questions: &[ScoredQuestion]) -> Vec<(String, Vec<u64>, Vec<u64>)> {
    questions
        .iter()
        .map(|question| {
            (
                question.top_label.clone(),
                question
                    .labels
                    .iter()
                    .map(|label| label.log_score.to_bits())
                    .collect(),
                question
                    .labels
                    .iter()
                    .map(|label| label.probability.to_bits())
                    .collect(),
            )
        })
        .collect()
}

#[test]
fn marker_scoring_reads_every_label_from_one_prompt_logits_row() {
    let (local, _guard) = marker_local(InputFormat::V1);
    let mut model = f32_model();
    let request = policy_request("temperature is 12");
    let admitted = local
        .admit_scoring_inputs(std::slice::from_ref(&request), 1, 64)
        .unwrap();
    let prepared: Vec<_> = admitted[0]
        .prepared
        .questions
        .iter()
        .map(|question| {
            model.reset();
            let logits = model.forward(&question.token_ids, 0).unwrap();
            (question.markers.clone().unwrap(), logits)
        })
        .collect();
    let before = forward_calls();
    let batch = local
        .score_inputs_with_model(&mut model, admitted, false, None, None)
        .unwrap();
    // One full-prompt forward per question, whatever the label count.
    assert_eq!(forward_calls() - before, 2);
    assert_eq!(batch.format, MARKER_SCORE_FORMAT);
    let scored = &batch.inputs[0].questions;
    for ((markers, logits), question) in prepared.iter().zip(scored) {
        let labels = request.questions[&question.question_id].labels();
        assert_eq!(
            question
                .labels
                .iter()
                .map(|label| label.label_id.as_str())
                .collect::<Vec<_>>(),
            labels
        );
        let mut total = 0.0;
        for (index, (label, marker)) in question.labels.iter().zip(markers).enumerate() {
            assert_eq!(marker.label_id, label.label_id);
            assert_eq!(marker.marker, ["A", "B", "C"][index]);
            assert_eq!(label.answer_text, marker.marker);
            assert_eq!(label.token_ids, vec![marker.token_id]);
            let expected = token_log_probability(logits, marker.token_id).unwrap();
            assert_eq!(label.log_score.to_bits(), expected.to_bits());
            assert_eq!(label.token_log_probabilities, vec![expected]);
            assert_eq!(label.target_logits, vec![logits[marker.token_id as usize]]);
            total += label.probability;
        }
        assert!((total - 1.0).abs() < 1e-12);
        let top = question
            .labels
            .iter()
            .max_by(|a, b| a.log_score.total_cmp(&b.log_score))
            .unwrap();
        assert_eq!(question.top_label, top.label_id);
    }

    // Sequence scoring cannot even admit these caller IDs in the fixture tokenizer: all
    // three encode to the unknown token. Marker scoring never tokenizes caller IDs.
    let (plain, _guard) = test_support::local("qwen3");
    assert!(plain
        .admit_scoring_inputs(std::slice::from_ref(&request), 1, 64)
        .unwrap_err()
        .0
        .contains("identical answer token sequences"));
    // On a request both protocols admit, the sequence protocol needs a forward pass per
    // label, and marker scoring one per question.
    let shared = test_support::request("temperature is 12", test_support::with_choice());
    let mut counts = Vec::new();
    for local in [&local, &plain] {
        let admitted = local
            .admit_scoring_inputs(std::slice::from_ref(&shared), 1, 64)
            .unwrap();
        let before = forward_calls();
        local
            .score_inputs_with_model(&mut model, admitted, false, None, None)
            .unwrap();
        counts.push(forward_calls() - before);
    }
    assert_eq!(counts[0], 2);
    assert!(counts[1] >= 4, "{counts:?}");
}

fn assert_marker_prefix_parity(mut model: Model, tolerance: f64) {
    let (local, _guard) = marker_local(InputFormat::V2);
    let requests = [
        policy_request("temperature is 12"),
        policy_request("temperature is 2"),
        test_support::request("temperature is 12 warm", test_support::with_choice()),
    ];
    let reference: Vec<_> = requests
        .iter()
        .map(|request| score(&local, &mut model, request, false, None))
        .collect();
    let uncached: Vec<_> = requests
        .iter()
        .map(|request| bits(&score(&local, &mut model, request, true, None)))
        .collect();
    let mut cache = PrefixCache::new(PrefixCacheLimits::default()).unwrap();
    for &index in &[0, 1, 0, 2, 1, 2, 0] {
        let warm = cache.stats().misses == 3;
        let before = forward_calls();
        let cached = score(&local, &mut model, &requests[index], true, Some(&mut cache));
        if warm {
            // A hit replays the prefix; each question then runs its suffix only.
            assert_eq!(forward_calls() - before, 2);
        }
        assert_eq!(bits(&cached), uncached[index]);
        for (x, y) in cached.iter().zip(&reference[index]) {
            assert_eq!(x.top_label, y.top_label);
            for (p, q) in x.labels.iter().zip(&y.labels) {
                assert_eq!(p.label_id, q.label_id);
                let delta = (p.probability - q.probability).abs();
                assert!(delta <= tolerance, "segmented prefill delta {delta}");
            }
        }
    }
    // Prefixes: the shared yes/no question and two distinct choice questions.
    let stats = cache.stats();
    assert_eq!(
        (stats.misses, stats.hits, stats.entries),
        (3, 11, 3),
        "{stats:?}"
    );
}

#[test]
fn f32_marker_prefix_cache_is_exact() {
    assert_marker_prefix_parity(f32_model(), 1e-5);
}

#[test]
fn q8_marker_prefix_cache_is_exact() {
    assert_marker_prefix_parity(q8_model(), 1e-4);
}

#[test]
fn marker_fits_never_cross_bind_with_sequence_fits() {
    let fixture = release();
    let load = || {
        LocalTokenizer::from_release(
            &fixture.manifest,
            &fixture.base,
            &fixture.folder.0,
            "8".repeat(64),
        )
        .unwrap()
        .with_input_format(InputFormat::V2)
        .unwrap()
    };
    let sequence = load();
    let marker = load().with_score_format(ScoreFormat::MarkerChoice).unwrap();
    let sequence_model = sequence.calibration_model().unwrap();
    let marker_model = marker.calibration_model().unwrap();
    assert_eq!(marker_model.score_format, MARKER_SCORE_FORMAT);
    assert_eq!(marker_model.system_sha256, digest(MARKER_SYSTEM.as_bytes()));
    assert_eq!(sequence_model.system_sha256, digest(SYSTEM.as_bytes()));
    // The identities differ in exactly the score protocol and its system prompt.
    assert_eq!(
        CalibrationModel {
            score_format: sequence_model.score_format.clone(),
            system_sha256: sequence_model.system_sha256.clone(),
            ..marker_model.clone()
        },
        sequence_model
    );

    let sequence_fit = super::tests::authored_fit(&artifact(sequence_model.clone()));
    let marker_fit = super::tests::authored_fit(&artifact(marker_model.clone()));
    let half_marker = super::tests::authored_fit(&artifact(CalibrationModel {
        score_format: MARKER_SCORE_FORMAT.into(),
        ..sequence_model.clone()
    }));
    for (local, fit) in [
        (&marker, &sequence_fit),
        (&marker, &half_marker),
        (&sequence, &marker_fit),
        (&sequence, &half_marker),
    ] {
        assert!(local
            .session(fit)
            .err()
            .unwrap()
            .0
            .contains("identity mismatch"));
        assert!(load_confidence_fit(
            &serde_json::to_string(fit).unwrap(),
            &local.calibration_model().unwrap()
        )
        .is_err());
    }

    let input = |state: &str| -> DecisionInput {
        serde_json::from_value(serde_json::json!({
            "request": policy_request(state),
            "controls": {
                "c": {"minimum_top_probability": 0, "minimum_margin": 0},
                "q": {"minimum_top_probability": 0, "minimum_margin": 0}
            }
        }))
        .unwrap()
    };
    let states = ["temperature is 12", "temperature is 2"];
    let expected: Vec<_> = states
        .iter()
        .map(|state| {
            serde_json::to_value(marker.decide_fitted(&input(state), &marker_fit).unwrap()).unwrap()
        })
        .collect();
    assert_eq!(expected[0]["score_format"], MARKER_SCORE_FORMAT);
    assert_eq!(expected[0]["precision"], "gguf-q8_0-v1");
    for (decision, request) in expected.iter().zip(states.map(policy_request)) {
        for (id, question) in &request.questions {
            let probabilities = decision["decisions"][id]["probabilities"]
                .as_object()
                .unwrap();
            let mut labels: Vec<_> = question.labels();
            labels.sort_unstable();
            assert_eq!(
                probabilities.keys().map(String::as_str).collect::<Vec<_>>(),
                labels
            );
        }
    }
    let mut session = marker.session(&marker_fit).unwrap();
    for (index, state) in states.iter().chain(&states).enumerate() {
        let decision = serde_json::to_value(session.decide(&input(state)).unwrap()).unwrap();
        assert_eq!(decision, expected[index % 2]);
    }
    let stats = session.prefix_cache_stats();
    assert_eq!((stats.misses, stats.hits, stats.entries), (2, 6, 2));
}
