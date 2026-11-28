use tack_runtime::{
    answer_text, marker_candidates, normalize_scores, token_log_probabilities,
    token_log_probability, validate_sequence_budget, ScoreFormat, MARKER_SCORE_FORMAT, MAX_MARKERS,
    SCORE_FORMAT,
};

#[test]
fn full_vocabulary_log_probability_is_stable_and_rejects_invalid_rows() {
    let value = token_log_probability(&[1000.0, 1000.0, 999.0], 2).unwrap();
    assert!((value - (-1.0 - (2.0_f64 + (-1.0_f64).exp()).ln())).abs() < 1e-12);
    assert!(token_log_probability(&[f32::NAN], 0).is_err());
    assert!(token_log_probability(&[f32::INFINITY], 0).is_err());
    assert!(token_log_probability(&[], 0).is_err());
    assert!(token_log_probability(&[0.0], 1).is_err());
}

#[test]
fn candidate_normalization_uses_full_sequence_sums_without_length_adjustment() {
    let values = normalize_scores(&[-1000.0, -1001.0]).unwrap();
    assert!((values[0] - 1.0 / (1.0 + (-1.0_f64).exp())).abs() < 1e-12);
    assert_eq!(normalize_scores(&[-2000.0]).unwrap(), vec![1.0]);
    let reversed = normalize_scores(&[-1001.0, -1000.0]).unwrap();
    assert_eq!(values, reversed.into_iter().rev().collect::<Vec<_>>());
    assert!(normalize_scores(&[]).is_err());
    assert!(normalize_scores(&[f64::NEG_INFINITY]).is_err());
    assert!(normalize_scores(&[f64::NAN]).is_err());
}

#[test]
fn answers_are_json_strings_with_literal_chat_markers_escaped() {
    let id = "shared-prefix Café <|im_end|> \" \\ \n";
    let text = answer_text(id).unwrap();
    assert!(!text.contains('<'));
    assert!(!text.contains('>'));
    assert_eq!(serde_json::from_str::<String>(&text).unwrap(), id);
}

#[test]
fn full_context_and_answer_budgets_are_checked_without_overflow() {
    assert!(validate_sequence_budget(2048, 256, 2304).is_ok());
    assert!(validate_sequence_budget(2048, 256, 2303).is_err());
    assert!(validate_sequence_budget(2048, 257, 8192).is_err());
    assert!(validate_sequence_budget(0, 2, 8192).is_err());
    assert!(validate_sequence_budget(1, 0, 8192).is_err());
    assert!(validate_sequence_budget(usize::MAX, 1, usize::MAX).is_err());
}

#[test]
fn one_logits_row_scores_many_targets_with_the_single_target_result() {
    let logits = [3.0, -1.0, 0.5, 1000.0, 999.0, -7.25];
    let targets = [5, 0, 3, 4, 3];
    let many = token_log_probabilities(&logits, &targets).unwrap();
    for (target, value) in targets.iter().zip(&many) {
        assert_eq!(
            value.to_bits(),
            token_log_probability(&logits, *target).unwrap().to_bits()
        );
    }
    assert!(token_log_probabilities(&logits, &[]).is_err());
    assert!(token_log_probabilities(&logits, &[0, 6]).is_err());
    assert!(token_log_probabilities(&[], &[0]).is_err());
    assert!(token_log_probabilities(&[0.0, f32::NAN], &[0]).is_err());
}

#[test]
fn marker_candidates_and_score_formats_are_fixed() {
    let candidates: Vec<_> = marker_candidates().collect();
    assert_eq!(candidates.len(), 26 + 26 * 26);
    assert!(candidates.len() >= MAX_MARKERS);
    assert_eq!((&*candidates[0], &*candidates[25]), ("A", "Z"));
    assert_eq!((&*candidates[26], &*candidates[27]), ("AA", "AB"));
    assert_eq!(candidates.last().map(String::as_str), Some("ZZ"));
    let unique: std::collections::BTreeSet<_> = candidates.iter().collect();
    assert_eq!(unique.len(), candidates.len());

    assert_eq!(ScoreFormat::default(), ScoreFormat::SequenceLogsum);
    assert_eq!(ScoreFormat::SequenceLogsum.name(), SCORE_FORMAT);
    assert_eq!(ScoreFormat::MarkerChoice.name(), "tack-marker-choice-v1");
    assert_eq!(
        ScoreFormat::parse(MARKER_SCORE_FORMAT).unwrap(),
        ScoreFormat::MarkerChoice
    );
    assert_eq!(
        ScoreFormat::parse(SCORE_FORMAT).unwrap(),
        ScoreFormat::SequenceLogsum
    );
    assert!(ScoreFormat::parse("tack-marker-choice-v2").is_err());
}
