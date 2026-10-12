use tack_runtime::{
    answer_text, normalize_scores, token_log_probability, validate_sequence_budget,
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
