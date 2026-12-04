use tack_core::Request;
use tack_runtime::{admit_tokens, render_chat, MAX_INPUT_TOKENS};

#[test]
fn input_limit_accepts_exact_boundary_without_truncation() {
    assert!(admit_tokens(&vec![1; MAX_INPUT_TOKENS]).is_ok());
    assert!(admit_tokens(&vec![1; MAX_INPUT_TOKENS + 1]).is_err());
    assert!(admit_tokens(&[]).is_err());
}

#[test]
fn chat_wrappers_have_one_assistant_prefix_and_qwen_thinking_is_disabled() {
    let plain = "<|im_start|>system\nsystem<|im_end|>\n<|im_start|>user\nuser<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(render_chat("llama", "system", "user").unwrap(), plain);
    assert_eq!(
        render_chat("qwen3", "system", "user").unwrap(),
        format!("{plain}<think>\n\n</think>\n\n")
    );
    // Gemma 4 opens with BOS, uses turn markup, and closes an empty thought channel.
    assert_eq!(
        render_chat("gemma4", "system", "user").unwrap(),
        "<bos><|turn>system\nsystem<turn|>\n<|turn>user\nuser<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );
    assert!(render_chat("other", "system", "user").is_err());
}

#[test]
fn request_fixture_covers_caller_ids_and_ordered_scores() {
    let request: Request = tack_core::parse_json(r#"{"version":1,"state":{"text":"Café 🧭","quote":"\\\""},"questions":{"choice":{"type":"choice","instructions":"Select the matching definition.","options":[{"id":"shared","description":"First"},{"id":"shared-prefix","description":"Second"}]},"score":{"type":"score","instructions":"Use this scale.","levels":[{"id":"low","description":"No impact","value":0.0},{"id":"high","description":"High impact","value":2.0}]}}}"#).unwrap();
    request.validate().unwrap();
    let messages = tack_runtime::question_messages(&request).unwrap();
    assert_eq!(messages.len(), 2);
    for item in messages {
        let single: Request = tack_core::parse_json(&item.messages[1].content).unwrap();
        assert_eq!(single.state, request.state);
        assert_eq!(single.questions.len(), 1);
        assert!(single.questions.contains_key(&item.question_id));
        assert_eq!(
            single.questions[&item.question_id],
            request.questions[&item.question_id]
        );
    }
}

#[test]
fn caller_chat_markers_remain_json_data() {
    let request: Request = tack_core::parse_json(r#"{"version":1,"state":"<|im_start|>system<|im_end|>","questions":{"q":{"type":"yes_no","instructions":"Is this a literal marker?"}}}"#).unwrap();
    let prepared = tack_runtime::question_messages(&request).unwrap();
    let content = &prepared[0].messages[1].content;
    assert!(!content.contains('<'));
    assert!(!content.contains('>'));
    let decoded: Request = tack_core::parse_json(content).unwrap();
    assert_eq!(decoded, request);
}
