use super::passages::ranges;
use super::vector::{bounded_input, check_history_destination, similarity, vector_profile};
use super::*;
use crate::domain::EmbeddingMetric;

fn member(
    event: &str,
    part: &str,
    text: &str,
    lexical: Option<usize>,
    vector: Option<usize>,
) -> Member {
    let evidence = EvidenceRef {
        scope: "test".into(),
        branch: "main".into(),
        snapshot: 42,
        event_id: event.into(),
        revision: 1,
        part_id: part.into(),
        byte_start: 0,
        byte_end: text.len(),
    };
    let score = |rank| HistoryRouteScore { rank, score: 1.0 };
    Member {
        evidence,
        role: "user".into(),
        actor: None,
        recorded_time: None,
        text: text.into(),
        lexical: lexical.map(score),
        vector: vector.map(score),
        related: None,
    }
}

#[test]
fn skips_an_oversized_member_and_counts_utf8_and_separators_exactly() {
    let mut request = HistorySearch::new("test".into(), "spend".into());
    request.max_bytes = "user: $120\nuser: 车".len();
    let candidates = vec![
        member(
            "a",
            "details",
            "a long unrelated tool output",
            Some(1),
            Some(1),
        ),
        member("a", "price", "$120", Some(2), Some(2)),
        member("b", "text", "车", Some(3), Some(3)),
        member("c", "repeat", "车", Some(4), Some(4)),
    ];
    let result = pack(&request, 42, candidates, None);
    assert_eq!(result.context, "user: $120\nuser: 车");
    assert_eq!(result.returned_bytes, request.max_bytes);
    assert_eq!(
        result
            .candidates
            .iter()
            .map(|t| t.decision)
            .collect::<Vec<_>>(),
        [
            HistoryPackDecision::ByteBudget,
            HistoryPackDecision::Returned,
            HistoryPackDecision::Returned,
            HistoryPackDecision::ByteBudget
        ]
    );
    assert_eq!(result.hits[0].evidence.part_id, "price");
}

#[test]
fn protects_a_single_route_hit_without_increasing_candidate_or_delivery_limits() {
    let mut request = HistorySearch::new("test".into(), "total".into());
    request.mode = HistorySearchMode::Hybrid;
    request.limit = 1;
    request.candidate_limit = 2;
    let candidates = || {
        vec![
            member("lights", "text", "$40", Some(1), Some(2)),
            member("helmet", "text", "$120", None, Some(1)),
            member("chain", "text", "$25", Some(2), None),
        ]
    };
    assert_eq!(
        pack(&request, 42, candidates(), None).hits[0]
            .evidence
            .event_id,
        "lights"
    );
    request.vector_reserve = Some(1);
    let result = pack(&request, 42, candidates(), None);
    assert_eq!(result.hits[0].evidence.event_id, "helmet");
    assert_eq!(result.candidates[0].fusion_rank, 2);
    assert_eq!(
        result.candidates[2].decision,
        HistoryPackDecision::CandidateLimit
    );
}

#[test]
fn hybrid_protects_distinct_sources_and_preserves_their_fused_order() {
    let candidates = || {
        vec![
            member("consensus", "p", "both routes", Some(2), Some(20)),
            member("duplicate", "first", "strong vector", None, Some(1)),
            member("duplicate", "second", "same source", None, Some(2)),
            member("lexical", "p", "exact flag", Some(1), None),
            member("semantic", "p", "paraphrase", None, Some(3)),
            member("weak", "p", "weak agreement", Some(3), Some(21)),
        ]
    };
    let mut req = HistorySearch::new("test".into(), "query".into());
    req.mode = HistorySearchMode::Hybrid;
    req.limit = 4;
    req.candidate_limit = 4;
    let ids = |result: HistorySearchResult| {
        result
            .hits
            .into_iter()
            .map(|hit| hit.evidence.event_id)
            .collect::<Vec<_>>()
    };
    let result = pack(&req, 42, candidates(), None);
    assert_eq!(result.hits[0].evidence.event_id, "consensus");
    assert_eq!(result.hits[1].evidence.part_id, "first");
    assert_eq!(
        result.candidates[4].decision,
        HistoryPackDecision::CandidateLimit
    );
    assert_eq!(
        ids(result),
        ["consensus", "duplicate", "lexical", "semantic"]
    );
    req.related_turns = true;
    assert_eq!(
        ids(pack(&req, 42, candidates(), None)),
        ["consensus", "duplicate", "lexical", "semantic"]
    );
    let with_related_vote = || {
        let mut members = candidates();
        members[0].related = Some(HistoryRelatedScore {
            rank: 1,
            score: 0.9,
            relation: TurnRelation::Reply,
            partner: "previous".into(),
            partner_revision: 1,
        });
        members
    };
    let default_order = pack(&req, 42, with_related_vote(), None);
    req.vector_reserve = Some(0);
    let explicit_fusion = pack(&req, 42, with_related_vote(), None);
    assert_eq!(default_order.candidates, explicit_fusion.candidates);
    assert_eq!(default_order.hits, explicit_fusion.hits);
    req.related_turns = false;
    assert_eq!(
        ids(pack(&req, 42, candidates(), None)),
        ["consensus", "weak", "duplicate", "lexical"]
    );
    req.vector_reserve = Some(2);
    assert_eq!(
        ids(pack(&req, 42, candidates(), None)),
        ["duplicate", "duplicate", "consensus", "weak"]
    );
}

#[test]
fn hybrid_protected_oversize_span_allows_a_shorter_fallback_from_the_same_event() {
    let mut req = HistorySearch::new("test".into(), "needle".into());
    req.mode = HistorySearchMode::Hybrid;
    req.limit = 2;
    req.max_bytes = "user: A\nuser: B".len();
    let result = pack(
        &req,
        42,
        vec![
            member(
                "lex",
                "too-long",
                "oversized primary passage",
                Some(1),
                Some(1),
            ),
            member("lex", "short", "A", None, Some(2)),
            member("other", "p", "B", Some(2), None),
        ],
        None,
    );
    assert_eq!(result.context, "user: B\nuser: A");
    assert_eq!(
        result.candidates[0].decision,
        HistoryPackDecision::ByteBudget
    );
}

#[test]
fn auto_reserve_is_hybrid_only_and_explicit_zero_round_trips() {
    let omitted: HistorySearch = serde_json::from_value(serde_json::json!({
        "scope": "s", "query": "q", "mode": "hybrid",
    }))
    .expect("default policy");
    assert_eq!(omitted.vector_reserve, None);
    let mut json = serde_json::to_value(&omitted).expect("request");
    assert!(json.get("vector_reserve").is_none());
    json["vector_reserve"] = 0.into();
    let explicit: HistorySearch = serde_json::from_value(json).expect("explicit zero");
    assert_eq!(explicit.vector_reserve, Some(0));
    assert_eq!(
        serde_json::to_value(&explicit).expect("request")["vector_reserve"],
        0
    );
    for mode in [HistorySearchMode::Lexical, HistorySearchMode::Vector] {
        let mut req = HistorySearch {
            mode,
            ..omitted.clone()
        };
        let candidates = || {
            vec![
                member("a", "1", "one", None, Some(1)),
                member("a", "2", "two", None, Some(2)),
                member("b", "p", "three", None, Some(3)),
            ]
        };
        req.limit = 2;
        assert_eq!(
            pack(&req, 42, candidates(), None).hits[1].evidence.part_id,
            "2"
        );
        req.vector_reserve = Some(0);
        assert!(req.validate().is_ok());
        req.vector_reserve = Some(1);
        assert!(req.validate().is_err());
    }
}

#[test]
fn scope_snapshot_and_remote_permissions_are_explicit() {
    let mut request: HistorySearch =
        serde_json::from_value(serde_json::json!({"scope":"private","query":"q"}))
            .expect("defaults");
    assert_eq!(request, HistorySearch::new("private".into(), "q".into()));
    assert_eq!(
        request.vector_projection,
        HistoryVectorProjection::Attributed
    );
    let body: HistorySearch = serde_json::from_value(serde_json::json!({
        "scope": "private", "query": "q", "vector_projection": "body"
    }))
    .expect("explicit body projection");
    assert_eq!(body.vector_projection, HistoryVectorProjection::Body);
    assert!(!request.allow_remote_history);
    assert_eq!(
        check_history_destination("http/remote", request.allow_remote_history)
            .expect_err("remote history needs explicit consent")
            .code(),
        EngineError::PERMISSION_DENIED
    );
    assert!(check_history_destination("local/potion-retrieval-32m", false).is_ok());
    request.as_of_seq = Some(1);
    request.min_seq = Some(2);
    assert!(request.validate().is_err());
}

#[test]
fn vector_metric_and_utf8_limits_match_model_contracts() {
    assert!(
        (similarity(EmbeddingMetric::Cosine, 2, &[3., 4.], &[6., 8.]).expect("two vectors") - 1.)
            .abs()
            < 1e-8
    );
    assert!(similarity(EmbeddingMetric::Cosine, 2, &[1.], &[2., 3.]).is_err());
    assert!(similarity(EmbeddingMetric::DotProduct, 1, &[f32::NAN], &[1.]).is_err());
    assert_eq!(bounded_input("账单", 4), ("账", true));
}

#[test]
fn long_utf8_tool_result_retrieves_a_late_passage_and_keeps_exact_source_offsets() {
    let text = format!(
        "{}\n\n头盔 helmet price $120\n",
        "unrelated log line\n".repeat(100)
    );
    let m = member("tool", "stdout", &text, None, None);
    let spans = ranges(&text, 64).expect("UTF-8 segments");
    assert!(spans.len() > 10);
    assert_eq!(
        spans.iter().map(|r| &text[r.clone()]).collect::<String>(),
        text
    );
    let hit = lexical_span(&m, "helmet price", 64).expect("matching passage");
    assert!(hit.evidence.byte_start > 1000);
    assert_eq!(
        hit.text,
        &text[hit.evidence.byte_start..hit.evidence.byte_end]
    );
    assert!(hit.text.contains("$120"));
    assert!(ranges("账单", 1).is_err());
}

#[test]
fn body_and_attributed_inputs_share_only_source_spans_and_keep_distinct_caches() {
    let mut m = member("turn-1", "text", "$120", None, None);
    m.actor = Some("Luo".into());
    m.recorded_time =
        Some(serde_json::from_value(serde_json::json!({"literal":"2026-12-09"})).expect("time"));
    let header = m.embedding_header(MAX_PASSAGE_BYTES);
    assert_eq!(
        HistoryVectorProjection::Body.input(&header, &m.text),
        "$120"
    );
    assert_eq!(
        HistoryVectorProjection::Attributed.input(&header, &m.text),
        "[2026-12-09] user | Luo: $120"
    );
    let model = ModelRuntimeManager::new()
        .acquire(crate::models::ModelRuntimeRequest::new(
            "local/potion-retrieval-32m",
            crate::domain::model::ModelConfig::default(),
            None,
        ))
        .expect("catalog lease, no model download");
    let body = vector_profile(&model, HistoryVectorProjection::Body).expect("body profile");
    let attributed =
        vector_profile(&model, HistoryVectorProjection::Attributed).expect("attributed profile");
    assert_ne!(body, attributed);
    assert_eq!(m.span(&(0..m.text.len())).text, "$120");
}
