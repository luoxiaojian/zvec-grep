//! A second vector view over short, related messages. Only source events are returned.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::{HistorySearch, HistoryVectorProjection, Member, PartKey, vector::similarity};
use crate::{
    EngineError, EngineResult,
    domain::{Content, model::EmbeddingPurpose},
    history::{backend::Row, events, store::HistoryStore, types::HistoryMessage},
    models::{EmbeddingOptions, ModelError, ModelRuntimeLease},
};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnRelation {
    Reply,
    ToolCall,
    Adjacent,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct HistoryRelatedScore {
    pub rank: usize,
    pub score: f64,
    pub relation: TurnRelation,
    pub partner: String,
    pub partner_revision: i64,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct HistoryRelatedTrace {
    pub visible_keys: usize,
    pub cached_keys: usize,
    pub embedded_keys: usize,
    pub truncated_inputs: usize,
}

struct Key {
    participants: [usize; 2],
    relation: TurnRelation,
    text: String,
    row_id: String,
}

fn first_text(message: &HistoryMessage) -> Option<&str> {
    message
        .parts
        .iter()
        .find(|part| !part.text.trim().is_empty())
        .map(|part| part.part_id.as_str())
}

fn input(
    message: &HistoryMessage,
    projection: HistoryVectorProjection,
    budget: usize,
) -> EngineResult<Option<String>> {
    let Some(anchor) = first_text(message) else {
        return Ok(None);
    };
    if message
        .parts
        .iter()
        .map(|part| part.text.len())
        .sum::<usize>()
        > budget
    {
        return Ok(None);
    }
    let member = Member::from_message(message, anchor)?;
    let text = message
        .parts
        .iter()
        .filter(|p| !p.text.trim().is_empty())
        .map(|p| p.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let text = projection.input(&member.embedding_header(budget), &text);
    Ok((text.len() <= budget).then_some(text))
}

fn keys(
    visible: &[HistoryMessage],
    projection: HistoryVectorProjection,
    budget: usize,
    profile: &str,
) -> EngineResult<Vec<Key>> {
    // messages_filtered supplies only visible inputs, in stable session/source order.
    let inputs = visible
        .iter()
        .map(|message| input(message, projection, budget))
        .collect::<EngineResult<Vec<_>>>()?;
    let mut anchored = HashSet::new();
    let mut by_id = HashMap::new();
    let mut calls = HashMap::new();
    let mut pairs = BTreeMap::new();
    for (i, m) in visible.iter().enumerate() {
        let session = m.session_instance.as_str();
        let reply = m
            .reply_to
            .as_deref()
            .and_then(|id| by_id.get(&(session, id)).copied());
        let call = m
            .tool_call_id
            .as_deref()
            .and_then(|id| calls.get(&(session, id)).copied());
        // A repeated call ID on two tool outputs is not a call/response relationship.
        let relation = reply.map(|j| (j, TurnRelation::Reply)).or_else(|| {
            call.filter(|_| m.role == "tool")
                .map(|j| (j, TurnRelation::ToolCall))
        });
        if let Some((j, relation)) = relation {
            pairs.insert((j, i), relation);
            anchored.extend([j, i]);
        }
        by_id.insert((session, m.event_id.as_str()), i);
        if m.role != "tool"
            && let Some(call) = m.tool_call_id.as_deref()
        {
            calls.insert((session, call), i);
        }
    }
    for i in 1..visible.len() {
        let j = i - 1;
        let (a, b) = (&visible[j], &visible[i]);
        if anchored.contains(&i)
            || anchored.contains(&j)
            || a.session_instance != b.session_instance
            || a.source_order.checked_add(1) != Some(b.source_order)
            || a.actor.as_ref().unwrap_or(&a.role) == b.actor.as_ref().unwrap_or(&b.role)
            || [a, b]
                .iter()
                .any(|m| m.reply_to.is_some() || m.tool_call_id.is_some())
        {
            continue;
        }
        if let (Some(left), Some(right)) = (&inputs[j], &inputs[i])
            && left.len() + 1 + right.len() <= budget
        {
            pairs.insert((j, i), TurnRelation::Adjacent);
            anchored.extend([j, i]);
        }
    }
    let mut keys = Vec::with_capacity(pairs.len());
    for ((j, i), relation) in pairs {
        let (Some(a), Some(b)) = (&inputs[j], &inputs[i]) else {
            continue;
        };
        if a.len() + 1 + b.len() > budget {
            continue;
        }
        let (left, right) = (&visible[j], &visible[i]);
        let row_id = events::key(
            "history-related-v1",
            &[
                &left.scope,
                profile,
                &left.event_id,
                &left.revision.to_string(),
                &right.event_id,
                &right.revision.to_string(),
            ],
        );
        keys.push(Key {
            participants: [j, i],
            relation,
            text: format!("{a}\n{b}"),
            row_id,
        });
    }
    Ok(keys)
}

fn revisions(batch: &[&Key], visible: &[HistoryMessage]) -> Vec<(String, i64)> {
    batch
        .iter()
        .flat_map(|key| key.participants)
        .map(|i| (visible[i].event_id.clone(), visible[i].revision))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn rank(
    store: &mut HistoryStore,
    request: &HistorySearch,
    visible: &[HistoryMessage],
    model: &ModelRuntimeLease,
    query: &[f32],
    budget: usize,
    profile: &str,
) -> EngineResult<(Vec<Member>, HistoryRelatedTrace)> {
    let keys = keys(visible, request.vector_projection, budget, profile)?;
    let mut trace = HistoryRelatedTrace {
        visible_keys: keys.len(),
        ..Default::default()
    };
    let mut scores = Vec::with_capacity(keys.len());
    let batch_size = model.info().model().max_batch_size().min(64);
    // Native cache reads release the storage lock before any embedding call.
    // Their bounded block size is independent of the provider HTTP batch limit.
    for block in keys.chunks(128) {
        let mut rows = store
            .backend()?
            .get_many(&block.iter().map(|k| k.row_id.clone()).collect::<Vec<_>>())?;
        let missing: Vec<_> = block
            .iter()
            .filter(|k| !rows.contains_key(&k.row_id))
            .collect();
        trace.cached_keys += block.len() - missing.len();
        for batch in missing.chunks(batch_size) {
            let revisions = revisions(batch, visible);
            let snapshot = visible[batch[0].participants[0]].snapshot;
            store.verify_revisions(&request.scope, &request.branch, snapshot, &revisions)?;
            let inputs = batch
                .iter()
                .map(|k| vec![Content::Text(k.text.clone())])
                .collect::<Vec<_>>();
            let result = model
                .embed(
                    &inputs,
                    EmbeddingOptions {
                        purpose: EmbeddingPurpose::Document,
                        ..Default::default()
                    },
                    None,
                )
                .await
                .map_err(ModelError::into_engine_error)?;
            if result.vectors.len() != batch.len()
                || result.vectors.iter().any(|v| {
                    v.len() != model.info().dimension() || !v.iter().all(|n| n.is_finite())
                })
            {
                return Err(EngineError::internal(
                    "invalid related turn embedding shape or value",
                ));
            }
            trace.truncated_inputs += result.truncated.len();
            let mut db = store.backend()?;
            // One lock for the post-embedding visibility check and the cache write.
            events::verify_revisions(&db, &request.scope, &request.branch, snapshot, &revisions)?;
            let mut fresh = Vec::with_capacity(batch.len());
            for (k, data) in batch.iter().zip(result.vectors) {
                let [j, i] = k.participants;
                fresh.push(Row {
                    id: k.row_id.clone(),
                    kind: "related_vector".into(),
                    scope: request.scope.clone(),
                    event: Some(visible[i].event_id.clone()),
                    reply_to: Some(visible[j].event_id.clone()),
                    profile: Some(profile.to_owned()),
                    embedding_values: data,
                    ..Default::default()
                });
            }
            db.commit(&fresh, &[])?;
            trace.embedded_keys += fresh.len();
            rows.extend(fresh.into_iter().map(|r| (r.id.clone(), r)));
        }
        for k in block {
            let row = rows
                .get(&k.row_id)
                .ok_or_else(|| EngineError::storage_failure("missing related turn embedding"))?;
            let score = similarity(
                model.info().metric(),
                model.info().dimension(),
                query,
                &row.embedding_values,
            )?;
            scores.push((k, score));
        }
    }
    scores.sort_by(|(a, x), (b, y)| y.total_cmp(x).then(a.participants.cmp(&b.participants)));
    let mut members = Vec::new();
    let mut seen = HashSet::new();
    // One pair can nominate two original events. An event with many replies gets at most one vote.
    for (i, (k, score)) in scores.into_iter().take(request.limit).enumerate() {
        for (source, other) in [
            (k.participants[0], k.participants[1]),
            (k.participants[1], k.participants[0]),
        ] {
            if seen.insert(source) {
                let source = &visible[source];
                let anchor = first_text(source).expect("keys have nonempty source text");
                let mut member = Member::from_message(source, anchor)?;
                member.related = Some(HistoryRelatedScore {
                    rank: i + 1,
                    score,
                    relation: k.relation,
                    partner: visible[other].event_id.clone(),
                    partner_revision: visible[other].revision,
                });
                members.push(member);
            }
        }
    }
    Ok((members, trace))
}

type SpanMap = BTreeMap<(PartKey, usize), Member>;

pub(super) fn attach_votes(mut spans: SpanMap, partners: Vec<Member>) -> SpanMap {
    if partners.is_empty() {
        return spans;
    }
    // Select one existing source span to receive the event vote. Keep every single-route
    // span (including other spans of this event) available for ordinary ranking and packing.
    let mut best = BTreeMap::<String, (f64, (PartKey, usize))>::new();
    for (key, span) in &spans {
        let score = span.reciprocal_rank_score();
        if best
            .get(&span.evidence.event_id)
            .is_none_or(|(previous, _)| score > *previous)
        {
            best.insert(span.evidence.event_id.clone(), (score, key.clone()));
        }
    }
    for member in partners {
        if let Some((_, key)) = best.get(&member.evidence.event_id) {
            spans.get_mut(key).expect("source span exists").related = member.related;
        } else {
            spans.insert((member.key(), member.evidence.byte_start), member);
        }
    }
    spans
}

#[cfg(test)]
mod tests;
