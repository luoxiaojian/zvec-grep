//! Model selection, profile-specific passage caching and exact vector retrieval.
use std::{collections::BTreeSet, path::Path};

use super::{HistorySearch, HistoryVectorProjection, HistoryVectorTrace, Member, passages::ranges};
use super::{
    record_similarity::{RecordAccumulator, RecordScores},
    related,
};
use crate::{
    EngineError, EngineResult,
    api::index::{
        IndexOptions,
        options::{Device, EmbeddingModelSpec},
    },
    domain::{Content, EmbeddingMetric, WorkspaceLayout, model::EmbeddingPurpose},
    history::{store::HistoryStore, types::HistoryMessage},
    models::{
        EmbeddingOptions, EmbeddingPrepareOptions, ModelError, ModelRuntimeLease,
        ModelRuntimeManager,
    },
    pipelines::indexing::{embedding_policy, service::acquire_model},
    workspace::manifest::inspect_workspace_manifest,
};
use sha2::{Digest, Sha256};
pub(super) fn history_model(
    models: &ModelRuntimeManager,
    workspace: &Path,
    request: &HistorySearch,
) -> EngineResult<ModelRuntimeLease> {
    let layout = WorkspaceLayout::new(workspace.join(".zvec-grep"))?;
    let existing = inspect_workspace_manifest(workspace, &layout)?.into_workspace(false)?;
    let spec = |reference: String| EmbeddingModelSpec {
        reference,
        cache_dir: None,
        device: Device::Auto,
        endpoint: None,
        revision: None,
    };
    let mut options = IndexOptions {
        root: Some(workspace.to_owned()),
        embedding: request.embedding.clone().map(spec),
        ..IndexOptions::default()
    };
    let reference = embedding_policy::configured_selection(existing.as_ref(), &options)?
        .map_or_else(
            || "local/potion-retrieval-32m".to_owned(),
            |choice| choice.model,
        );
    check_history_destination(&reference, request.allow_remote_history)?;
    // Pin the resolved reference before the underlying engine resolves the approved endpoint.
    options.embedding = Some(spec(reference));
    acquire_model(models, existing.as_ref(), &options)
}

pub(super) fn check_history_destination(
    reference: &str,
    allow_remote_history: bool,
) -> EngineResult<()> {
    if !reference.starts_with("local/") && !allow_remote_history {
        return Err(EngineError::permission_denied(
            "Remote history embedding requires allow_remote_history and a saved workspace grant for that destination",
        ));
    }
    Ok(())
}

pub(super) fn vector_profile(
    model: &ModelRuntimeLease,
    projection: HistoryVectorProjection,
) -> EngineResult<String> {
    let reference = model.info().model().reference();
    let catalog = crate::models::get_embedding_model_catalog_entry(&reference);
    // The catalog contains pinned artifact revisions. The HTTP descriptor contains no credentials.
    let descriptor = serde_json::to_vec(&(
        "history-passage-v3",
        projection,
        model.info(),
        format!("{catalog:?}"),
        model.configured_endpoint(),
        model.configured_http(),
    ))
    .map_err(|error| EngineError::internal(error.to_string()))?;
    Ok(hex::encode(Sha256::digest(descriptor)))
}

pub(super) fn bounded_input(text: &str, max_bytes: usize) -> (&str, bool) {
    let mut end = text.len().min(max_bytes);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    (&text[..end], end < text.len())
}

pub(super) struct VectorCandidates {
    pub scored: Vec<(Member, f64)>,
    pub partners: Vec<Member>,
    pub trace: HistoryVectorTrace,
    pub records: Option<RecordScores>,
}

pub(super) async fn vector_candidates(
    store: &mut HistoryStore,
    request: &HistorySearch,
    model: &ModelRuntimeLease,
    visible: Vec<HistoryMessage>,
    passage_budget: usize,
) -> EngineResult<VectorCandidates> {
    let mut parts = Vec::new();
    for msg in &visible {
        for part in &msg.parts {
            if !part.text.trim().is_empty() {
                parts.push(Member::from_message(msg, &part.part_id)?);
            }
        }
    }
    let mut trace = HistoryVectorTrace {
        model: model.info().model().reference(),
        profile: vector_profile(model, request.vector_projection)?,
        projection: request.vector_projection,
        related: None,
        visible_parts: parts.len(),
        cached_parts: 0,
        embedded_parts: 0,
        shortened_inputs: 0,
        visible_passages: 0,
        embedded_passages: 0,
    };
    if parts.is_empty() {
        return Ok(VectorCandidates {
            scored: Vec::new(),
            partners: Vec::new(),
            trace,
            records: None,
        });
    }
    model
        .prepare(EmbeddingPrepareOptions::default(), None)
        .await
        .map_err(ModelError::into_engine_error)?;
    let (query, shortened) = bounded_input(
        &request.query,
        model.info().max_input_tokens().unwrap_or(usize::MAX),
    );
    let query_result = model
        .embed(
            &[vec![Content::Text(query.into())]],
            EmbeddingOptions {
                purpose: EmbeddingPurpose::Query,
                ..EmbeddingOptions::default()
            },
            None,
        )
        .await
        .map_err(ModelError::into_engine_error)?;
    trace.shortened_inputs = usize::from(shortened || !query_result.truncated.is_empty());
    let query = query_result
        .vectors
        .first()
        .ok_or_else(|| EngineError::internal("missing query embedding"))?;
    let mut records = (request.record_similarity_percent > 0 && !query.is_empty())
        .then(|| RecordAccumulator::new(query));
    let mut scored = Vec::new();
    // Hold at most one block of cached document vectors in memory. Keep only the
    // leading scored spans across blocks; the source snapshot already defines visibility.
    for block in parts.chunks(64) {
        score_block(
            store,
            request,
            model,
            query,
            block,
            passage_budget,
            &mut trace,
            &mut scored,
            records.as_mut(),
        )
        .await?;
        scored.sort_by(|(a, x), (b, y)| {
            y.total_cmp(x).then_with(|| {
                (
                    &a.evidence.event_id,
                    &a.evidence.part_id,
                    a.evidence.byte_start,
                )
                    .cmp(&(
                        &b.evidence.event_id,
                        &b.evidence.part_id,
                        b.evidence.byte_start,
                    ))
            })
        });
        scored.truncate(request.candidate_limit);
    }
    let partners = if request.related_turns {
        let (members, aux) = related::rank(
            store,
            request,
            &visible,
            model,
            query,
            passage_budget,
            &trace.profile,
        )
        .await?;
        trace.related = Some(aux);
        members
    } else {
        Vec::new()
    };
    Ok(VectorCandidates {
        scored,
        partners,
        trace,
        records: records.map(RecordAccumulator::finish),
    })
}

async fn document_ranges(
    part: &Member,
    header: &str,
    passage_budget: usize,
    model: &ModelRuntimeLease,
    cached_values: Option<usize>,
) -> EngineResult<Vec<std::ops::Range<usize>>> {
    if !part.session_block {
        return ranges(&part.text, passage_budget - header.len());
    }
    // Keep a bounded block whole when its actual tokenized input fits.
    let limit = model.info().max_input_tokens().unwrap_or(usize::MAX);
    let fits = if let Some(values) = cached_values {
        values == model.info().dimension()
    } else if part.text.len() <= limit {
        true
    } else {
        model
            .document_token_count(&part.text)
            .await
            .map_err(ModelError::into_engine_error)?
            .is_some_and(|n| n <= limit)
    };
    if fits {
        Ok(std::iter::once(0..part.text.len()).collect())
    } else {
        ranges(&part.text, limit)
    }
}

#[allow(clippy::too_many_arguments)]
async fn score_block(
    store: &mut HistoryStore,
    request: &HistorySearch,
    model: &ModelRuntimeLease,
    query: &[f32],
    parts: &[Member],
    passage_budget: usize,
    trace: &mut HistoryVectorTrace,
    scored: &mut Vec<(Member, f64)>,
    mut records: Option<&mut RecordAccumulator<'_>>,
) -> EngineResult<()> {
    let keys: Vec<_> = parts.iter().map(Member::key).collect();
    let mut vectors = store.cached_vectors(&request.scope, &trace.profile, &keys)?;
    trace.cached_parts += vectors.len();
    let headers: Vec<_> = parts
        .iter()
        .map(|part| part.embedding_header(passage_budget))
        .collect();
    let mut spans = Vec::with_capacity(parts.len());
    for ((part, key), header) in parts.iter().zip(&keys).zip(&headers) {
        spans.push(
            document_ranges(
                part,
                header,
                passage_budget,
                model,
                vectors.get(key).map(Vec::len),
            )
            .await?,
        );
    }
    let mut missing = Vec::new();
    for (i, part_spans) in spans.iter().enumerate() {
        trace.visible_passages += part_spans.len();
        if !vectors.contains_key(&keys[i]) {
            missing.extend((0..part_spans.len()).map(|j| (i, j)));
        }
    }
    for batch in missing.chunks(model.info().model().max_batch_size().min(128)) {
        let inputs: Vec<_> = batch
            .iter()
            .map(|&(i, j)| {
                vec![Content::Text(
                    request
                        .vector_projection
                        .input(&headers[i], &parts[i].text[spans[i][j].clone()]),
                )]
            })
            .collect();
        if model.info().model().provider() != "local" {
            // A withdrawal may arrive while an earlier remote batch is in flight.
            let revisions: Vec<_> = batch
                .iter()
                .map(|&(i, _)| {
                    (
                        parts[i].evidence.event_id.clone(),
                        parts[i].evidence.revision,
                    )
                })
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            store.verify_revisions(
                &request.scope,
                &request.branch,
                parts[batch[0].0].evidence.snapshot,
                &revisions,
            )?;
        }
        let result = embed_documents(model, &inputs).await?;
        trace.shortened_inputs += result.truncated.len();
        trace.embedded_passages += batch.len();
        let mut completed = Vec::new();
        for (&(i, j), row) in batch.iter().zip(result.vectors) {
            let data = vectors.entry(keys[i].clone()).or_default();
            data.extend(row);
            if j + 1 == spans[i].len() {
                completed.push((keys[i].clone(), data.clone()));
            }
        }
        store.cache_vectors(&request.scope, &trace.profile, &completed)?;
        trace.embedded_parts += completed.len();
    }
    for (i, key) in keys.iter().enumerate() {
        let rows = vectors
            .get(key)
            .ok_or_else(|| EngineError::storage_failure("missing history passage vectors"))?;
        add_scored_passages(&parts[i], &spans[i], rows, model, query, scored)?;
        if let Some(records) = records.as_deref_mut() {
            records.add_part(
                &parts[i].evidence.event_id,
                parts[i].evidence.revision,
                rows,
            );
        }
    }
    Ok(())
}

async fn embed_documents(
    model: &ModelRuntimeLease,
    inputs: &[Vec<Content>],
) -> EngineResult<crate::domain::model::EmbeddingResult> {
    let result = model
        .embed(
            inputs,
            EmbeddingOptions {
                purpose: EmbeddingPurpose::Document,
                ..EmbeddingOptions::default()
            },
            None,
        )
        .await
        .map_err(ModelError::into_engine_error)?;
    if result.vectors.len() != inputs.len()
        || result
            .vectors
            .iter()
            .any(|v| v.len() != model.info().dimension() || v.iter().any(|n| !n.is_finite()))
    {
        return Err(EngineError::internal(
            "invalid history passage embedding shape or value",
        ));
    }
    Ok(result)
}

fn add_scored_passages(
    part: &Member,
    spans: &[std::ops::Range<usize>],
    rows: &[f32],
    model: &ModelRuntimeLease,
    query: &[f32],
    scored: &mut Vec<(Member, f64)>,
) -> EngineResult<()> {
    let dimension = model.info().dimension();
    if rows.len() != spans.len().saturating_mul(dimension) {
        return Err(EngineError::storage_failure(
            "history passage cache shape does not match its source",
        ));
    }
    if part.session_block {
        // On smaller models several safe document inputs can represent one block.
        // Rank by its best span and deliver its single contiguous source range.
        let mut best = None::<f64>;
        for row in rows.chunks_exact(dimension) {
            let score = similarity(model.info().metric(), dimension, query, row)?;
            best = Some(best.map_or(score, |previous| previous.max(score)));
        }
        if let Some(score) = best {
            scored.push((part.clone(), score));
        }
        return Ok(());
    }
    for (span, row) in spans.iter().zip(rows.chunks_exact(dimension)) {
        scored.push((
            part.span(span),
            similarity(model.info().metric(), dimension, query, row)?,
        ));
    }
    Ok(())
}

pub(super) fn similarity(
    metric: EmbeddingMetric,
    dimension: usize,
    query: &[f32],
    document: &[f32],
) -> EngineResult<f64> {
    if query.len() != dimension || document.len() != dimension {
        return Err(EngineError::storage_failure(
            "history embedding dimension does not match its profile",
        ));
    }
    let (mut dot, mut qq, mut dd, mut distance) = (0.0, 0.0, 0.0, 0.0);
    for (&a, &b) in query.iter().zip(document) {
        let (a, b) = (f64::from(a), f64::from(b));
        dot += a * b;
        qq += a * a;
        dd += b * b;
        distance += (a - b) * (a - b);
    }
    let score = match metric {
        EmbeddingMetric::Cosine if qq == 0.0 || dd == 0.0 => 0.0,
        EmbeddingMetric::Cosine => dot / (qq * dd).sqrt(),
        EmbeddingMetric::DotProduct => dot,
        EmbeddingMetric::Euclidean => -distance.sqrt(),
    };
    if score.is_finite() {
        Ok(score)
    } else {
        Err(EngineError::storage_failure(
            "history vector contains a non-finite value",
        ))
    }
}
