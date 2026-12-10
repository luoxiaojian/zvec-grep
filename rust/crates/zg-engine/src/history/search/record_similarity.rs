//! Pool passage vectors per visible event revision while their original cache block is resident.
use std::collections::BTreeMap;

pub(super) type RecordScores = BTreeMap<String, (i64, f64)>;

pub(super) struct RecordAccumulator<'a> {
    query: &'a [f32],
    query_norm: f64,
    current: Option<(String, i64)>,
    sum: Vec<f64>,
    scores: RecordScores,
}

fn norm(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|x| f64::from(*x).powi(2))
        .sum::<f64>()
        .sqrt()
}

impl<'a> RecordAccumulator<'a> {
    pub fn new(query: &'a [f32]) -> Self {
        Self {
            query,
            query_norm: norm(query),
            current: None,
            sum: vec![0.; query.len()],
            scores: RecordScores::new(),
        }
    }

    /// Parts arrive in visible message order. One event may span several cache batches.
    pub fn add_part(&mut self, event_id: &str, revision: i64, vectors: &[f32]) {
        if !self
            .current
            .as_ref()
            .is_some_and(|(e, r)| e == event_id && *r == revision)
        {
            self.flush();
            self.current = Some((event_id.to_string(), revision));
        }
        for passage in vectors.chunks_exact(self.query.len()) {
            let len = norm(passage);
            if len > 0.0 {
                for (sum, value) in self.sum.iter_mut().zip(passage) {
                    *sum += f64::from(*value) / len;
                }
            }
        }
    }

    fn flush(&mut self) {
        if let Some((event_id, revision)) = self.current.take() {
            // Unit-normalizing the sum is equivalent to unit-normalizing its mean.
            let denom = self.sum.iter().map(|x| x * x).sum::<f64>().sqrt() * self.query_norm;
            if denom > 0.0 {
                let dot = self
                    .sum
                    .iter()
                    .zip(self.query)
                    .map(|(s, q)| s * f64::from(*q))
                    .sum::<f64>();
                self.scores.insert(event_id, (revision, dot / denom));
            }
            self.sum.fill(0.);
        }
    }

    pub fn finish(mut self) -> RecordScores {
        self.flush();
        self.scores
    }
}
