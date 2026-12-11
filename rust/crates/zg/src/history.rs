//! JSON host interface. The resident and in-process paths execute the same operation.
use std::error::Error;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use zg_cli::{ClientMode, HistoryAction};
use zg_daemon_protocol::{DaemonCommand, DaemonReply};
use zg_engine::history::{
    HistoryOperation, HistoryOptions,
    types::{EventEnvelope, EvidenceRef},
};

#[derive(Deserialize)]
#[serde(untagged)]
enum Batch {
    One(Box<EventEnvelope>),
    Many(Vec<EventEnvelope>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GetInput {
    scope: String,
    branch: String,
    event_id: String,
    as_of_seq: Option<i64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadInput {
    scope: String,
    branch: String,
    evidence: EvidenceRef,
}

impl Batch {
    fn into_events(self) -> Vec<EventEnvelope> {
        match self {
            Self::One(event) => vec![*event],
            Self::Many(events) => events,
        }
    }
}

pub(super) async fn execute(
    action: HistoryAction,
    root: PathBuf,
    mode: ClientMode,
    home: Option<PathBuf>,
) -> Result<(), Box<dyn Error>> {
    let server_home = if super::use_server(mode, home.as_deref()).await? {
        Some(zg_daemon::resolve_home(home)?)
    } else {
        None
    };
    let engine = zg_engine::ZvecGrep::new();
    let result = run(action, &root, server_home.as_deref(), &engine).await;
    engine.close();
    result
}

async fn run(
    action: HistoryAction,
    root: &Path,
    home: Option<&Path>,
    engine: &zg_engine::ZvecGrep,
) -> Result<(), Box<dyn Error>> {
    let input = io::stdin().lock();
    if action == HistoryAction::Stream {
        // Each JSON document is an independent transaction. A running producer can wait
        // for its flushed receipt before submitting the next event or searching elsewhere.
        for batch in serde_json::Deserializer::from_reader(input).into_iter::<Batch>() {
            send(
                HistoryOperation::Apply(batch?.into_events()),
                root,
                home,
                engine,
            )
            .await?;
        }
        return Ok(());
    }
    let operation = match action {
        HistoryAction::Apply => {
            HistoryOperation::Apply(serde_json::from_reader::<_, Batch>(input)?.into_events())
        }
        HistoryAction::ApplySession => {
            HistoryOperation::ApplySession(serde_json::from_reader(input)?)
        }
        HistoryAction::Get => {
            let GetInput {
                scope,
                branch,
                event_id,
                as_of_seq,
            } = serde_json::from_reader(input)?;
            HistoryOperation::Get {
                scope,
                branch,
                event_id,
                as_of_seq,
            }
        }
        HistoryAction::Context => HistoryOperation::Context(serde_json::from_reader(input)?),
        HistoryAction::Search => HistoryOperation::Search(serde_json::from_reader(input)?),
        HistoryAction::Read => {
            let ReadInput {
                scope,
                branch,
                evidence,
            } = serde_json::from_reader(input)?;
            HistoryOperation::Read {
                scope,
                branch,
                evidence,
            }
        }
        HistoryAction::Stream => unreachable!("stream handled above"),
    };
    send(operation, root, home, engine).await
}

async fn send(
    operation: HistoryOperation,
    root: &Path,
    home: Option<&Path>,
    engine: &zg_engine::ZvecGrep,
) -> Result<(), Box<dyn Error>> {
    let options = HistoryOptions {
        root: root.to_owned(),
        operation,
    };
    let reply = if let Some(home) = home {
        let DaemonReply::History(reply) =
            zg_daemon::execute_command(home, DaemonCommand::History(options)).await?
        else {
            return Err(super::protocol_mismatch("history"));
        };
        reply
    } else {
        engine.history(options).await?
    };
    let mut output = io::stdout().lock();
    serde_json::to_writer(&mut output, &reply)?;
    writeln!(output)?;
    output.flush()?;
    Ok(())
}
