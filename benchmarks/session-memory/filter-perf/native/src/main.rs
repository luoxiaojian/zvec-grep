//! Direct SDK/SQL control for the filtered LoCoMo history query.
//! Times result materialization through (event, revision). Validation, statistics,
//! temporary copies, SDK initialization and JSON output run outside the timer.
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OpenFlags, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use zvec_rust::{Collection, CollectionOptions, SearchQuery};

const LIMIT: i32 = 512;
const SQL: &str = "SELECT event,revision FROM revisions
 WHERE scope=?1 AND branch=?2 AND seq<=?3 AND session_instance=?4 AND role=?5 AND actor=?6
 LIMIT 512";
const HELP: &str = "filter-scalar-bench --sqlite EVENTS.SQLITE --zvec EVENTS.ZVEC --request QUERY.JSON --out NEW.JSON [--warmup 3] [--repeats 25]
Measures the native revision filter for the frozen LoCoMo case on disposable copies.
Repeats use the same process and OS cache. Each sample checks the nine source IDs.
Warm samples keep a handle open; reopen samples include open, query and close.";

#[derive(Deserialize)]
struct Filter {
    session_instance: String,
    role: String,
    actor: String,
}
#[derive(Deserialize)]
struct Request {
    scope: String,
    branch: String,
    filter: Filter,
    as_of_seq: Option<i64>,
}

struct Args {
    sqlite: PathBuf,
    zvec: PathBuf,
    request: PathBuf,
    out: PathBuf,
    warmup: usize,
    repeats: usize,
}

fn arguments() -> Result<Option<Args>> {
    let mut a = pico_args::Arguments::from_env();
    if a.contains(["-h", "--help"]) {
        println!("{HELP}");
        return Ok(None);
    }
    let args = Args {
        sqlite: a.value_from_str("--sqlite")?,
        zvec: a.value_from_str("--zvec")?,
        request: a.value_from_str("--request")?,
        out: a.value_from_str("--out")?,
        warmup: a.opt_value_from_str("--warmup")?.unwrap_or(3),
        repeats: a.opt_value_from_str("--repeats")?.unwrap_or(25),
    };
    ensure!(a.finish().is_empty(), "unexpected arguments; see --help");
    ensure!(
        args.repeats > 0 && args.warmup.checked_add(args.repeats).is_some(),
        "invalid sample count"
    );
    ensure!(
        !args.out.try_exists()?,
        "output already exists: {}",
        args.out.display()
    );
    Ok(Some(args))
}

// The benchmark takes an offline collection directory. RW open may update
// bookkeeping. Never pass the supplied directory to the SDK.
fn copy_collection(src: &Path, dest: &Path) -> Result<()> {
    fs::create_dir(dest)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let target = dest.join(entry.file_name());
        if ty.is_dir() {
            copy_collection(&entry.path(), &target)?;
        } else {
            ensure!(ty.is_file(), "expected a regular collection file");
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn sqlite(path: &Path) -> Result<Connection> {
    Ok(Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?)
}

type Key = (String, i64);
struct Case {
    request: Request,
    snapshot: i64,
    expr: String,
    expected: Vec<Key>,
}

fn inspect_case(path: &Path, request: Request) -> Result<(Case, Value)> {
    let c = sqlite(path)?;
    let head = c.query_row(
        "SELECT head FROM scopes WHERE scope=?1",
        [&request.scope],
        |r| r.get::<_, i64>(0),
    )?;
    let snapshot = request.as_of_seq.unwrap_or(head);
    let (scope, branch, f) = (&request.scope, &request.branch, &request.filter);
    ensure!(
        (
            scope.as_str(),
            branch.as_str(),
            f.session_instance.as_str(),
            f.role.as_str(),
            f.actor.as_str(),
            snapshot
        ) == (
            "locomo-0",
            "main",
            "s000001",
            "participant",
            "Caroline",
            419
        ),
        "expected the archived LoCoMo case 7 request"
    );
    // The raw revision predicate equals the visible revision predicate for this
    // snapshot only: all 419 source events are live, unique revision 1 on main.
    let (rows, events, unchanged): (i64,i64,i64)=c.query_row(
        "SELECT count(*),count(distinct r.event),sum(r.branch='main' AND r.revision=1 AND e.hidden=0 AND r.seq<=?2)
         FROM revisions r JOIN events e USING(scope,event) WHERE r.scope=?1", params![scope,snapshot],
         |r|Ok((r.get(0)?,r.get(1)?,r.get(2)?)))?;
    ensure!(
        (rows, events, unchanged) == (419, 419, 419),
        "source lineage or visibility differs from archived fixture"
    );
    let expected = (0..=8)
        .map(|i| (format!("s000001-m{:06}", 2 * i), 1))
        .collect::<Vec<_>>();
    let expr = format!(
        "scope = '{scope}' AND kind = 'revision' AND (branch = '{branch}' AND seq <= {snapshot}) AND session_instance = '{}' AND role = '{}' AND actor = '{}'",
        f.session_instance, f.role, f.actor
    );
    let mut explain = c.prepare(&format!("EXPLAIN QUERY PLAN {SQL}"))?;
    let plan: Vec<String> = explain
        .query_map(
            params![scope, branch, snapshot, f.session_instance, f.role, f.actor],
            |r| r.get(3),
        )?
        .collect::<rusqlite::Result<_>>()?;
    let schema:Vec<String>=c.prepare("SELECT sql FROM sqlite_schema WHERE tbl_name='revisions' AND sql IS NOT NULL ORDER BY name")?
        .query_map([],|row|row.get(0))?.collect::<rusqlite::Result<_>>()?;
    let meta = json!({"engine_version":rusqlite::version(),"query_plan":plan,"schema":schema,"scope_revision_rows":rows});
    Ok((
        Case {
            request,
            snapshot,
            expr,
            expected,
        },
        meta,
    ))
}

#[derive(Clone, Copy)]
enum Arm {
    Sqlite,
    ZvecReadOnly,
    ZvecReadWrite,
}
impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Sqlite => "sqlite_ro",
            Self::ZvecReadOnly => "zvec_ro",
            Self::ZvecReadWrite => "zvec_rw",
        }
    }
}

struct Fixtures {
    sqlite: PathBuf,
    ro: PathBuf,
    rw: PathBuf,
}
enum Handle {
    Sqlite(Connection),
    Zvec(Collection),
}
impl Handle {
    fn open(arm: Arm, fixtures: &Fixtures) -> Result<Self> {
        if matches!(arm, Arm::Sqlite) {
            return Ok(Self::Sqlite(sqlite(&fixtures.sqlite)?));
        }
        let read_only = matches!(arm, Arm::ZvecReadOnly);
        let mut options = CollectionOptions::new()?;
        options.set_read_only(read_only)?;
        let path = if read_only {
            &fixtures.ro
        } else {
            &fixtures.rw
        };
        Ok(Self::Zvec(Collection::open(
            path.to_str().context("non-UTF8 fixture path")?,
            Some(&options),
        )?))
    }
    fn select(&self, case: &Case) -> Result<Vec<Key>> {
        match self {
            Self::Sqlite(db) => {
                let req = &case.request;
                let f = &req.filter;
                let mut stmt = db.prepare(SQL)?;
                Ok(stmt
                    .query_map(
                        params![
                            req.scope,
                            req.branch,
                            case.snapshot,
                            f.session_instance,
                            f.role,
                            f.actor
                        ],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )?
                    .collect::<rusqlite::Result<_>>()?)
            }
            Self::Zvec(db) => {
                let mut q = SearchQuery::scalar(LIMIT)?;
                q.set_filter(&case.expr)?;
                q.set_output_fields(&["event", "revision"])?;
                q.set_include_vector(false)?;
                db.query(&q)?
                    .into_iter()
                    .map(|doc| {
                        Ok((
                            doc.get_string("event")?.context("missing event")?,
                            doc.get_i64("revision")?.context("missing revision")?,
                        ))
                    })
                    .collect()
            }
        }
    }
    fn close(self) -> Result<()> {
        match self {
            Self::Sqlite(db) => db.close().map_err(|(_, err)| err.into()),
            Self::Zvec(db) => Ok(db.try_close()?),
        }
    }
}

fn validate(mut actual: Vec<Key>, case: &Case) -> Result<()> {
    actual.sort_unstable();
    ensure!(
        actual == case.expected,
        "unexpected native results: {actual:?}"
    );
    Ok(())
}
fn us(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e6
}

#[derive(Serialize)]
struct Sample {
    iteration: usize,
    arm: &'static str,
    phase: &'static str,
    open_us: f64,
    query_us: f64,
    close_us: f64,
    total_us: f64,
}
fn measure(args: &Args, fixtures: &Fixtures, case: &Case) -> Result<Vec<Sample>> {
    let arms = [Arm::Sqlite, Arm::ZvecReadOnly, Arm::ZvecReadWrite];
    let mut samples = Vec::new();
    for warm in [true, false] {
        let held = if warm {
            arms.iter()
                .map(|arm| Handle::open(*arm, fixtures))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        for n in 0..args.warmup + args.repeats {
            // Rotate the three backends in each matched trial.
            for p in 0..arms.len() {
                let idx = (n + p) % arms.len();
                let arm = arms[idx];
                let start = Instant::now();
                let (keys, open_us, query_us, close_us) = if warm {
                    let keys = held[idx].select(case)?;
                    (keys, 0., us(start), 0.)
                } else {
                    let handle = Handle::open(arm, fixtures)?;
                    let opened = Instant::now();
                    let keys = handle.select(case)?;
                    let selected = Instant::now();
                    handle.close()?;
                    (
                        keys,
                        (opened - start).as_secs_f64() * 1e6,
                        (selected - opened).as_secs_f64() * 1e6,
                        us(selected),
                    )
                };
                let total_us = us(start);
                validate(keys, case)?;
                if n >= args.warmup {
                    samples.push(Sample {
                        iteration: n - args.warmup,
                        arm: arm.name(),
                        phase: if warm { "held" } else { "reopen" },
                        open_us,
                        query_us,
                        close_us,
                        total_us,
                    });
                }
            }
        }
        for h in held {
            h.close()?
        }
    }
    Ok(samples)
}

fn summary(values: impl Iterator<Item = f64>) -> Value {
    let mut v = values.collect::<Vec<_>>();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let mid = n / 2;
    let median = if n % 2 == 0 {
        (v[mid - 1] + v[mid]) * 0.5
    } else {
        v[mid]
    };
    json!({"n":n,"min":v[0],"median":median,"p95_nearest_rank":v[(n*95).div_ceil(100)-1],"max":v[n-1]})
}
fn run(args: &Args) -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let fixtures = Fixtures {
        sqlite: tmp.path().join("events.sqlite"),
        ro: tmp.path().join("read-only"),
        rw: tmp.path().join("read-write"),
    };
    // The supplied SQLite fixture is the archived rollback-journal snapshot. An
    // active WAL must be snapshotted by the caller before using this program.
    for suffix in ["-wal", "-journal"] {
        let mut p = args.sqlite.as_os_str().to_os_string();
        p.push(suffix);
        ensure!(
            !Path::new(&p).try_exists()?,
            "expected a closed SQLite snapshot"
        );
    }
    fs::copy(&args.sqlite, &fixtures.sqlite)?;
    copy_collection(&args.zvec, &fixtures.ro)?;
    copy_collection(&args.zvec, &fixtures.rw)?;
    let (case, sqlite_meta) = inspect_case(
        &fixtures.sqlite,
        serde_json::from_reader(fs::File::open(&args.request)?)?,
    )?;
    let init = Instant::now();
    zvec_rust::initialize(None)?;
    let init_us = us(init);
    let Handle::Zvec(collection) = Handle::open(Arm::ZvecReadOnly, &fixtures)? else {
        unreachable!()
    };
    let schema = collection.schema()?;
    let indexed = [
        "scope",
        "kind",
        "branch",
        "seq",
        "session_instance",
        "role",
        "actor",
    ]
    .map(|f| (f, schema.has_index(f)));
    ensure!(
        indexed.iter().all(|(_, has_index)| *has_index),
        "fixture is missing scalar indexes"
    );
    let zvec_meta = json!({"sdk_crate":"zvec-rust 0.8.1","schema":schema.name(),"document_count":collection.stats()?.doc_count,"declared_indexes":indexed,"sdk_init_us":init_us});
    collection.try_close()?;
    let samples = measure(args, &fixtures, &case)?;
    let mut distributions = json!({});
    for arm in [Arm::Sqlite, Arm::ZvecReadOnly, Arm::ZvecReadWrite] {
        for phase in ["held", "reopen"] {
            let selected = || {
                samples
                    .iter()
                    .filter(|r| r.arm == arm.name() && r.phase == phase)
            };
            distributions[arm.name()][phase] = json!({
                "open_us":summary(selected().map(|r|r.open_us)),
                "query_us":summary(selected().map(|r|r.query_us)),
                "close_us":summary(selected().map(|r|r.close_us)),
                "total_us":summary(selected().map(|r|r.total_us))});
        }
    }
    let result = json!({"unit":"microseconds","warmup_each_arm_and_phase":args.warmup,
        "repeats_each_arm_and_phase":args.repeats,"process":"one process, shared warm OS cache, three rotated arms; init/fixture copies/validation outside timers",
        "projection":["event","revision"],"row_limit":LIMIT,"sql":SQL,"zvec_filter":case.expr,"expected_keys_checked_each_call":case.expected,
        "sqlite":sqlite_meta,"zvec":zvec_meta,"statistics":distributions,"samples":samples});
    let f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args.out)?;
    serde_json::to_writer_pretty(f, &result)?;
    println!("{}", serde_json::to_string_pretty(&distributions)?);
    Ok(())
}

fn main() -> Result<()> {
    if let Some(args) = arguments()? {
        run(&args)?
    }
    Ok(())
}
