//! Exercise all three Git revision sources across fresh CLI processes.

use std::{
    error::Error,
    fs,
    process::{Command, Output},
};

use tempfile::TempDir;

struct Repo {
    root: TempDir,
    user: TempDir,
}

impl Repo {
    fn new() -> Self {
        let repo = Self {
            root: TempDir::new().expect("workspace"),
            user: TempDir::new().expect("test home"),
        };
        repo.git(&["init", "-q"]);
        repo
    }

    fn command(&self, executable: &str) -> Command {
        let mut command = Command::new(executable);
        command
            .current_dir(self.root.path())
            .env("HOME", self.user.path())
            .env("USERPROFILE", self.user.path())
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("ZVEC_GREP_HOME", self.user.path().join("runtime"))
            .env("NO_COLOR", "1");
        for key in [
            "GIT_CONFIG_GLOBAL",
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_COMMON_DIR",
            "GIT_INDEX_FILE",
            "ZVEC_GREP_MODE",
            "ZVEC_GREP_EMBEDDING",
        ] {
            command.env_remove(key);
        }
        command
    }

    fn git(&self, args: &[&str]) {
        let output = self
            .command("git")
            .args(["-c", "user.name=Test", "-c", "user.email=test@example.com"])
            .args(args)
            .output()
            .expect("run git");
        assert!(
            output.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn commit(&self, message: &str) {
        self.git(&["add", "-A"]);
        self.git(&["commit", "-qm", message]);
    }

    fn zg(&self, mode: &str, args: &[&str]) -> Output {
        let output = self
            .command(env!("CARGO_BIN_EXE_zg"))
            .args(["--mode", mode])
            .args(args)
            .output()
            .expect("run zg");
        assert!(
            output.status.success(),
            "{mode} {args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        output
    }

    fn search(&self, mode: &str, rev: &str, options: &[&str], backend: &str) -> String {
        let args = [&["--debug", "--rg", "--rev", rev][..], options].concat();
        let output = self.zg(mode, &args);
        let stderr = String::from_utf8(output.stderr).expect("UTF-8 diagnostics");
        let diagnostics = stderr
            .lines()
            .find_map(|line| line.strip_prefix("Diagnostics: "))
            .unwrap_or_else(|| panic!("missing diagnostics: {stderr}"));
        let diagnostics: serde_json::Value =
            serde_json::from_str(diagnostics).expect("diagnostics JSON");
        assert_eq!(
            diagnostics["rg"]["backend"], backend,
            "{mode} {args:?}: {diagnostics}"
        );
        String::from_utf8(output.stdout).expect("UTF-8 results")
    }
}

#[test]
fn revision_search_preserves_paths_and_context_across_sources() -> Result<(), Box<dyn Error>> {
    let repo = Repo::new();
    let root = repo.root.path();
    fs::write(root.join("anchor.txt"), "before A\nneedle A\nafter A\n")?;
    fs::write(root.join("gone.txt"), "needle gone\n")?;
    fs::write(root.join("move me.txt"), "needle shared")?;
    fs::write(root.join("shared.txt"), "needle shared")?;
    repo.commit("base");

    fs::write(root.join("anchor.txt"), "before B\nneedle B\nafter B\n")?;
    fs::remove_file(root.join("gone.txt"))?;
    fs::rename(root.join("move me.txt"), root.join("moved.txt"))?;
    fs::write(root.join("new.txt"), "added\nneedle new\nneedle again\n")?;
    repo.commit("head");
    fs::write(
        root.join("anchor.txt"),
        "dirty\nneedle dirty\nworking tree\n",
    )?;
    fs::write(root.join("untracked.txt"), "needle untracked\n")?;

    let query = ["-F", "-m", "1", "needle"];
    let context = ["-C", "1", "-F", "needle A"];
    let expected = concat!(
        "anchor.txt\n  2: needle B\n\n",
        "moved.txt\n  1: needle shared\n\n",
        "new.txt\n  2: needle new\n\n",
        "shared.txt\n  1: needle shared\n",
    );
    assert_eq!(repo.search("direct", "HEAD", &query, "grep-git"), expected);
    let base = repo.search("server", "HEAD^", &context, "grep-git");
    assert!(base.contains("before A\nneedle A\nafter A"), "{base}");

    repo.zg("server", &["--index", "--rg", "--rev", "HEAD^", "."]);
    for mode in ["direct", "server"] {
        assert_eq!(repo.search(mode, "HEAD^", &context, "grep-index"), base);
        assert_eq!(repo.search(mode, "HEAD", &query, "grep-delta"), expected);
        let updated = repo.search(mode, "HEAD", &["-C", "1", "-F", "needle B"], "grep-delta");
        assert!(updated.contains("before B\nneedle B\nafter B"), "{updated}");
    }

    // The default build target is HEAD, even though the working tree is dirty.
    repo.zg("direct", &["--index", "--rg"]);
    for mode in ["server", "direct"] {
        assert_eq!(repo.search(mode, "HEAD", &query, "grep-index"), expected);
        assert_eq!(repo.search(mode, "HEAD^", &context, "grep-index"), base);
        let local = String::from_utf8(repo.zg(mode, &["--rg", "-F", "needle"]).stdout)?;
        assert!(
            local.contains("needle dirty") && local.contains("needle untracked"),
            "{local}"
        );
    }
    repo.zg("server", &["--index", "--rg", "--drop"]);
    assert_eq!(repo.search("direct", "HEAD", &query, "grep-git"), expected);
    assert!(!root.join(".zvec-grep").exists());
    Ok(())
}

#[test]
fn revision_indexes_respect_explicit_home_and_preserve_trailing_whitespace()
-> Result<(), Box<dyn Error>> {
    let repo = Repo::new();
    fs::write(
        repo.root.path().join("source.txt"),
        "needle \t  \ncontext \t\n",
    )?;
    repo.commit("base");
    let home = repo.user.path().join("custom");
    let home = home.to_str().expect("UTF-8 test home");
    let query = ["--home", home, "-F", "needle"];
    let expected = "source.txt\n  1: needle \t  \n";
    assert_eq!(repo.search("direct", "HEAD", &query, "grep-git"), expected);
    repo.zg("server", &["--index", "--rg", "--home", home]);
    assert_eq!(
        repo.search("direct", "HEAD", &query, "grep-index"),
        expected
    );
    assert_eq!(
        repo.search("server", "HEAD", &["-F", "needle"], "grep-git"),
        expected
    );
    assert_eq!(
        repo.search(
            "server",
            "HEAD",
            &["--home", home, "-A1", "-F", "needle"],
            "grep-index"
        ),
        "source.txt\n  1: needle \t  \ncontext \t\n"
    );
    let local = repo.zg("server", &["--rg", "--home", home, "-F", "needle"]);
    assert_eq!(local.stdout, b"source.txt\n  1: needle\n");
    repo.zg("direct", &["--index", "--rg", "--drop", "--home", home]);
    assert_eq!(repo.search("server", "HEAD", &query, "grep-git"), expected);
    Ok(())
}

#[test]
fn corrupt_cache_is_only_a_miss_and_can_be_rebuilt() -> Result<(), Box<dyn Error>> {
    let repo = Repo::new();
    fs::write(repo.root.path().join("file.txt"), "needle\n")?;
    repo.commit("original");
    let build = ["--index", "--rg"];
    repo.zg("direct", &build);
    let home = repo.user.path().join("runtime/rg-index/v1");
    let dir = fs::read_dir(home)?.next().expect("one repository")?.path();
    let catalog = dir.join("catalog");
    let mut view: serde_json::Value = serde_json::from_slice(&fs::read(&catalog)?)?;
    let pack = dir.join(view[0]["packs"][0].as_str().expect("one pack"));
    fs::write(pack, "broken\n")?;
    fs::write(repo.root.path().join("file.txt"), "changed\n")?;
    let expected = "file.txt\n  1: needle\n";
    assert_eq!(
        repo.search("direct", "HEAD", &["needle"], "grep-git"),
        expected
    );
    repo.zg("server", &build);
    assert_eq!(
        repo.search("server", "HEAD", &["needle"], "grep-index"),
        expected
    );
    view[0]["packs"] = serde_json::json!([]);
    fs::write(&catalog, serde_json::to_vec(&view)?)?;
    assert_eq!(
        repo.search("direct", "HEAD", &["needle"], "grep-git"),
        expected
    );
    repo.zg("direct", &build);
    assert_eq!(
        repo.search("direct", "HEAD", &["needle"], "grep-index"),
        expected
    );
    Ok(())
}

#[test]
fn revision_selection_and_matching_keep_file_boundaries() -> Result<(), Box<dyn Error>> {
    let repo = Repo::new();
    let root = repo.root.path();
    fs::create_dir(root.join("vendor"))?;
    fs::write(root.join("vendor/lib.rs"), "needle library")?;
    fs::write(root.join("visible.rs"), "needle source")?;
    fs::write(root.join(".hidden"), "needle hidden")?;
    fs::write(root.join("a"), "split")?;
    fs::write(root.join("b"), "words")?;
    fs::write(root.join("empty"), "")?;
    repo.commit("files");
    repo.zg("direct", &["--index", "--rg"]);
    fs::remove_file(root.join("visible.rs"))?;
    for (args, expected) in [
        (
            &["-g", "!vendor/", "needle"][..],
            ".hidden\n  1: needle hidden\n\nvisible.rs\n  1: needle source\n",
        ),
        (
            &["-g", "*.rs", "-t", "go", "needle"][..],
            "vendor/lib.rs\n  1: needle library\n\nvisible.rs\n  1: needle source\n",
        ),
        (&["needle", "visible.rs/"][..], "No matches.\n"),
        (&["-F", "splitwords"][..], "No matches.\n"),
        (
            &["^needle s", "visible.rs"][..],
            "visible.rs\n  1: needle source\n",
        ),
    ] {
        assert_eq!(repo.search("direct", "HEAD", args, "grep-index"), expected);
    }
    assert!(
        !repo
            .command(env!("CARGO_BIN_EXE_zg"))
            .args(["--rg", "--rev", "not-a-commit", "-f", "empty"])
            .output()?
            .status
            .success()
    );
    Ok(())
}

#[test]
fn evicting_the_oldest_tree_keeps_shared_blobs_searchable() -> Result<(), Box<dyn Error>> {
    let repo = Repo::new();
    fs::write(repo.root.path().join("shared.txt"), "needle shared\n")?;
    for version in 1..=4 {
        let content = format!("needle version {version}\n");
        fs::write(repo.root.path().join("version.txt"), &content)?;
        repo.commit(&content);
        repo.zg("direct", &["--index", "--rg"]);
    }
    for depth in 0..4 {
        let backend = if depth == 3 {
            "grep-delta"
        } else {
            "grep-index"
        };
        let result = repo.search(
            "server",
            &format!("HEAD~{depth}"),
            &["-F", "needle"],
            backend,
        );
        assert_eq!(
            result,
            format!(
                "shared.txt\n  1: needle shared\n\nversion.txt\n  1: needle version {}\n",
                4 - depth
            )
        );
    }
    Ok(())
}
