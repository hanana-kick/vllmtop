use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;

use crate::docker::{ContainerInfo, LogBackend};
use crate::log::LogEvent;

/// Kills the whole process group when the SparkRun reader is dropped.
#[cfg(unix)]
struct ProcessGroupGuard {
    pid: i32,
    armed: bool,
}

#[cfg(unix)]
impl ProcessGroupGuard {
    fn new(pid: u32) -> Self {
        Self {
            pid: pid as i32,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

#[cfg(unix)]
impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        if self.armed {
            // SAFETY: the child was started in its own process group, so this
            // only signals that group. A negative PID targets the group.
            unsafe {
                libc::kill(-self.pid, libc::SIGKILL);
            }
        }
    }
}

/// Sparkrun CLI invocation settings.
#[derive(Debug, Clone)]
pub struct SparkrunConfig {
    /// Program and optional leading arguments, e.g. `["sparkrun"]` or `["uvx", "sparkrun"]`.
    pub command: Vec<String>,
    /// Comma-separated host list passed to `--hosts`.
    pub hosts: Option<String>,
    /// Saved cluster name passed to `--cluster`.
    pub cluster: Option<String>,
    /// Read every worker/rank source, not only the head.
    pub all_sources: bool,
    /// Initial scrollback per source.
    pub tail: usize,
}

impl Default for SparkrunConfig {
    fn default() -> Self {
        Self {
            command: resolve_command().unwrap_or_default(),
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 100,
        }
    }
}

impl SparkrunConfig {
    /// Whether a workload discovery sweep can be attempted.
    pub fn discovery_enabled(&self) -> bool {
        self.hosts.is_some() || self.cluster.is_some()
    }

    fn command_line(&self) -> String {
        self.command.join(" ")
    }
}

/// Find the installed Sparkrun CLI. Prefer the executable itself, fall back to `uvx sparkrun`.
pub fn resolve_command() -> Option<Vec<String>> {
    if executable_in_path("sparkrun") {
        return Some(vec!["sparkrun".to_string()]);
    }
    if executable_in_path("uvx") {
        return Some(vec!["uvx".to_string(), "sparkrun".to_string()]);
    }
    None
}

fn executable_in_path(name: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| {
        let candidate = dir.join(name);
        candidate.is_file() && is_executable(&candidate)
    })
}

#[cfg(unix)]
fn is_executable(path: &PathBuf) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path)
        .map(|m| m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(path: &PathBuf) -> bool {
    path.is_file()
}

/// Canonical workload ID for a Sparkrun container name, if it is one.
///
/// Sparkrun names containers `<workload_id>_<role>`, where the workload ID is
/// `<namespace>_<16 hex intent>_<12 hex placement>` and the role is `solo`,
/// `head`, `worker` or `node_<rank>`.
pub fn cluster_id_from_container(name: &str) -> Option<String> {
    let stem = name
        .strip_suffix("_solo")
        .or_else(|| name.strip_suffix("_head"))
        .or_else(|| name.strip_suffix("_worker"))
        .or_else(|| {
            name.rsplit_once("_node_")
                .filter(|(_, rank)| !rank.is_empty() && rank.chars().all(|c| c.is_ascii_digit()))
                .map(|(stem, _)| stem)
        })
        .unwrap_or(name);
    let rest = stem.strip_prefix("sparkrun_")?;
    if !is_digest_pair(rest) {
        return None;
    }
    Some(stem.to_string())
}

/// Normalize a user-supplied Sparkrun target to its canonical workload ID.
///
/// Accepts the canonical ID and the full `<intent>_<placement>` digest. Short
/// digests are intentionally rejected: Sparkrun resolves them by metadata
/// lookup, which only succeeds on the controller that launched the workload.
pub fn canonical_target(value: &str) -> Option<String> {
    let value = value.trim();
    if value.is_empty() {
        return None;
    }
    if is_canonical_id(value) {
        return Some(value.to_string());
    }
    if is_digest_pair(value) {
        return Some(format!("sparkrun_{value}"));
    }
    None
}

fn is_canonical_id(value: &str) -> bool {
    let Some(rest) = value.strip_prefix("sparkrun_") else {
        return false;
    };
    is_digest_pair(rest)
}

fn is_digest_pair(value: &str) -> bool {
    let Some((intent, placement)) = value.split_once('_') else {
        return false;
    };
    intent.len() == 16
        && placement.len() == 12
        && intent.chars().all(|c| c.is_ascii_hexdigit())
        && placement.chars().all(|c| c.is_ascii_hexdigit())
}

/// Arguments for `sparkrun logs <target> --follow`.
pub fn logs_args(target: &str, config: &SparkrunConfig) -> Vec<String> {
    let mut args = vec![
        "logs".to_string(),
        target.to_string(),
        "--follow".to_string(),
        "--tail".to_string(),
        config.tail.to_string(),
    ];
    if config.all_sources {
        args.push("--all-sources".to_string());
    }
    if let Some(hosts) = &config.hosts {
        args.push("--hosts".to_string());
        args.push(hosts.clone());
    }
    if let Some(cluster) = &config.cluster {
        args.push("--cluster".to_string());
        args.push(cluster.clone());
    }
    args
}

/// Follow `sparkrun logs` until the process exits or the receiver is dropped.
pub async fn logs_follow(
    target: &str,
    config: &SparkrunConfig,
    tx: mpsc::Sender<LogEvent>,
) -> Result<()> {
    if config.command.is_empty() {
        anyhow::bail!("sparkrun executable not found (install sparkrun or uvx)");
    }
    let mut command = Command::new(&config.command[0]);
    command.args(&config.command[1..]);
    command.args(logs_args(target, config));
    command.stdin(Stdio::null());
    command.stdout(Stdio::piped());
    command.stderr(Stdio::piped());
    command.kill_on_drop(true);
    // Own the reader in its own process group so aborting the task cannot
    // leave an orphaned `sparkrun logs --follow` behind.
    #[cfg(unix)]
    command.process_group(0);

    let mut child = command
        .spawn()
        .with_context(|| format!("spawn {}", config.command_line()))?;
    #[cfg(unix)]
    let mut process_group = ProcessGroupGuard::new(child.id().unwrap_or_default());
    let stdout = child.stdout.take().context("sparkrun stdout pipe")?;
    let stderr = child.stderr.take().context("sparkrun stderr pipe")?;

    let stderr_tx = tx.clone();
    let stderr_task = tokio::spawn(async move {
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if stderr_tx.send(LogEvent::Error(line)).await.is_err() {
                break;
            }
        }
    });

    let mut lines = BufReader::new(stdout).lines();
    loop {
        let line = lines
            .next_line()
            .await
            .context("read sparkrun logs stdout")?;
        let Some(line) = line else {
            break;
        };
        if tx.send(LogEvent::Line(line)).await.is_err() {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Ok(());
        }
    }

    let status = child.wait().await.context("wait for sparkrun logs")?;
    #[cfg(unix)]
    process_group.disarm();
    let _ = stderr_task.await;
    if !status.success() {
        let _ = tx
            .send(LogEvent::Error(format!(
                "sparkrun logs exited with status {}",
                status.code().unwrap_or(-1)
            )))
            .await;
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct StatusReport {
    #[serde(default)]
    groups: BTreeMap<String, StatusGroup>,
    #[serde(default)]
    solo_entries: Vec<SoloEntry>,
}

#[derive(Debug, Deserialize)]
struct StatusGroup {
    #[serde(default)]
    meta: serde_json::Value,
    #[serde(default)]
    containers: Vec<StatusContainer>,
}

#[derive(Debug, Deserialize)]
struct StatusContainer {
    #[serde(default)]
    host: String,
    #[serde(default)]
    status: String,
    #[serde(default)]
    image: String,
}

#[derive(Debug, Deserialize)]
struct SoloEntry {
    workload_id: String,
    #[serde(default)]
    meta: serde_json::Value,
    #[serde(default)]
    host: String,
    #[serde(default)]
    status: String,
    #[serde(default)]
    image: String,
}

/// Discover running Sparkrun workloads through `sparkrun status --json`.
pub async fn list_workloads(config: &SparkrunConfig) -> Result<Vec<ContainerInfo>> {
    if config.command.is_empty() {
        anyhow::bail!("sparkrun executable not found (install sparkrun or uvx)");
    }
    let mut args = vec!["status".to_string(), "--json".to_string()];
    if let Some(hosts) = &config.hosts {
        args.push("--hosts".to_string());
        args.push(hosts.clone());
    }
    if let Some(cluster) = &config.cluster {
        args.push("--cluster".to_string());
        args.push(cluster.clone());
    }

    let output = Command::new(&config.command[0])
        .args(&config.command[1..])
        .args(&args)
        .stdin(Stdio::null())
        .output()
        .await
        .with_context(|| format!("run {}", config.command_line()))?;
    if !output.status.success() {
        anyhow::bail!(
            "sparkrun status failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    let report: StatusReport =
        serde_json::from_slice(&output.stdout).context("parse sparkrun status json")?;
    let mut workloads = Vec::new();

    for (workload_id, group) in report.groups {
        let first = group.containers.first();
        let hosts = group
            .containers
            .iter()
            .map(|c| c.host.as_str())
            .filter(|h| !h.is_empty())
            .collect::<Vec<_>>()
            .join(",");
        workloads.push(workload_entry(
            &workload_id,
            &group.meta,
            first.map(|c| c.status.as_str()).unwrap_or_default(),
            first.map(|c| c.image.as_str()).unwrap_or_default(),
            &hosts,
        ));
    }

    for entry in report.solo_entries {
        workloads.push(workload_entry(
            &entry.workload_id,
            &entry.meta,
            &entry.status,
            &entry.image,
            &entry.host,
        ));
    }

    workloads.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(workloads)
}

fn workload_entry(
    workload_id: &str,
    meta: &serde_json::Value,
    status: &str,
    image: &str,
    hosts: &str,
) -> ContainerInfo {
    let recipe = meta
        .get("recipe")
        .and_then(|v| v.as_str())
        .unwrap_or(workload_id);
    let short = workload_id.strip_prefix("sparkrun_").unwrap_or(workload_id);
    let name = if hosts.is_empty() {
        format!("{recipe} [{short}]")
    } else {
        format!("{recipe} [{short}] @ {hosts}")
    };
    ContainerInfo {
        id: workload_id.to_string(),
        name,
        image: image.to_string(),
        status: status.to_string(),
        state: "running".to_string(),
        created: 0,
        started_at: None,
        ports: String::new(),
        backend: LogBackend::Sparkrun,
        sparkrun_target: Some(workload_id.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_container_name_to_workload_id() {
        let id = "sparkrun_0123456789abcdef_0123456789ab";
        assert_eq!(
            cluster_id_from_container(&format!("{id}_solo")),
            Some(id.to_string())
        );
        assert_eq!(
            cluster_id_from_container(&format!("{id}_node_0")),
            Some(id.to_string())
        );
        assert_eq!(cluster_id_from_container("ordinary-container"), None);
    }

    #[test]
    fn test_canonical_target_accepts_full_forms_only() {
        assert_eq!(
            canonical_target("0123456789abcdef_0123456789ab"),
            Some("sparkrun_0123456789abcdef_0123456789ab".to_string())
        );
        assert_eq!(
            canonical_target("sparkrun_0123456789abcdef_0123456789ab"),
            Some("sparkrun_0123456789abcdef_0123456789ab".to_string())
        );
        assert_eq!(canonical_target("01234567"), None);
        assert_eq!(canonical_target("qwen3-1.7b-vllm"), None);
    }

    #[test]
    fn test_logs_args_include_follow_and_sources() {
        let config = SparkrunConfig {
            command: vec!["sparkrun".to_string()],
            hosts: Some("10.0.0.1,10.0.0.2".to_string()),
            cluster: None,
            all_sources: true,
            tail: 42,
        };
        let args = logs_args("sparkrun_target", &config);
        assert_eq!(args[0], "logs");
        assert!(args.contains(&"--follow".to_string()));
        assert!(args.contains(&"--all-sources".to_string()));
        assert!(args.contains(&"42".to_string()));
        assert!(args.contains(&"10.0.0.1,10.0.0.2".to_string()));
    }

    #[tokio::test]
    async fn test_logs_follow_streams_lines_and_errors() {
        let script = "printf 'first\\nsecond\\n'; printf 'warning\\n' >&2";
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script.to_string()],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();

        let mut lines = Vec::new();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            match event {
                LogEvent::Line(line) => lines.push(line),
                LogEvent::Error(error) => errors.push(error),
            }
        }
        assert_eq!(lines, vec!["first", "second"]);
        assert_eq!(errors, vec!["warning"]);
    }

    #[tokio::test]
    async fn test_logs_follow_reports_nonzero_exit() {
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), "exit 7".to_string()],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();

        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(errors, vec!["sparkrun logs exited with status 7"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_logs_follow_kills_process_group_when_cancelled() {
        let marker =
            std::env::temp_dir().join(format!("vllmtop-sparkrun-group-{}", std::process::id()));
        let _ = std::fs::remove_file(&marker);
        let script = format!(
            "(while true; do sleep 1; done) & child=$!; printf '%s\\n' \"$child\" > '{}'; wait",
            marker.display()
        );
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, _rx) = mpsc::channel(8);
        let task = tokio::spawn(async move { logs_follow("target", &config, tx).await });
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        task.abort();
        let _ = task.await;

        let child_pid = std::fs::read_to_string(&marker)
            .ok()
            .and_then(|value| value.trim().parse::<i32>().ok());
        if let Some(pid) = child_pid {
            for _ in 0..20 {
                if unsafe { libc::kill(pid, 0) } != 0 {
                    let _ = std::fs::remove_file(&marker);
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            }
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
            panic!("sparkrun child process {pid} survived cancellation");
        }
        panic!("sparkrun child pid was not recorded");
    }

    #[tokio::test]
    async fn test_logs_follow_surfaces_spawn_failure() {
        let config = SparkrunConfig {
            command: vec!["definitely-not-a-real-vllmtop-command".to_string()],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, _rx) = mpsc::channel(8);
        let error = logs_follow("target", &config, tx).await.unwrap_err();
        assert!(error.to_string().contains("spawn"));
    }

    #[tokio::test]
    async fn test_logs_follow_requires_command() {
        let config = SparkrunConfig {
            command: Vec::new(),
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, _rx) = mpsc::channel(8);
        let error = logs_follow("target", &config, tx).await.unwrap_err();
        assert!(error.to_string().contains("not found"));
    }

    #[tokio::test]
    async fn test_list_workloads_requires_command() {
        let config = SparkrunConfig {
            command: Vec::new(),
            hosts: Some("10.0.0.1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let error = list_workloads(&config).await.unwrap_err();
        assert!(error.to_string().contains("not found"));
    }

    #[tokio::test]
    async fn test_list_workloads_parses_status_json() {
        let output = r#"{"groups":{},"solo_entries":[{"workload_id":"sparkrun_1111111111111111_222222222222","meta":{"recipe":"solo-recipe"},"host":"10.0.0.2","status":"Up 1 minute","image":"img2"}]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("10.0.0.2".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert_eq!(workloads.len(), 1);
        assert_eq!(workloads[0].backend, LogBackend::Sparkrun);
        assert_eq!(
            workloads[0].sparkrun_target.as_deref(),
            Some("sparkrun_1111111111111111_222222222222")
        );
    }

    #[tokio::test]
    async fn test_list_workloads_parses_group_json() {
        let output = r#"{"groups":{"sparkrun_0123456789abcdef_0123456789ab":{"meta":{"recipe":"qwen3"},"containers":[{"host":"10.0.0.1","role":"head","status":"Up 2 minutes","image":"img"}]}},"solo_entries":[]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("10.0.0.1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert_eq!(workloads.len(), 1);
        assert_eq!(workloads[0].backend, LogBackend::Sparkrun);
        assert_eq!(
            workloads[0].sparkrun_target.as_deref(),
            Some("sparkrun_0123456789abcdef_0123456789ab")
        );
    }

    #[tokio::test]
    async fn test_list_workloads_includes_host_in_name() {
        let output = r#"{"groups":{},"solo_entries":[{"workload_id":"sparkrun_1111111111111111_222222222222","meta":{"recipe":"solo-recipe"},"host":"10.0.0.2","status":"Up 1 minute","image":"img2"}]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("10.0.0.2".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert!(workloads[0].name.contains("solo-recipe"));
        assert!(workloads[0].name.contains("10.0.0.2"));
    }

    #[tokio::test]
    async fn test_list_workloads_accepts_empty_report() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "echo '{\"groups\":{},\"solo_entries\":[]}'".to_string(),
            ],
            hosts: Some("10.0.0.2".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert!(workloads.is_empty());
    }

    #[tokio::test]
    async fn test_list_workloads_reports_invalid_json_after_stderr() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "echo warning >&2; echo not-json".to_string(),
            ],
            hosts: Some("10.0.0.2".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let error = list_workloads(&config).await.unwrap_err();
        assert!(error.to_string().contains("parse sparkrun status json"));
    }

    #[tokio::test]
    async fn test_logs_follow_reads_a_line_without_final_newline() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'partial'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["partial"]);
    }

    #[tokio::test]
    async fn test_logs_follow_reports_read_error() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf '\\377'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, _rx) = mpsc::channel(8);
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            logs_follow("target", &config, tx),
        )
        .await
        .expect("log reader did not finish");
        assert!(
            result
                .as_ref()
                .err()
                .is_some_and(|error| error.to_string().contains("read sparkrun logs stdout")),
            "closed stdout should be reported as a read error: {result:?}"
        );
    }

    #[tokio::test]
    async fn test_logs_follow_reports_stderr_diagnostic() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'sparkrun failed\\n' >&2; exit 1".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(
            errors,
            vec!["sparkrun failed", "sparkrun logs exited with status 1"]
        );
    }

    #[tokio::test]
    async fn test_logs_follow_stops_when_receiver_is_dropped() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "while true; do printf 'line\\n'; sleep 0.01; done".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, rx) = mpsc::channel(1);
        let task = tokio::spawn(async move { logs_follow("target", &config, tx).await });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        drop(rx);
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), task).await;
        assert!(
            result.is_ok(),
            "sparkrun reader did not stop after receiver drop"
        );
    }

    #[tokio::test]
    async fn test_logs_follow_reports_empty_output() {
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), "true".to_string()],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn test_logs_follow_keeps_stdout_and_stderr_separate() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'out\\n'; printf 'err\\n' >&2".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            match event {
                LogEvent::Line(line) => lines.push(line),
                LogEvent::Error(error) => errors.push(error),
            }
        }
        assert_eq!(lines, vec!["out"]);
        assert_eq!(errors, vec!["err"]);
    }

    #[tokio::test]
    async fn test_logs_follow_accepts_command_leading_arguments() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'ok\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["ok"]);
    }

    #[tokio::test]
    async fn test_logs_follow_ignores_blank_lines() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf '\\n\\nvalue\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["", "", "value"]);
    }

    #[tokio::test]
    async fn test_logs_follow_applies_host_and_cluster_arguments() {
        let script = "printf '%s\\n' \"$*\"";
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script.to_string()],
            hosts: Some("10.0.0.1,10.0.0.2".to_string()),
            cluster: Some("lab".to_string()),
            all_sources: false,
            tail: 3,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("--follow"));
        assert!(lines[0].contains("--tail 3"));
        assert!(lines[0].contains("--hosts 10.0.0.1,10.0.0.2"));
        assert!(lines[0].contains("--cluster lab"));
    }

    #[tokio::test]
    async fn test_logs_follow_applies_all_sources_argument() {
        let script = "printf '%s\\n' \"$*\"";
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script.to_string()],
            hosts: None,
            cluster: None,
            all_sources: true,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("--all-sources"));
    }

    #[tokio::test]
    async fn test_logs_follow_passes_target_before_options() {
        let script = "printf '%s\\n' \"$*\"";
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script.to_string()],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("workload-target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("workload-target --follow --tail 0"));
    }

    #[tokio::test]
    async fn test_list_workloads_passes_host_and_cluster_arguments() {
        let script = "printf '%s\\n' \"$*\"";
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script.to_string()],
            hosts: Some("10.0.0.1,10.0.0.2".to_string()),
            cluster: Some("lab".to_string()),
            all_sources: false,
            tail: 0,
        };
        let error = list_workloads(&config).await.unwrap_err();
        assert!(error.to_string().contains("parse sparkrun status json"));
    }

    #[tokio::test]
    async fn test_list_workloads_uses_status_json_arguments() {
        let script = "printf '%s\\n' \"$*\"";
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script.to_string()],
            hosts: Some("10.0.0.1,10.0.0.2".to_string()),
            cluster: Some("lab".to_string()),
            all_sources: false,
            tail: 0,
        };
        let error = list_workloads(&config).await.unwrap_err();
        assert!(error.to_string().contains("parse sparkrun status json"));
    }

    #[tokio::test]
    async fn test_list_workloads_parses_empty_group_metadata() {
        let output = r#"{"groups":{"sparkrun_0123456789abcdef_0123456789ab":{"meta":{},"containers":[]}},"solo_entries":[]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("10.0.0.1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert_eq!(workloads.len(), 1);
        assert_eq!(workloads[0].status, "");
        assert_eq!(workloads[0].image, "");
    }

    #[tokio::test]
    async fn test_list_workloads_uses_group_container_metadata() {
        let output = r#"{"groups":{"sparkrun_0123456789abcdef_0123456789ab":{"meta":{"recipe":"qwen3"},"containers":[{"host":"10.0.0.1","role":"head","status":"Up 2 minutes","image":"img"}]}},"solo_entries":[]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("10.0.0.1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert_eq!(workloads[0].status, "Up 2 minutes");
        assert_eq!(workloads[0].image, "img");
    }

    #[tokio::test]
    async fn test_list_workloads_joins_group_hosts() {
        let output = r#"{"groups":{"sparkrun_0123456789abcdef_0123456789ab":{"meta":{},"containers":[{"host":"10.0.0.1","status":"Up","image":"img"},{"host":"10.0.0.2","status":"Up","image":"img"}]}},"solo_entries":[]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("10.0.0.1,10.0.0.2".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert!(workloads[0].name.contains("10.0.0.1,10.0.0.2"));
    }

    #[tokio::test]
    async fn test_list_workloads_skips_empty_group_hosts() {
        let output = r#"{"groups":{"sparkrun_0123456789abcdef_0123456789ab":{"meta":{},"containers":[{"host":"","status":"Up","image":"img"}]}},"solo_entries":[]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("10.0.0.1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert!(!workloads[0].name.contains('@'));
    }

    #[tokio::test]
    async fn test_list_workloads_accepts_missing_report_fields() {
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), "echo '{}'".to_string()],
            hosts: Some("10.0.0.1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert!(workloads.is_empty());
    }

    #[tokio::test]
    async fn test_list_workloads_reports_spawn_failure() {
        let config = SparkrunConfig {
            command: vec!["definitely-not-a-real-vllmtop-command".to_string()],
            hosts: Some("10.0.0.1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let error = list_workloads(&config).await.unwrap_err();
        assert!(error.to_string().contains("run"));
    }

    #[tokio::test]
    async fn test_list_workloads_sorts_by_name() {
        let output = r#"{"groups":{},"solo_entries":[{"workload_id":"sparkrun_2222222222222222_333333333333","meta":{"recipe":"zeta"},"host":"h2","status":"Up","image":"i"},{"workload_id":"sparkrun_1111111111111111_222222222222","meta":{"recipe":"alpha"},"host":"h1","status":"Up","image":"i"}]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("h1,h2".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert!(workloads[0].name.starts_with("alpha"));
        assert!(workloads[1].name.starts_with("zeta"));
    }

    #[tokio::test]
    async fn test_list_workloads_uses_solo_entry_image_and_status() {
        let output = r#"{"groups":{},"solo_entries":[{"workload_id":"sparkrun_1111111111111111_222222222222","meta":{"recipe":"alpha"},"host":"h1","status":"Up 5 minutes","image":"image-a"}]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("h1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert_eq!(workloads[0].status, "Up 5 minutes");
        assert_eq!(workloads[0].image, "image-a");
    }

    #[tokio::test]
    async fn test_list_workloads_sets_running_state() {
        let output = r#"{"groups":{},"solo_entries":[{"workload_id":"sparkrun_1111111111111111_222222222222","meta":{"recipe":"alpha"},"host":"h1","status":"Up","image":"i"}]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("h1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert_eq!(workloads[0].state, "running");
    }

    #[tokio::test]
    async fn test_list_workloads_sets_workload_id() {
        let output = r#"{"groups":{},"solo_entries":[{"workload_id":"sparkrun_1111111111111111_222222222222","meta":{"recipe":"alpha"},"host":"h1","status":"Up","image":"i"}]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("h1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert_eq!(workloads[0].id, "sparkrun_1111111111111111_222222222222");
    }

    #[tokio::test]
    async fn test_list_workloads_uses_group_workload_id() {
        let output = r#"{"groups":{"sparkrun_0123456789abcdef_0123456789ab":{"meta":{"recipe":"qwen3"},"containers":[]}},"solo_entries":[]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("10.0.0.1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert_eq!(workloads[0].id, "sparkrun_0123456789abcdef_0123456789ab");
    }

    #[tokio::test]
    async fn test_list_workloads_includes_group_and_solo_entries() {
        let output = r#"{"groups":{"sparkrun_0123456789abcdef_0123456789ab":{"meta":{"recipe":"group"},"containers":[]}},"solo_entries":[{"workload_id":"sparkrun_1111111111111111_222222222222","meta":{"recipe":"solo"},"host":"h1","status":"Up","image":"i"}]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("h1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert_eq!(workloads.len(), 2);
    }

    #[tokio::test]
    async fn test_list_workloads_uses_group_recipe_metadata() {
        let output = r#"{"groups":{"sparkrun_0123456789abcdef_0123456789ab":{"meta":{"recipe":"group"},"containers":[]}},"solo_entries":[]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("10.0.0.1".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert!(workloads[0].name.starts_with("group"));
    }

    #[tokio::test]
    async fn test_logs_follow_surfaces_stderr_before_exit_status() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'warning\\n' >&2; exit 2".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(errors.len(), 2);
        assert_eq!(errors[0], "warning");
        assert!(errors[1].contains("status 2"));
    }

    #[tokio::test]
    async fn test_logs_follow_keeps_stdout_lines_after_stderr() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'before\\n'; printf 'warning\\n' >&2; printf 'after\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["before", "after"]);
    }

    #[tokio::test]
    async fn test_logs_follow_preserves_unicode_lines() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf '한글 로그\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["한글 로그"]);
    }

    #[tokio::test]
    async fn test_logs_follow_preserves_source_prefixes() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf '[head] first\\n[worker-0] second\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["[head] first", "[worker-0] second"]);
    }

    #[tokio::test]
    async fn test_logs_follow_streams_lines_as_they_arrive() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'first\\n'; sleep 0.2; printf 'second\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        let task = tokio::spawn(async move { logs_follow("target", &config, tx).await });
        let first = tokio::time::timeout(std::time::Duration::from_millis(100), rx.recv())
            .await
            .expect("first line timed out")
            .unwrap();
        assert_eq!(first, LogEvent::Line("first".to_string()));
        task.abort();
        let _ = task.await;
    }

    #[tokio::test]
    async fn test_logs_follow_streams_stderr_as_it_arrives() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'warning\\n' >&2; sleep 1".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        let task = tokio::spawn(async move { logs_follow("target", &config, tx).await });
        let first = tokio::time::timeout(std::time::Duration::from_millis(100), rx.recv())
            .await
            .expect("stderr line timed out")
            .unwrap();
        assert_eq!(first, LogEvent::Error("warning".to_string()));
        task.abort();
        let _ = task.await;
    }

    #[tokio::test]
    async fn test_logs_follow_does_not_emit_a_partial_line_before_newline() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'part'; sleep 0.2; printf 'ial\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        let task = tokio::spawn(async move { logs_follow("target", &config, tx).await });
        let first = tokio::time::timeout(std::time::Duration::from_millis(100), rx.recv()).await;
        assert!(first.is_err(), "partial line arrived before newline");
        task.abort();
        let _ = task.await;
    }

    #[tokio::test]
    async fn test_logs_follow_emits_the_completed_partial_line() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'part'; sleep 0.2; printf 'ial\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        let task = tokio::spawn(async move { logs_follow("target", &config, tx).await });
        let first = tokio::time::timeout(std::time::Duration::from_secs(1), rx.recv())
            .await
            .expect("completed line timed out")
            .unwrap();
        assert_eq!(first, LogEvent::Line("partial".to_string()));
        task.abort();
        let _ = task.await;
    }

    #[tokio::test]
    async fn test_logs_follow_emits_multiple_lines_in_order() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'one\\ntwo\\nthree\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["one", "two", "three"]);
    }

    #[tokio::test]
    async fn test_logs_follow_emits_lines_without_a_trailing_newline() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'one\\ntwo'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["one", "two"]);
    }

    #[tokio::test]
    async fn test_logs_follow_emits_an_empty_final_line() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf '\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec![""]);
    }

    #[tokio::test]
    async fn test_logs_follow_emits_empty_lines_between_content() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'one\\n\\ntwo\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["one", "", "two"]);
    }

    #[tokio::test]
    async fn test_logs_follow_emits_lines_with_leading_and_trailing_spaces() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf '  padded  \\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["  padded  "]);
    }

    #[tokio::test]
    async fn test_logs_follow_emits_crlf_lines_without_carriage_return() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'windows\\r\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut lines = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Line(line) = event {
                lines.push(line);
            }
        }
        assert_eq!(lines, vec!["windows"]);
    }

    #[tokio::test]
    async fn test_logs_follow_reports_stderr_without_trailing_newline() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'warning' >&2".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(errors, vec!["warning"]);
    }

    #[tokio::test]
    async fn test_logs_follow_reports_multiple_stderr_lines() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'one\\ntwo\\n' >&2".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(errors, vec!["one", "two"]);
    }

    #[tokio::test]
    async fn test_logs_follow_reports_stderr_with_spaces() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf '  warning  \\n' >&2".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(errors, vec!["  warning  "]);
    }

    #[tokio::test]
    async fn test_logs_follow_reports_empty_stderr_line() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf '\\n' >&2".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(errors, vec![""]);
    }

    #[tokio::test]
    async fn test_logs_follow_reports_stderr_unicode() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf '한글 경고\\n' >&2".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(errors, vec!["한글 경고"]);
    }

    #[tokio::test]
    async fn test_logs_follow_reports_stderr_and_stdout_together() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "printf 'out\\n'; printf 'err\\n' >&2; printf 'out2\\n'".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut events = Vec::new();
        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        assert_eq!(events.len(), 3);
        assert!(events.contains(&LogEvent::Line("out".to_string())));
        assert!(events.contains(&LogEvent::Error("err".to_string())));
        assert!(events.contains(&LogEvent::Line("out2".to_string())));
    }

    #[tokio::test]
    async fn test_logs_follow_reports_child_exit_code() {
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), "exit 9".to_string()],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(errors, vec!["sparkrun logs exited with status 9"]);
    }

    #[tokio::test]
    async fn test_logs_follow_reports_signal_exit_without_code() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "kill -TERM $$".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(errors, vec!["sparkrun logs exited with status -1"]);
    }

    #[tokio::test]
    async fn test_logs_follow_reports_signal_exit_with_code() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "kill -TERM $$".to_string(),
            ],
            hosts: None,
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let (tx, mut rx) = mpsc::channel(8);
        logs_follow("target", &config, tx).await.unwrap();
        let mut errors = Vec::new();
        while let Ok(event) = rx.try_recv() {
            if let LogEvent::Error(error) = event {
                errors.push(error);
            }
        }
        assert_eq!(errors.len(), 1);
    }

    #[tokio::test]
    async fn test_list_workloads_uses_workload_id_without_recipe_metadata() {
        let output = r#"{"groups":{},"solo_entries":[{"workload_id":"sparkrun_1111111111111111_222222222222","meta":{},"host":"10.0.0.2","status":"Up 1 minute","image":"img2"}]}"#;
        let script = format!("cat <<'JSON'\n{}\nJSON", output);
        let config = SparkrunConfig {
            command: vec!["sh".to_string(), "-c".to_string(), script],
            hosts: Some("10.0.0.2".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let workloads = list_workloads(&config).await.unwrap();
        assert!(workloads[0]
            .name
            .contains("sparkrun_1111111111111111_222222222222"));
    }

    #[tokio::test]
    async fn test_list_workloads_reports_invalid_json() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "echo not-json".to_string(),
            ],
            hosts: Some("10.0.0.2".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let error = list_workloads(&config).await.unwrap_err();
        assert!(error.to_string().contains("parse sparkrun status json"));
    }

    #[tokio::test]
    async fn test_list_workloads_reports_command_failure() {
        let config = SparkrunConfig {
            command: vec![
                "sh".to_string(),
                "-c".to_string(),
                "echo failed >&2; exit 4".to_string(),
            ],
            hosts: Some("10.0.0.2".to_string()),
            cluster: None,
            all_sources: false,
            tail: 0,
        };
        let error = list_workloads(&config).await.unwrap_err();
        assert!(error.to_string().contains("failed"));
    }

    #[test]
    fn test_status_report_parses_groups_and_solo() {
        let json = r#"{
            "groups": {
                "sparkrun_0123456789abcdef_0123456789ab": {
                    "meta": {"recipe": "qwen3"},
                    "containers": [{"host": "10.0.0.1", "role": "head", "status": "Up 2 minutes", "image": "img"}]
                }
            },
            "solo_entries": [{
                "workload_id": "sparkrun_1111111111111111_222222222222",
                "meta": {"recipe": "solo-recipe"},
                "host": "10.0.0.2", "status": "Up 1 minute", "image": "img2"
            }]
        }"#;
        let report: StatusReport = serde_json::from_str(json).unwrap();
        assert_eq!(report.groups.len(), 1);
        assert_eq!(report.solo_entries.len(), 1);
        assert_eq!(
            report.groups["sparkrun_0123456789abcdef_0123456789ab"].meta["recipe"],
            "qwen3"
        );
    }
}
