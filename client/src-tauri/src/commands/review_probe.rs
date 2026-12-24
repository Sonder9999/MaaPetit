//! Temporary local PR Review probe runner (dev/review-release only; not for upstream PRs).
use maapetit_storage::get_app_data_dir;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

fn resolve_python_executable() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let embedded = dir.join("python").join("python.exe");
            if embedded.is_file() {
                return Some(embedded);
            }
            // Dev mode fallback: repo .venv
            for ancestor in dir.ancestors().take(6) {
                let venv_py = ancestor.join(".venv").join("Scripts").join("python.exe");
                if venv_py.is_file() {
                    return Some(venv_py);
                }
            }
        }
    }
    None
}

#[tauri::command]
pub async fn run_map_review_probe(mode: String) -> Result<Value, String> {
    let data_dir = get_app_data_dir()?;
    let mode_arg = mode.trim().to_string();
    let data_dir_str = data_dir.to_string_lossy().to_string();

    tauri::async_runtime::spawn_blocking(move || {
        let py = resolve_python_executable()
            .ok_or_else(|| "未找到内置 python/python.exe 或开发 .venv".to_string())?;
        let mut cmd = Command::new(&py);
        cmd.args([
            "-B",
            "-m",
            "maapetit.agent.navigation.review_probe",
            &mode_arg,
            &data_dir_str,
        ])
        .env("PYTHONUTF8", "1");

        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let maafw = dir.join("maafw");
                if maafw.is_dir() {
                    cmd.env("MAAFW_BINARY_PATH", maafw);
                }
                cmd.current_dir(dir);
            }
        }

        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let output = cmd
            .output()
            .map_err(|e| format!("启动 Review 探针失败: {e}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        if stdout.is_empty() {
            return Ok(json!({
                "ok": false,
                "mode": mode_arg,
                "summary": format!("探针无输出 (exit={:?}): {}", output.status.code(), stderr),
                "metrics": {}
            }));
        }
        serde_json::from_str::<Value>(&stdout).map_err(|e| {
            format!("解析探针输出失败: {e}; stdout={stdout}; stderr={stderr}")
        })
    })
    .await
    .map_err(|e| format!("Review 任务线程异常: {e}"))?
}
