//! Local 06:00-game-day pickup and collectible acquisition statistics commands.
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter};

use super::account_state::{read_json, valid_account_key};
use super::utils::{get_app_data_dir, write_atomic};

fn stats_file_path(root: &Path, key: &str) -> Result<PathBuf, String> {
    if key == "default" {
        return Ok(root.join("config/pickup_stats/default.json"));
    }
    if valid_account_key(key) {
        return Ok(root
            .join("config/pickup_stats/CN")
            .join(format!("{}.json", &key[3..])));
    }
    Err("无效的拾取统计账号标识。".into())
}

fn empty_stats(key: &str) -> Value {
    json!({
        "schema_version": 1,
        "scope": "pickup_stats",
        "account_key": key,
        "updated_at": Value::Null,
        "totals": {
            "first_recorded_at": Value::Null,
            "active_days": 0,
            "total_items": 0,
            "unique_items": 0,
            "by_source": {
                "pickup": 0,
                "catch": 0,
                "bug": 0,
                "other": 0,
            },
            "items": {},
        },
        "days": {},
    })
}

fn read_stats_file(path: &Path, key: &str) -> Result<Value, String> {
    let Some(doc) = read_json(path)? else {
        return Ok(empty_stats(key));
    };
    if doc["schema_version"] != 1 || !doc["days"].is_object() {
        return Ok(empty_stats(key));
    }
    Ok(doc)
}

fn collect_stats_keys(root: &Path) -> Vec<String> {
    let mut keys = BTreeSet::new();
    let cn_dir = root.join("config/pickup_stats/CN");
    if let Ok(entries) = std::fs::read_dir(cn_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|v| v.to_str()) != Some("json") {
                continue;
            }
            if let Some(uid) = path.file_stem().and_then(|v| v.to_str()) {
                let key = format!("CN:{uid}");
                if valid_account_key(&key) {
                    keys.insert(key);
                }
            }
        }
    }
    let mut list: Vec<String> = keys.into_iter().collect();
    if list.is_empty() || root.join("config/pickup_stats/default.json").is_file() {
        list.push("default".to_string());
    }
    list
}

fn resolve_key(root: &Path, account_key: Option<String>) -> String {
    let requested = account_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty() && (*k == "default" || valid_account_key(k)))
        .map(str::to_string);
    requested.unwrap_or_else(|| {
        let keys = collect_stats_keys(root);
        keys.into_iter()
            .next()
            .unwrap_or_else(|| "default".to_string())
    })
}

fn build_pickup_stats_response_in(root: &Path, account_key: Option<String>) -> Result<Value, String> {
    let keys = collect_stats_keys(root);
    let selected_key = resolve_key(root, account_key);

    let mut accounts = Vec::new();
    for key in &keys {
        let path = stats_file_path(root, key)?;
        let doc = read_stats_file(&path, key)?;
        let days_count = doc["days"].as_object().map(|d| d.len()).unwrap_or(0);
        let label = key
            .strip_prefix("CN:")
            .map(|uid| format!("UID {uid}"))
            .unwrap_or_else(|| "默认记录".to_string());
        accounts.push(json!({
            "key": key,
            "uid": key.strip_prefix("CN:"),
            "label": label,
            "days_count": days_count,
            "updated_at": doc["updated_at"],
        }));
    }

    let selected_path = stats_file_path(root, &selected_key)?;
    let selected_stats = read_stats_file(&selected_path, &selected_key)?;

    Ok(json!({
        "selected_key": selected_key,
        "accounts": accounts,
        "stats": selected_stats,
    }))
}

pub fn build_pickup_stats_response(account_key: Option<String>) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    build_pickup_stats_response_in(&root, account_key)
}

fn clear_pickup_stats_file_in(root: &Path, account_key: Option<String>) -> Result<Value, String> {
    let selected_key = resolve_key(root, account_key);
    let dir = root.join("config/pickup_stats");
    std::fs::create_dir_all(&dir).map_err(|_| "无法创建拾取统计目录。")?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join("store.lock"))
        .map_err(|_| "无法打开拾取统计锁文件。")?;
    lock.lock().map_err(|_| "无法锁定拾取统计文件。")?;

    let path = stats_file_path(root, &selected_key)?;
    let blank = empty_stats(&selected_key);
    let bytes = serde_json::to_vec_pretty(&blank).map_err(|_| "拾取统计编码失败。")?;
    write_atomic(&path, bytes).map_err(|_| "无法重置拾取统计文件。")?;
    build_pickup_stats_response_in(root, Some(selected_key))
}

pub fn clear_pickup_stats_file(account_key: Option<String>) -> Result<Value, String> {
    let root = get_app_data_dir()?;
    clear_pickup_stats_file_in(&root, account_key)
}

#[tauri::command]
pub async fn get_pickup_stats(account_key: Option<String>) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || build_pickup_stats_response(account_key))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
pub async fn clear_pickup_stats(
    app: AppHandle,
    account_key: Option<String>,
) -> Result<Value, String> {
    let result = tauri::async_runtime::spawn_blocking(move || clear_pickup_stats_file(account_key))
        .await
        .map_err(|error| error.to_string())??;
    let _ = app.emit("pickup-stats-changed", ());
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "maapetit_pickup_stats_test_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn empty_dir_returns_default_blank_ledger() {
        let root = temp_root("empty");
        let res = build_pickup_stats_response_in(&root, None).unwrap();
        assert_eq!(res["selected_key"], "default");
        assert_eq!(res["stats"]["scope"], "pickup_stats");
        assert_eq!(res["stats"]["totals"]["total_items"], 0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn multi_account_read_and_clear_are_isolated() {
        let root = temp_root("isolated");
        let cn_dir = root.join("config/pickup_stats/CN");
        std::fs::create_dir_all(&cn_dir).unwrap();
        let doc_a = json!({
            "schema_version": 1,
            "scope": "pickup_stats",
            "account_key": "CN:100001",
            "updated_at": "2026-12-12T10:00:00+08:00",
            "totals": {
                "first_recorded_at": "2026-12-12T10:00:00+08:00",
                "active_days": 1,
                "total_items": 3,
                "unique_items": 1,
                "by_source": { "pickup": 3, "catch": 0, "bug": 0, "other": 0 },
                "items": { "木头": { "count": 3, "last_acquired_at": "2026-12-12T10:00:00+08:00", "sources": { "pickup": 3 } } }
            },
            "days": {
                "2026-12-12": {
                    "summary": { "total_items": 3, "unique_items": 1, "by_source": { "pickup": 3, "catch": 0, "bug": 0, "other": 0 } },
                    "items": { "木头": { "count": 3, "last_acquired_at": "2026-12-12T10:00:00+08:00", "sources": { "pickup": 3 } } },
                    "events": [{ "name": "木头", "qty": 3, "source": "pickup", "time": "2026-12-12T10:00:00+08:00" }]
                }
            }
        });
        std::fs::write(
            cn_dir.join("100001.json"),
            serde_json::to_vec_pretty(&doc_a).unwrap(),
        )
        .unwrap();
        std::fs::write(
            cn_dir.join("200002.json"),
            serde_json::to_vec_pretty(&empty_stats("CN:200002")).unwrap(),
        )
        .unwrap();

        let res = build_pickup_stats_response_in(&root, Some("CN:100001".to_string())).unwrap();
        assert_eq!(res["selected_key"], "CN:100001");
        assert_eq!(res["stats"]["totals"]["total_items"], 3);
        assert_eq!(res["accounts"].as_array().unwrap().len(), 2);

        let cleared = clear_pickup_stats_file_in(&root, Some("CN:100001".to_string())).unwrap();
        assert_eq!(cleared["stats"]["totals"]["total_items"], 0);
        let _ = std::fs::remove_dir_all(&root);
    }
}
