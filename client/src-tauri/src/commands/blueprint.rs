//! 蓝图施工与土建标记 Tauri 命令及独立置顶迷你施工悬浮窗管理

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, LogicalSize, Manager, WebviewUrl, WebviewWindow};

use crate::blueprint::cache_reader::{discover_cache_sets, load_live_cache, KNOWN_BTID_LAYERS};
use crate::blueprint::diff_engine::{compute_diff, compute_save_delta, detect_max_elevation_layer};
use crate::blueprint::models::{
    BlueprintDiffResult, BlueprintGrid, DiscoveredCacheSet, MapKey, SavePulseDelta,
};
use crate::blueprint::petitmaker_v3::{export_petitmaker_v3_json, parse_petitmaker_v3_json};

pub const BLUEPRINT_OVERLAY_LABEL: &str = "blueprint-overlay";
const PERSIST_FILENAME: &str = "blueprint_guide.json";
const WATCH_POLL_MS: u64 = 750;
const DEBOUNCE_TICKS: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlueprintOverlayConfig {
    pub open: bool,
    pub opacity: f64,
    pub click_through: bool,
    pub width: f64,
    pub height: f64,
    pub layer_mode: String,
    pub view_mode: String,
}

impl Default for BlueprintOverlayConfig {
    fn default() -> Self {
        Self {
            open: false,
            opacity: 0.88,
            click_through: false,
            width: 380.0,
            height: 360.0,
            layer_mode: "overview".to_string(),
            view_mode: "diff".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct PersistedBlueprintConfig {
    #[serde(default)]
    risk_acknowledged: bool,
    #[serde(default)]
    custom_cache_dir: Option<String>,
    /// 按蓝图名称/模板键保存用户手动勾选的已完成区块 zone_key 列表
    #[serde(default)]
    manual_done_zones: HashMap<String, Vec<String>>,
    #[serde(default)]
    overlay: BlueprintOverlayConfig,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BlueprintSnapshotResponse {
    pub risk_acknowledged: bool,
    pub custom_cache_dir: Option<String>,
    pub watching: bool,
    pub watched_uid: Option<String>,
    pub watched_map_prefix: Option<String>,
    pub live_grid: Option<BlueprintGrid>,
    pub live_uid: Option<String>,
    pub live_map_prefix: Option<String>,
    pub live_synced_at: Option<String>,
    pub live_layer_count: usize,
    pub ublk_skipped: bool,
    pub target_grid: Option<BlueprintGrid>,
    pub diff: Option<BlueprintDiffResult>,
    pub save_pulse: Option<SavePulseDelta>,
    pub max_elevation_layer: u8,
    pub overlay: BlueprintOverlayConfig,
}

struct BlueprintRuntimeState {
    persisted: PersistedBlueprintConfig,
    loaded_from_disk: bool,
    live_grid: Option<BlueprintGrid>,
    live_uid: Option<String>,
    live_map_prefix: Option<String>,
    live_synced_at: Option<String>,
    live_layer_count: usize,
    ublk_skipped: bool,
    target_grid: Option<BlueprintGrid>,
    diff: Option<BlueprintDiffResult>,
    save_pulse: Option<SavePulseDelta>,
    watching: bool,
    watched_uid: Option<String>,
    watched_map_prefix: Option<String>,
    watch_stop: Option<Arc<AtomicBool>>,
    overlay_tracker_stop: Option<Arc<AtomicBool>>,
}

impl Default for BlueprintRuntimeState {
    fn default() -> Self {
        Self {
            persisted: PersistedBlueprintConfig::default(),
            loaded_from_disk: false,
            live_grid: None,
            live_uid: None,
            live_map_prefix: None,
            live_synced_at: None,
            live_layer_count: 0,
            ublk_skipped: false,
            target_grid: None,
            diff: None,
            save_pulse: None,
            watching: false,
            watched_uid: None,
            watched_map_prefix: None,
            watch_stop: None,
            overlay_tracker_stop: None,
        }
    }
}

static BLUEPRINT_STATE: OnceLock<Mutex<BlueprintRuntimeState>> = OnceLock::new();

fn state_lock() -> &'static Mutex<BlueprintRuntimeState> {
    BLUEPRINT_STATE.get_or_init(|| Mutex::new(BlueprintRuntimeState::default()))
}

fn persist_path() -> Option<PathBuf> {
    super::utils::get_app_data_dir()
        .ok()
        .map(|d| d.join("config").join(PERSIST_FILENAME))
}

fn ensure_loaded(st: &mut BlueprintRuntimeState) {
    if st.loaded_from_disk {
        return;
    }
    st.loaded_from_disk = true;
    let Some(path) = persist_path() else {
        return;
    };
    if let Ok(text) = fs::read_to_string(&path) {
        if let Ok(cfg) = serde_json::from_str::<PersistedBlueprintConfig>(&text) {
            st.persisted = cfg;
            // 启动时不自动恢复打开或锁定穿透状态，避免意外弹窗或无法点击
            st.persisted.overlay.open = false;
            st.persisted.overlay.click_through = false;
        }
    }
}

fn save_persisted(cfg: &PersistedBlueprintConfig) {
    let Some(path) = persist_path() else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string_pretty(cfg) {
        let _ = fs::write(path, text);
    }
}

fn target_storage_key(target: &BlueprintGrid) -> String {
    format!(
        "{}:{}x{}:{}",
        target.template_id, target.width, target.height, target.name
    )
}

fn manual_done_set_for(st: &BlueprintRuntimeState, target: &BlueprintGrid) -> HashSet<String> {
    let key = target_storage_key(target);
    st.persisted
        .manual_done_zones
        .get(&key)
        .map(|v| v.iter().cloned().collect())
        .unwrap_or_default()
}

fn recompute_diff_locked(st: &mut BlueprintRuntimeState, record_pulse: bool) {
    let Some(target) = st.target_grid.as_ref() else {
        st.diff = None;
        st.save_pulse = None;
        return;
    };
    let manual_set = manual_done_set_for(st, target);
    let next_diff = compute_diff(target, st.live_grid.as_ref(), &manual_set);
    if record_pulse {
        let synced_at = st
            .live_synced_at
            .clone()
            .unwrap_or_else(|| chrono::Local::now().format("%H:%M:%S").to_string());
        st.save_pulse = Some(compute_save_delta(st.diff.as_ref(), &next_diff, synced_at));
    }
    st.diff = Some(next_diff);
}

fn build_snapshot(st: &BlueprintRuntimeState) -> BlueprintSnapshotResponse {
    let max_elevation_layer =
        detect_max_elevation_layer(st.live_grid.as_ref(), st.target_grid.as_ref());
    BlueprintSnapshotResponse {
        risk_acknowledged: st.persisted.risk_acknowledged,
        custom_cache_dir: st.persisted.custom_cache_dir.clone(),
        watching: st.watching,
        watched_uid: st.watched_uid.clone(),
        watched_map_prefix: st.watched_map_prefix.clone(),
        live_grid: st.live_grid.clone(),
        live_uid: st.live_uid.clone(),
        live_map_prefix: st.live_map_prefix.clone(),
        live_synced_at: st.live_synced_at.clone(),
        live_layer_count: st.live_layer_count,
        ublk_skipped: st.ublk_skipped,
        target_grid: st.target_grid.clone(),
        diff: st.diff.clone(),
        save_pulse: st.save_pulse.clone(),
        max_elevation_layer,
        overlay: st.persisted.overlay.clone(),
    }
}

fn broadcast_snapshot(app: &AppHandle, snapshot: &BlueprintSnapshotResponse) {
    let _ = app.emit("blueprint-state-updated", snapshot);
}

/// 供局域网 Web Server 只读查询当前蓝图施工状态
pub fn get_snapshot_for_web() -> BlueprintSnapshotResponse {
    let mut st = state_lock().lock().unwrap();
    ensure_loaded(&mut st);
    build_snapshot(&st)
}

#[cfg(target_os = "windows")]
fn apply_overlay_capture_exclusion(window: &WebviewWindow) {
    use std::ffi::c_void;
    const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;
    #[link(name = "user32")]
    extern "system" {
        fn SetWindowDisplayAffinity(hwnd: *mut c_void, dw_affinity: u32) -> i32;
    }
    if let Ok(raw_hwnd) = window.hwnd() {
        let hwnd = raw_hwnd.0 as *mut c_void;
        if !hwnd.is_null() {
            unsafe {
                let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn apply_overlay_capture_exclusion(_window: &WebviewWindow) {}

#[cfg(target_os = "windows")]
fn cursor_in_overlay_header(window: &WebviewWindow, header_px: i32) -> bool {
    use std::ffi::c_void;
    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }
    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }
    #[link(name = "user32")]
    extern "system" {
        fn GetCursorPos(lp_point: *mut Point) -> i32;
        fn GetWindowRect(hwnd: *mut c_void, lp_rect: *mut Rect) -> i32;
    }
    let Ok(raw_hwnd) = window.hwnd() else {
        return false;
    };
    let hwnd = raw_hwnd.0 as *mut c_void;
    if hwnd.is_null() {
        return false;
    }
    let mut pt = Point { x: 0, y: 0 };
    let mut rect = Rect {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    unsafe {
        if GetCursorPos(&mut pt) == 0 || GetWindowRect(hwnd, &mut rect) == 0 {
            return false;
        }
    }
    pt.x >= rect.left
        && pt.x <= rect.right
        && pt.y >= rect.top
        && pt.y <= rect.top + header_px.max(24)
}

#[cfg(not(target_os = "windows"))]
fn cursor_in_overlay_header(_window: &WebviewWindow, _header_px: i32) -> bool {
    false
}

fn stop_overlay_tracker_locked(st: &mut BlueprintRuntimeState) {
    if let Some(flag) = st.overlay_tracker_stop.take() {
        flag.store(true, Ordering::Release);
    }
}

fn ensure_overlay_tracker_running(app: &AppHandle) {
    let stop_flag = {
        let mut st = state_lock().lock().unwrap();
        if let Some(existing) = &st.overlay_tracker_stop {
            if !existing.load(Ordering::Acquire) {
                return;
            }
        }
        let flag = Arc::new(AtomicBool::new(false));
        st.overlay_tracker_stop = Some(flag.clone());
        flag
    };

    let app_handle = app.clone();
    std::thread::Builder::new()
        .name("maapetit-blueprint-overlay".into())
        .spawn(move || {
            let mut last_ignore: Option<bool> = None;
            while !stop_flag.load(Ordering::Acquire) {
                let Some(window) = app_handle.get_webview_window(BLUEPRINT_OVERLAY_LABEL) else {
                    break;
                };
                let (open, click_through) = {
                    let st = state_lock().lock().unwrap();
                    (st.persisted.overlay.open, st.persisted.overlay.click_through)
                };
                if !open || !click_through {
                    let _ = window.set_ignore_cursor_events(false);
                    break;
                }
                let scale = window.scale_factor().unwrap_or(1.0).max(0.5);
                let header_px = (38.0 * scale).round() as i32;
                let in_header = cursor_in_overlay_header(&window, header_px);
                let want_ignore = !in_header;
                if last_ignore != Some(want_ignore) {
                    if window.set_ignore_cursor_events(want_ignore).is_ok() {
                        last_ignore = Some(want_ignore);
                    }
                }
                std::thread::sleep(Duration::from_millis(55));
            }
        })
        .ok();
}

/// 关闭并销毁蓝图迷你施工悬浮窗（主窗口退出或应用关闭时调用）
pub fn destroy_overlay(app: &AppHandle) {
    {
        let mut st = state_lock().lock().unwrap();
        stop_overlay_tracker_locked(&mut st);
        stop_watch_locked(&mut st);
        st.persisted.overlay.open = false;
        st.persisted.overlay.click_through = false;
    }
    if let Some(window) = app.get_webview_window(BLUEPRINT_OVERLAY_LABEL) {
        let _ = window.destroy();
    }
}

fn compute_dir_fingerprint(nav_dir: &Path, btid_dir: &Path, prefix: &str) -> u64 {
    let mut acc: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        acc ^= v;
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    };

    if let Ok(entries) = fs::read_dir(nav_dir) {
        let mut items: Vec<(String, u64, u64)> = Vec::new();
        let needle = format!("navmesh_{prefix}_");
        for entry in entries.flatten() {
            let fname = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if fname.starts_with(&needle) && fname.ends_with(".nav") {
                if let Ok(meta) = entry.metadata() {
                    let mtime = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    items.push((fname, meta.len(), mtime));
                }
            }
        }
        items.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, len, mtime) in items {
            for b in name.bytes() {
                mix(b as u64);
            }
            mix(len);
            mix(mtime);
        }
    }

    for &layer in KNOWN_BTID_LAYERS {
        let p = btid_dir.join(format!("{prefix}_{layer}.bin"));
        if let Ok(meta) = fs::metadata(&p) {
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            mix(meta.len());
            mix(mtime);
        }
    }

    acc
}

fn stop_watch_locked(st: &mut BlueprintRuntimeState) {
    if let Some(flag) = st.watch_stop.take() {
        flag.store(true, Ordering::Release);
    }
    st.watching = false;
    st.watched_uid = None;
    st.watched_map_prefix = None;
}

#[tauri::command]
pub fn blueprint_get_state() -> Result<BlueprintSnapshotResponse, String> {
    let mut st = state_lock().lock().unwrap();
    ensure_loaded(&mut st);
    Ok(build_snapshot(&st))
}

#[tauri::command]
pub fn blueprint_acknowledge_risk(app: AppHandle) -> Result<BlueprintSnapshotResponse, String> {
    let snapshot = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        st.persisted.risk_acknowledged = true;
        save_persisted(&st.persisted);
        build_snapshot(&st)
    };
    broadcast_snapshot(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn blueprint_set_custom_cache_dir(
    app: AppHandle,
    custom_cache_dir: Option<String>,
) -> Result<BlueprintSnapshotResponse, String> {
    let cleaned = custom_cache_dir
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let snapshot = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        st.persisted.custom_cache_dir = cleaned;
        save_persisted(&st.persisted);
        build_snapshot(&st)
    };
    broadcast_snapshot(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn blueprint_discover_caches(
    custom_root_override: Option<String>,
    game_executable_path: Option<String>,
) -> Result<Vec<DiscoveredCacheSet>, String> {
    let custom_dir = custom_root_override
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let mut st = state_lock().lock().unwrap();
            ensure_loaded(&mut st);
            st.persisted.custom_cache_dir.clone()
        });
    let custom_path = custom_dir.as_deref().map(Path::new);
    let game_path = game_executable_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Path::new);
    Ok(discover_cache_sets(custom_path, game_path))
}

#[tauri::command]
pub async fn blueprint_load_live_cache(
    app: AppHandle,
    custom_root_override: Option<String>,
    game_executable_path: Option<String>,
    uid_filter: Option<String>,
    scene: Option<u32>,
    map_id: Option<u32>,
) -> Result<BlueprintSnapshotResponse, String> {
    let effective_custom = custom_root_override
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let mut st = state_lock().lock().unwrap();
            ensure_loaded(&mut st);
            st.persisted.custom_cache_dir.clone()
        });
    let map_key = match (scene, map_id) {
        (Some(s), Some(m)) => Some(MapKey { scene: s, map_id: m }),
        _ => None,
    };

    let output = tokio::task::spawn_blocking(move || {
        load_live_cache(
            effective_custom.as_deref().map(Path::new),
            game_executable_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(Path::new),
            uid_filter.as_deref().filter(|s| !s.trim().is_empty()),
            map_key,
        )
    })
    .await
    .map_err(|e| format!("Failed to join cache reader task: {e}"))??;

    let snapshot = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        st.live_grid = Some(output.grid);
        st.live_uid = Some(output.uid);
        st.live_map_prefix = Some(output.map_key.prefix());
        st.live_synced_at = Some(output.synced_at);
        st.live_layer_count = output.layer_count;
        st.ublk_skipped = output.ublk_skipped;
        recompute_diff_locked(&mut st, true);
        build_snapshot(&st)
    };

    broadcast_snapshot(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn blueprint_start_watch(
    app: AppHandle,
    root_path: String,
    uid: String,
    scene: u32,
    map_id: u32,
) -> Result<BlueprintSnapshotResponse, String> {
    let map_key = MapKey { scene, map_id };
    let prefix = map_key.prefix();
    let nav_dir = PathBuf::from(&root_path)
        .join("Navmesh")
        .join(format!("Uid_{uid}"));
    let btid_dir = PathBuf::from(&root_path)
        .join("BlockTerrainInfo")
        .join(format!("Uid_{uid}"));

    if !nav_dir.is_dir() || !btid_dir.is_dir() {
        return Err("Selected cache directory does not contain Navmesh/BlockTerrainInfo.".to_string());
    }

    let stop_flag = Arc::new(AtomicBool::new(false));
    let snapshot = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        stop_watch_locked(&mut st);
        st.watching = true;
        st.watched_uid = Some(uid.clone());
        st.watched_map_prefix = Some(prefix.clone());
        st.watch_stop = Some(stop_flag.clone());
        build_snapshot(&st)
    };

    let app_handle = app.clone();
    let root_clone = PathBuf::from(root_path);
    let uid_clone = uid;
    let prefix_clone = prefix;
    let _ = std::thread::Builder::new()
        .name("maapetit-blueprint-watch".into())
        .spawn(move || {
            let mut last_fp = compute_dir_fingerprint(&nav_dir, &btid_dir, &prefix_clone);
            let mut pending_ticks = 0u32;

            while !stop_flag.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(WATCH_POLL_MS));
                if stop_flag.load(Ordering::Acquire) {
                    break;
                }
                let fp = compute_dir_fingerprint(&nav_dir, &btid_dir, &prefix_clone);
                if fp != last_fp {
                    last_fp = fp;
                    pending_ticks = DEBOUNCE_TICKS;
                } else if pending_ticks > 0 {
                    pending_ticks -= 1;
                    if pending_ticks == 0 {
                        match load_live_cache(
                            Some(&root_clone),
                            None,
                            Some(&uid_clone),
                            Some(map_key),
                        ) {
                            Ok(output) => {
                                let snap = {
                                    let mut st = state_lock().lock().unwrap();
                                    st.live_grid = Some(output.grid);
                                    st.live_uid = Some(output.uid);
                                    st.live_map_prefix = Some(output.map_key.prefix());
                                    st.live_synced_at = Some(output.synced_at);
                                    st.live_layer_count = output.layer_count;
                                    st.ublk_skipped = output.ublk_skipped;
                                    recompute_diff_locked(&mut st, true);
                                    build_snapshot(&st)
                                };
                                broadcast_snapshot(&app_handle, &snap);
                            }
                            Err(err) => {
                                log::warn!("blueprint_watch reload failed: {err}");
                            }
                        }
                    }
                }
            }
        });

    broadcast_snapshot(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn blueprint_stop_watch(app: AppHandle) -> Result<BlueprintSnapshotResponse, String> {
    let snapshot = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        stop_watch_locked(&mut st);
        build_snapshot(&st)
    };
    broadcast_snapshot(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn blueprint_import_json(
    app: AppHandle,
    json_content: String,
    fallback_name: Option<String>,
    source_path: Option<String>,
) -> Result<BlueprintSnapshotResponse, String> {
    let grid = parse_petitmaker_v3_json(&json_content, fallback_name.as_deref(), source_path)?;
    let snapshot = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        st.target_grid = Some(grid);
        st.save_pulse = None;
        recompute_diff_locked(&mut st, false);
        build_snapshot(&st)
    };
    broadcast_snapshot(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn blueprint_clear_target(app: AppHandle) -> Result<BlueprintSnapshotResponse, String> {
    let snapshot = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        st.target_grid = None;
        st.diff = None;
        st.save_pulse = None;
        build_snapshot(&st)
    };
    broadcast_snapshot(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn blueprint_export_live_json(planet_name: Option<String>) -> Result<String, String> {
    let grid = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        st.live_grid
            .clone()
            .ok_or_else(|| "No live terrain loaded. Read local cache first.".to_string())?
    };
    export_petitmaker_v3_json(&grid, planet_name.as_deref(), true)
}

#[tauri::command]
pub fn blueprint_toggle_zone_done(
    app: AppHandle,
    zone_key: String,
    done: bool,
) -> Result<BlueprintSnapshotResponse, String> {
    let snapshot = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        let Some(target) = st.target_grid.as_ref() else {
            return Err("No target blueprint loaded.".to_string());
        };
        let storage_key = target_storage_key(target);
        let entry = st
            .persisted
            .manual_done_zones
            .entry(storage_key)
            .or_default();
        if done {
            if !entry.iter().any(|k| k == &zone_key) {
                entry.push(zone_key);
            }
        } else {
            entry.retain(|k| k != &zone_key);
        }
        save_persisted(&st.persisted);
        recompute_diff_locked(&mut st, false);
        build_snapshot(&st)
    };
    broadcast_snapshot(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub async fn blueprint_overlay_sync(
    app: AppHandle,
    config: BlueprintOverlayConfig,
) -> Result<BlueprintOverlayConfig, String> {
    let clamped = BlueprintOverlayConfig {
        open: config.open,
        opacity: config.opacity.clamp(0.25, 1.0),
        // 关闭浮窗时自动解除穿透锁定，避免下次打开仍被锁死
        click_through: if config.open { config.click_through } else { false },
        width: config.width.clamp(260.0, 900.0),
        height: config.height.clamp(220.0, 800.0),
        layer_mode: config.layer_mode,
        view_mode: config.view_mode,
    };

    let snapshot = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        if !clamped.open || !clamped.click_through {
            stop_overlay_tracker_locked(&mut st);
        }
        st.persisted.overlay = clamped.clone();
        save_persisted(&st.persisted);
        build_snapshot(&st)
    };

    if clamped.open {
        let window = if let Some(existing) = app.get_webview_window(BLUEPRINT_OVERLAY_LABEL) {
            existing
        } else {
            #[allow(unused_mut)]
            let mut builder = tauri::WebviewWindowBuilder::new(
                &app,
                BLUEPRINT_OVERLAY_LABEL,
                WebviewUrl::App("index.html?window=blueprint-overlay".into()),
            )
            .title("MaaPetit Blueprint Overlay")
            .inner_size(clamped.width, clamped.height)
            .resizable(true)
            .decorations(false)
            .shadow(false)
            .always_on_top(true)
            .skip_taskbar(true)
            .focused(false)
            .visible(false);

            #[cfg(not(target_os = "macos"))]
            {
                builder = builder.transparent(true);
            }

            #[cfg(target_os = "windows")]
            {
                if let Ok(data_dir) = super::utils::get_app_data_dir() {
                    builder = builder.data_directory(data_dir.join("cache").join("webview_data"));
                }
            }

            let created = builder
                .build()
                .map_err(|e| format!("Failed to create blueprint overlay window: {e}"))?;
            apply_overlay_capture_exclusion(&created);
            created
        };

        let _ = window.set_size(LogicalSize::new(clamped.width, clamped.height));
        if clamped.click_through {
            let scale = window.scale_factor().unwrap_or(1.0).max(0.5);
            let in_header = cursor_in_overlay_header(&window, (38.0 * scale).round() as i32);
            let _ = window.set_ignore_cursor_events(!in_header);
            ensure_overlay_tracker_running(&app);
        } else {
            let _ = window.set_ignore_cursor_events(false);
        }
        let _ = window.show();
    } else if let Some(existing) = app.get_webview_window(BLUEPRINT_OVERLAY_LABEL) {
        let _ = existing.destroy();
    }

    broadcast_snapshot(&app, &snapshot);
    Ok(clamped)
}

#[tauri::command]
pub async fn blueprint_overlay_set_click_through(
    app: AppHandle,
    click_through: bool,
) -> Result<bool, String> {
    let snapshot = {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        if !click_through {
            stop_overlay_tracker_locked(&mut st);
        }
        st.persisted.overlay.click_through = click_through;
        save_persisted(&st.persisted);
        build_snapshot(&st)
    };
    if let Some(window) = app.get_webview_window(BLUEPRINT_OVERLAY_LABEL) {
        if click_through {
            let scale = window.scale_factor().unwrap_or(1.0).max(0.5);
            let in_header = cursor_in_overlay_header(&window, (38.0 * scale).round() as i32);
            window
                .set_ignore_cursor_events(!in_header)
                .map_err(|e| format!("Failed to update click-through state: {e}"))?;
            ensure_overlay_tracker_running(&app);
        } else {
            window
                .set_ignore_cursor_events(false)
                .map_err(|e| format!("Failed to update click-through state: {e}"))?;
        }
    }
    broadcast_snapshot(&app, &snapshot);
    Ok(click_through)
}

#[tauri::command]
pub async fn blueprint_overlay_set_size(
    app: AppHandle,
    width: f64,
    height: f64,
) -> Result<(), String> {
    let w = width.clamp(260.0, 900.0);
    let h = height.clamp(220.0, 800.0);
    {
        let mut st = state_lock().lock().unwrap();
        ensure_loaded(&mut st);
        st.persisted.overlay.width = w;
        st.persisted.overlay.height = h;
        save_persisted(&st.persisted);
    }
    if let Some(window) = app.get_webview_window(BLUEPRINT_OVERLAY_LABEL) {
        window
            .set_size(LogicalSize::new(w, h))
            .map_err(|e| format!("Failed to resize blueprint overlay: {e}"))?;
    }
    Ok(())
}
