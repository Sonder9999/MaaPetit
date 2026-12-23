//! 游戏画面内透明穿透视觉叠加层（VisionOverlay）
//!
//! 职责：
//! 1. 按需创建/销毁跟随游戏客户区物理像素（1:1 坐标映射）的无边框透明置顶窗口 `vision-overlay`；
//! 2. Windows 下强制启用 `WDA_EXCLUDEFROMCAPTURE` 防截图保护与完全鼠标穿透（`WS_EX_TRANSPARENT` + `set_ignore_cursor_events(true)`），
//!    绝不抢占游戏焦点、绝不干扰自动识别截图；
//! 3. 复用 `overlay::debug` 的统一本地 loopback UDP 总线接收 `kind: "vision"` 帧数据（YOLO 检测框、寻路下一航点箭头、
//!    碰撞预警、背包实时格点识别框），并定向 `emit_to("vision-overlay", "vision-overlay-frame", ...)`；
//! 4. 关闭时完全零开销（无定时器、无线程、无窗口、自动注销 UDP 消费者）。

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, WebviewUrl, WebviewWindow};

use super::{
    apply_physical_size_if_needed, resolve_overlay_anchor, win32_overlay, OverlayAnchor, ScreenRect,
};

pub const VISION_OVERLAY_WINDOW_LABEL: &str = "vision-overlay";
pub const VISION_FRAME_EVENT: &str = "vision-overlay-frame";
pub const VISION_OPTIONS_EVENT: &str = "vision-overlay-options";
const TRACKER_POLL_MS: u64 = 65;

fn default_true() -> bool {
    true
}

fn default_opacity() -> f64 {
    0.92
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VisionOverlayOptions {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub show_yolo_boxes: bool,
    #[serde(default = "default_true")]
    pub show_nav_guides: bool,
    #[serde(default = "default_true")]
    pub show_backpack_slots: bool,
    #[serde(default = "default_opacity")]
    pub opacity: f64,
    #[serde(default)]
    pub language: Option<String>,
}

impl Default for VisionOverlayOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            show_yolo_boxes: true,
            show_nav_guides: true,
            show_backpack_slots: true,
            opacity: default_opacity(),
            language: None,
        }
    }
}

struct VisionOverlayState {
    options: VisionOverlayOptions,
    latest_frame: Option<Value>,
    tracker_stop: Option<Arc<AtomicBool>>,
    last_rect: Option<ScreenRect>,
    visible: bool,
}

impl Default for VisionOverlayState {
    fn default() -> Self {
        Self {
            options: VisionOverlayOptions::default(),
            latest_frame: None,
            tracker_stop: None,
            last_rect: None,
            visible: false,
        }
    }
}

static VISION_STATE: OnceLock<Mutex<VisionOverlayState>> = OnceLock::new();

fn lock_state() -> MutexGuard<'static, VisionOverlayState> {
    VISION_STATE
        .get_or_init(|| Mutex::new(VisionOverlayState::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn sanitize_options(mut options: VisionOverlayOptions) -> VisionOverlayOptions {
    options.opacity = if options.opacity.is_finite() {
        options.opacity.clamp(0.25, 1.0)
    } else {
        default_opacity()
    };
    options
}

fn stop_tracker_locked(st: &mut VisionOverlayState) {
    if let Some(flag) = st.tracker_stop.take() {
        flag.store(true, Ordering::Release);
    }
}

/// 将目标游戏客户区矩形校验为安全物理尺寸，防止零宽/负宽触发原生窗口异常。
fn valid_client_rect(rect: ScreenRect) -> Option<(i32, i32, u32, u32)> {
    let w = rect.right.saturating_sub(rect.left);
    let h = rect.bottom.saturating_sub(rect.top);
    if w < 160 || h < 120 {
        return None;
    }
    Some((rect.left, rect.top, w as u32, h as u32))
}

fn create_vision_window(app: &AppHandle) -> Result<WebviewWindow, String> {
    #[allow(unused_mut)]
    let mut builder = tauri::WebviewWindowBuilder::new(
        app,
        VISION_OVERLAY_WINDOW_LABEL,
        WebviewUrl::App("index.html?window=vision-overlay".into()),
    )
    .title("MaaPetit Vision Overlay")
    .inner_size(640.0, 360.0)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .shadow(false)
    .resizable(false)
    .focused(false)
    .focusable(false)
    .visible(false)
    .content_protected(true);

    #[cfg(not(target_os = "macos"))]
    {
        builder = builder.transparent(true);
    }

    #[cfg(target_os = "windows")]
    if let Some(data_dir) = maapetit_core::webview_data_dir() {
        builder = builder.data_directory(data_dir.to_path_buf());
    }

    let window = builder
        .build()
        .map_err(|e| format!("创建视觉叠加层窗口失败: {e}"))?;

    // 强制启用防截图与完全鼠标穿透，避免检测器读到自己绘制的框。
    if !win32_overlay::configure_overlay_window(&window, "vision_overlay", true) {
        let _ = window.destroy();
        return Err("vision overlay capture protection unavailable".into());
    }
    let _ = window.set_ignore_cursor_events(true);
    Ok(window)
}

fn sync_window_to_game_client(window: &WebviewWindow, force: bool) {
    let anchor = resolve_overlay_anchor(Some(window));
    let OverlayAnchor::GameActive(rect) = anchor else {
        let should_hide = {
            let mut st = lock_state();
            if st.visible || force {
                st.visible = false;
                st.last_rect = None;
                true
            } else {
                false
            }
        };
        if should_hide {
            win32_overlay::hide_window(window);
        }
        return;
    };

    let Some((left, top, w_px, h_px)) = valid_client_rect(rect) else {
        return;
    };

    let (need_move, need_show) = {
        let mut st = lock_state();
        if !st.options.enabled {
            return;
        }
        let changed = force || st.last_rect != Some(rect);
        let was_hidden = !st.visible;
        st.last_rect = Some(rect);
        st.visible = true;
        (changed, was_hidden || force)
    };

    if need_move {
        apply_physical_size_if_needed(window, w_px, h_px, force);
        let _ = window.set_position(PhysicalPosition::new(left, top));
    }
    let _ = window.set_ignore_cursor_events(true);
    if need_show {
        win32_overlay::show_no_activate(window);
    }
}

fn ensure_tracker_running(app: &AppHandle) {
    let stop_flag = {
        let mut st = lock_state();
        if let Some(existing) = &st.tracker_stop {
            if !existing.load(Ordering::Acquire) {
                return;
            }
        }
        let flag = Arc::new(AtomicBool::new(false));
        st.tracker_stop = Some(flag.clone());
        flag
    };

    let app_handle = app.clone();
    std::thread::Builder::new()
        .name("maapetit-vision-overlay".into())
        .spawn(move || {
            #[cfg(windows)]
            let mut z_order = super::z_order::Tracker::default();
            while !stop_flag.load(Ordering::Acquire) {
                let enabled = lock_state().options.enabled;
                if !enabled {
                    break;
                }
                let Some(window) = app_handle.get_webview_window(VISION_OVERLAY_WINDOW_LABEL) else {
                    break;
                };
                sync_window_to_game_client(&window, false);
                let is_vis = lock_state().visible;
                #[cfg(windows)]
                z_order.update(&window, is_vis);
                std::thread::sleep(Duration::from_millis(TRACKER_POLL_MS));
            }
        })
        .ok();
}

/// 统一 UDP 总线入口：缓存最新视觉帧并定向推送至 `vision-overlay` 窗口。
pub(super) fn ingest_udp_vision_frame(app: &AppHandle, frame: Value) {
    let enabled = {
        let mut st = lock_state();
        st.latest_frame = Some(frame.clone());
        st.options.enabled
    };
    if enabled && app.get_webview_window(VISION_OVERLAY_WINDOW_LABEL).is_some() {
        let _ = app.emit_to(VISION_OVERLAY_WINDOW_LABEL, VISION_FRAME_EVENT, &frame);
    }
}

/// 关闭并销毁视觉叠加层窗口与追踪线程。
pub fn destroy_overlay(app: &AppHandle) {
    {
        let mut st = lock_state();
        stop_tracker_locked(&mut st);
        st.options.enabled = false;
        st.latest_frame = None;
        st.last_rect = None;
        st.visible = false;
    }
    super::debug::set_vision_telemetry_consumer(app, false);
    if let Some(window) = app.get_webview_window(VISION_OVERLAY_WINDOW_LABEL) {
        let _ = window.destroy();
    }
}

#[tauri::command]
pub async fn sync_vision_overlay(
    app: AppHandle,
    options: VisionOverlayOptions,
) -> Result<(), String> {
    if !cfg!(target_os = "windows") {
        destroy_overlay(&app);
        return Ok(());
    }

    let clean = sanitize_options(options);
    let enabled = clean.enabled;
    log::info!(
        "vision_overlay: sync_vision_overlay enabled={} yolo={} nav={} backpack={}",
        enabled,
        clean.show_yolo_boxes,
        clean.show_nav_guides,
        clean.show_backpack_slots
    );
    {
        let mut st = lock_state();
        st.options = clean.clone();
        if !enabled {
            stop_tracker_locked(&mut st);
            st.last_rect = None;
            st.visible = false;
        }
    }

    if !enabled {
        destroy_overlay(&app);
        return Ok(());
    }

    super::debug::set_vision_telemetry_consumer(&app, true);
    let window = if let Some(existing) = app.get_webview_window(VISION_OVERLAY_WINDOW_LABEL) {
        existing
    } else {
        create_vision_window(&app)?
    };
    let _ = window.set_ignore_cursor_events(true);
    let _ = app.emit_to(VISION_OVERLAY_WINDOW_LABEL, VISION_OPTIONS_EVENT, &clean);
    if let Some(frame) = lock_state().latest_frame.clone() {
        let _ = app.emit_to(VISION_OVERLAY_WINDOW_LABEL, VISION_FRAME_EVENT, &frame);
    }
    sync_window_to_game_client(&window, true);
    ensure_tracker_running(&app);
    Ok(())
}

#[tauri::command]
pub fn get_vision_overlay_options() -> VisionOverlayOptions {
    lock_state().options.clone()
}

#[tauri::command]
pub fn get_vision_overlay_snapshot() -> Option<Value> {
    lock_state().latest_frame.clone()
}

#[tauri::command]
pub fn push_vision_overlay_frame(app: AppHandle, frame: Value) -> Result<(), String> {
    ingest_udp_vision_frame(&app, frame);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_vision_options_are_disabled_with_all_layers_enabled() {
        let opts = VisionOverlayOptions::default();
        assert!(!opts.enabled);
        assert!(opts.show_yolo_boxes);
        assert!(opts.show_nav_guides);
        assert!(opts.show_backpack_slots);
        assert!((opts.opacity - 0.92).abs() < 1e-6);
    }

    #[test]
    fn sanitize_options_clamps_opacity_bounds() {
        let low = sanitize_options(VisionOverlayOptions {
            opacity: -0.5,
            ..Default::default()
        });
        assert!((low.opacity - 0.25).abs() < 1e-6);

        let high = sanitize_options(VisionOverlayOptions {
            opacity: 3.0,
            ..Default::default()
        });
        assert!((high.opacity - 1.0).abs() < 1e-6);

        let nan = sanitize_options(VisionOverlayOptions {
            opacity: f64::NAN,
            ..Default::default()
        });
        assert!((nan.opacity - 0.92).abs() < 1e-6);
    }

    #[test]
    fn valid_client_rect_rejects_tiny_or_inverted_bounds() {
        assert_eq!(
            valid_client_rect(ScreenRect {
                left: 100,
                top: 50,
                right: 2020,
                bottom: 1130
            }),
            Some((100, 50, 1920, 1080))
        );
        assert_eq!(
            valid_client_rect(ScreenRect {
                left: 100,
                top: 50,
                right: 120,
                bottom: 80
            }),
            None
        );
        assert_eq!(
            valid_client_rect(ScreenRect {
                left: 500,
                top: 500,
                right: 400,
                bottom: 400
            }),
            None
        );
    }
}
