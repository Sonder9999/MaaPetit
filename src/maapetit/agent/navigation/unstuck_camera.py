"""通过游戏内「脱离/支援」流程将镜头重置为正北（0°）。

对齐 BetterPetitPlanet `UnstuckService` (RescueIntent.NorthOnly) 与 `RescueDialogReader`：
- 第 1 次呼叫「附近救援」：仅重置镜头回正北（不传送回入口）；
- 若检测到「返回此处入口」或「救援响应中（冷却）」，严格取消/退出，避免误传送回出生点。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import time

from maapetit.agent.game_view import ocr_roi

# 归一化坐标（与 BPP RescueDialogReader 一致，映射到 1280×720）
_PHONE_SCROLL_PT = (int(round(0.260 * 1280)), int(round(0.570 * 720)))
_UNSTUCK_SEARCH_ROI = (
    int(round(0.060 * 1280)),
    int(round(0.160 * 720)),
    int(round((0.440 - 0.060) * 1280)),
    int(round((0.835 - 0.160) * 720)),
)
_DIALOG_TEXT_ROI = (
    int(round(0.300 * 1280)),
    int(round(0.800 * 720)),
    int(round((0.700 - 0.300) * 1280)),
    int(round((0.875 - 0.800) * 720)),
)
_CONFIRM_OPT_ROI = (
    int(round(0.680 * 1280)),
    int(round(0.495 * 720)),
    int(round((0.780 - 0.680) * 1280)),
    int(round((0.555 - 0.495) * 720)),
)
_ADVANCE_CLICK_PT = (int(round(0.500 * 1280)), int(round(0.836 * 720)))
_CONFIRM_CLICK_PT = (int(round(0.722 * 1280)), int(round(0.523 * 720)))
_CANCEL_CLICK_PT = (int(round(0.707 * 1280)), int(round(0.603 * 720)))


@dataclass(frozen=True)
class UnstuckCameraResult:
    """脱离重置视角执行结果。"""

    status: str  # nearby_reset | cooling | entrance_skipped | icon_not_found | dialog_unknown | stopped
    camera_reset: bool
    yaw_deg: float | None = None
    detail: str = ""


def _item_text(item: Any) -> str:
    if isinstance(item, Mapping):
        return str(item.get("text", "") or "").strip()
    if isinstance(item, str):
        return str(item).strip()
    return str(getattr(item, "text", "") or "").strip()


def _item_box(item: Any) -> tuple[int, int, int, int] | None:
    box = item.get("box") if isinstance(item, Mapping) else getattr(item, "box", None)
    if box is None:
        return None
    if isinstance(box, (tuple, list)) and len(box) >= 4:
        return (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
    if all(hasattr(box, attr) for attr in ("x", "y", "w", "h")):
        return (int(box.x), int(box.y), int(box.w), int(box.h))
    return None


def _ocr_roi_text(runtime: Any, roi: tuple[int, int, int, int], frame: Any = None) -> tuple[str, list[Any]]:
    if not callable(getattr(runtime, "ocr", None)):
        return "", []
    fr = frame if frame is not None else runtime.capture()
    items = list(ocr_roi(runtime.ocr, roi=roi, frame=fr, anchor="world") or ())
    joined = "".join(_item_text(it) for it in items)
    return joined, items


def classify_rescue_dialog(body_text: str, confirm_text: str = "") -> str:
    """对齐 BPP RescueDialogReader.ClassifyText，返回 nearby / entrance / cooling / unknown。"""
    body = "".join(body_text.split())
    confirm = "".join(confirm_text.split())

    if "救援响应中" in body or ("救援" in body and "请稍后" in body):
        return "cooling"
    if "返回此处入口" in body or "无法直接呼叫救援" in body or "返回入口" in confirm:
        return "entrance"
    if "被困住了" in body or "络米星联的救援" in body or "呼叫救援" in confirm:
        return "nearby"
    return "unknown"


def _find_unstuck_button_in_phone(runtime: Any) -> tuple[int, int] | None:
    """在左侧手机菜单中查找「脱离/救援/支援」按钮，必要时向下滚动 2 次。"""
    keywords = ("脱离", "救援", "支援", "卡死")
    for attempt in range(3):
        if getattr(runtime, "stopped", False):
            return None
        _text, items = _ocr_roi_text(runtime, _UNSTUCK_SEARCH_ROI)
        for it in items:
            txt = _item_text(it)
            if any(kw in txt for kw in keywords):
                box = _item_box(it)
                if box is not None:
                    bx, by, bw, bh = box
                    # 按钮图标在文字上方略偏上或直接点文字中心均可触发
                    return (bx + bw // 2, max(10, by - bh // 2))
        if attempt < 2:
            if callable(getattr(runtime, "scroll_in_place", None)):
                runtime.scroll_in_place(_PHONE_SCROLL_PT[0], _PHONE_SCROLL_PT[1], dy=-120, steps=6)
            elif callable(getattr(runtime, "scroll", None)):
                runtime.scroll(_PHONE_SCROLL_PT[0], _PHONE_SCROLL_PT[1], dy=-120, steps=6, post_delay=0.35)
            runtime.sleep(0.45)
    return None


def _close_phone(runtime: Any) -> None:
    if callable(getattr(runtime, "press_key", None)):
        runtime.press_key("esc")
        runtime.sleep(0.45)


def reset_camera_north_via_unstuck(runtime: Any) -> UnstuckCameraResult:
    """打开手机菜单调用「附近救援（脱离）」将镜头重置回正北（0°）。

    安全保障：
    - 若当前为「返回入口」（第二次脱离会传送回出生点），自动点取消并退出，绝不误传送；
    - 若在冷却中，点继续并退出。
    """
    if getattr(runtime, "stopped", False):
        return UnstuckCameraResult("stopped", False)

    log = getattr(runtime, "log", lambda _msg: None)
    log("[脱离重置视角] 打开手机菜单查找「脱离/支援」以重置正北视角…")

    if not callable(getattr(runtime, "press_key", None)):
        return UnstuckCameraResult("icon_not_found", False, detail="runtime lacks press_key")

    runtime.press_key("esc")
    runtime.sleep(0.85)

    btn_xy = _find_unstuck_button_in_phone(runtime)
    if btn_xy is None:
        log("[脱离重置视角] 未在手机菜单中找到「脱离/救援」图标，关闭菜单继续。")
        _close_phone(runtime)
        return UnstuckCameraResult("icon_not_found", False, detail="unstuck icon not found in phone")

    runtime.click(btn_xy[0], btn_xy[1], post_delay=0.45)

    # 轮询对话正文（最长 2.2s），打字机出完即推进，不等死等
    deadline = time.monotonic() + 2.2
    kind = "unknown"
    body_text = ""
    while time.monotonic() < deadline:
        if getattr(runtime, "stopped", False):
            return UnstuckCameraResult("stopped", False)
        body_text, _ = _ocr_roi_text(runtime, _DIALOG_TEXT_ROI)
        kind = classify_rescue_dialog(body_text)
        if kind != "unknown":
            break
        runtime.sleep(0.22)

    if kind == "cooling":
        log("[脱离重置视角] 救援仍在冷却中，退出手机菜单。")
        runtime.click(_ADVANCE_CLICK_PT[0], _ADVANCE_CLICK_PT[1], post_delay=0.35)
        _close_phone(runtime)
        return UnstuckCameraResult("cooling", False, detail=body_text)

    if kind == "unknown":
        log(f"[脱离重置视角] 对话内容未识别（{body_text!r}），安全退出手机菜单。")
        runtime.click(_ADVANCE_CLICK_PT[0], _ADVANCE_CLICK_PT[1], post_delay=0.30)
        _close_phone(runtime)
        return UnstuckCameraResult("dialog_unknown", False, detail=body_text)

    # 推进一次对话以显示确认/取消选项
    runtime.click(_ADVANCE_CLICK_PT[0], _ADVANCE_CLICK_PT[1], post_delay=0.55)
    confirm_text, _ = _ocr_roi_text(runtime, _CONFIRM_OPT_ROI)
    final_kind = classify_rescue_dialog(body_text, confirm_text)

    if final_kind != "nearby":
        log(f"[脱离重置视角] 检测到非附近救援（{final_kind}/{confirm_text!r}），取消以防误传送回入口。")
        runtime.click(_CANCEL_CLICK_PT[0], _CANCEL_CLICK_PT[1], post_delay=0.40)
        _close_phone(runtime)
        return UnstuckCameraResult("entrance_skipped", False, detail=f"{body_text} | {confirm_text}")

    # 确认呼叫附近救援：仅重置镜头回正北，完成后自动退回手机界面，再按 ESC 回 3D HUD
    runtime.click(_CONFIRM_CLICK_PT[0], _CONFIRM_CLICK_PT[1], post_delay=0.40)
    runtime.sleep(1.35)
    _close_phone(runtime)
    runtime.sleep(0.65)
    log("[脱离重置视角] 已完成附近脱离，镜头已重置为正北（0°）。")
    return UnstuckCameraResult("nearby_reset", True, yaw_deg=0.0, detail=body_text)


__all__ = [
    "UnstuckCameraResult",
    "classify_rescue_dialog",
    "reset_camera_north_via_unstuck",
]
