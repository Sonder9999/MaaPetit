"""Standalone developer action to test M-map player localization and auto-panning."""
from __future__ import annotations

from maa.custom_action import CustomAction

from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.navigation.map_player_locator import (
    MAX_LOCATE_STEPS,
    locate_player_on_map_closed_loop,
    to_normalized_1280x720,
)
from maapetit.agent.registration import agent_action


def _as_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    return default


@agent_action("maapetit.map_player_locate")
class MapPlayerLocateAction(CustomAction):
    """Open the M-map and run closed-loop player localization."""

    def run(self, context, argv):
        runtime = Runtime(context)
        params = parse_custom_param(argv.custom_action_param)

        raw_name = params.get("target_name", "")
        target_name = str(raw_name).strip() if raw_name is not None else ""
        if target_name in ("{target_name}",):
            target_name = ""

        try:
            max_steps = max(1, min(60, int(params.get("max_steps", MAX_LOCATE_STEPS))))
        except (TypeError, ValueError):
            max_steps = MAX_LOCATE_STEPS

        close_on_finish = _as_bool(params.get("close_on_finish", False), False)
        enable_ocr = _as_bool(params.get("enable_ocr", False), False)

        runtime.log(
            f"[map_player_locate] 开始大地图角色定位测试"
            f"（target_name={target_name or '自动'}，max_steps={max_steps}，"
            f"close_on_finish={close_on_finish}）。"
        )
        summary = locate_player_on_map_closed_loop(
            runtime,
            target_name=target_name or None,
            max_steps=max_steps,
            ensure_map_open=True,
            close_on_finish=close_on_finish,
            enable_ocr=enable_ocr or bool(target_name),
        )

        if summary.succeeded and summary.detection is not None:
            det = summary.detection
            fw = int(summary.frame.shape[1]) if summary.frame is not None else 1280
            fh = int(summary.frame.shape[0]) if summary.frame is not None else 720
            nx, ny = to_normalized_1280x720(det.player_pos, fw, fh)
            heading_str = (
                f"{det.orange_arrow.compass_heading_deg:.1f}°"
                if det.orange_arrow is not None
                else "未知"
            )
            name_str = det.name_text or "未启用OCR"
            runtime.log(
                f"[map_player_locate] 定位成功：坐标(1280x720)=({nx}, {ny})，"
                f"朝向={heading_str}，铭牌={name_str}，置信度={det.confidence:.2f}，"
                f"平移={summary.pan_steps}步，耗时={summary.elapsed_seconds:.2f}s。"
            )
            return True

        runtime.log(
            f"[map_player_locate] 定位未完成：state={summary.final_state.value}，"
            f"平移={summary.pan_steps}步，触边={summary.reached_boundary}，"
            f"详情={summary.message}"
        )
        return False
