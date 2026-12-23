from __future__ import annotations

import json
from pathlib import Path
import socket
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from maapetit.agent import debug_hud
from maapetit.agent.navigation.minimap_bridge import (
    MinimapStatePublisher,
    export_fused_map_layers,
    extract_map_views_layers,
)


def _bind_udp_receiver() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.3)
    return sock, int(sock.getsockname()[1])


def _drain_udp(sock: socket.socket) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    sock.settimeout(0.15)
    while True:
        try:
            raw, _ = sock.recvfrom(65536)
        except socket.timeout:
            break
        out.append(json.loads(raw.decode("utf-8")))
    return out


class OverlayBusAndMinimapBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        debug_hud._reset_endpoint_cache()

    def tearDown(self) -> None:
        debug_hud._reset_endpoint_cache()

    def test_minimap_publisher_pushes_over_udp_and_avoids_hot_disk_writes(self) -> None:
        sock, port = _bind_udp_receiver()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ep = debug_hud.endpoint_path(root)
                ep.parent.mkdir(parents=True, exist_ok=True)
                ep.write_text(json.dumps({"host": "127.0.0.1", "port": port}), encoding="utf-8")

                now = [100.0]
                state_path = root / "cache" / "runtime" / "minimap_state.json"
                pub = MinimapStatePublisher(
                    state_path,
                    max_hz=20.0,
                    clock_fn=lambda: now[0],
                    wall_ms_fn=lambda: int(now[0] * 1000),
                    udp_root=root,
                    disk_fallback_interval_s=5.0,
                )

                # First publish: phase transition writes UDP + initial static snapshot.
                self.assertTrue(
                    pub.publish(
                        active=True,
                        task_name="AutoFishing",
                        phase="patrolling",
                        island_id="island_01",
                        pose={"x": 10.0, "y": 20.0, "yaw_deg": 45.0},
                    )
                )
                self.assertEqual(pub.last_transport, "udp+disk")
                initial_mtime = state_path.stat().st_mtime_ns

                # Subsequent 10 Hz updates within fallback interval go UDP-only (zero disk write).
                for step in range(1, 5):
                    now[0] += 0.1
                    self.assertTrue(
                        pub.publish(
                            active=True,
                            task_name="AutoFishing",
                            phase="patrolling",
                            island_id="island_01",
                            pose={"x": 10.0 + step, "y": 20.0, "yaw_deg": 45.0},
                        )
                    )
                    self.assertEqual(pub.last_transport, "udp")
                self.assertEqual(state_path.stat().st_mtime_ns, initial_mtime)

                packets = _drain_udp(sock)
                minimap_pkts = [p for p in packets if p.get("kind") == "minimap"]
                self.assertEqual(len(minimap_pkts), 5)
                self.assertEqual(minimap_pkts[-1]["payload"]["pose"]["x"], 14.0)
                self.assertNotIn("fishing_tour", minimap_pkts[-1]["payload"])

                pub.close()
                close_pkts = [p for p in _drain_udp(sock) if p.get("kind") == "minimap"]
                self.assertEqual(len(close_pkts), 1)
                self.assertFalse(close_pkts[0]["payload"]["active"])
        finally:
            sock.close()

    def test_minimap_publisher_falls_back_to_disk_when_udp_inactive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path = root / "cache" / "runtime" / "minimap_state.json"
            now = [10.0]
            pub = MinimapStatePublisher(
                state_path,
                max_hz=12.0,
                clock_fn=lambda: now[0],
                wall_ms_fn=lambda: int(now[0] * 1000),
                udp_root=root,
            )
            self.assertTrue(pub.publish(active=True, phase="moving", island_id="isle_a"))
            self.assertEqual(pub.last_transport, "disk")
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertTrue(saved["active"])
            self.assertEqual(saved["island_id"], "isle_a")

    def test_fishing_tour_schema_and_reanchor_immediate_flush(self) -> None:
        sock, port = _bind_udp_receiver()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ep = debug_hud.endpoint_path(root)
                ep.parent.mkdir(parents=True, exist_ok=True)
                ep.write_text(json.dumps({"host": "127.0.0.1", "port": port}), encoding="utf-8")

                now = [50.0]
                state_path = root / "cache" / "runtime" / "minimap_state.json"
                pub = MinimapStatePublisher(
                    state_path,
                    max_hz=10.0,
                    clock_fn=lambda: now[0],
                    wall_ms_fn=lambda: int(now[0] * 1000),
                    udp_root=root,
                    disk_fallback_interval_s=10.0,
                )
                tour = {
                    "tour_points": [
                        {"id": 1, "x": 100.0, "y": 120.0, "view_yaw_deg": 90.0},
                        {"id": 2, "x": 180.0, "y": 140.0, "view_yaw_deg": 135.0, "sweep_end": [195.0, 150.0]},
                    ],
                    "current_index": 1,
                    "visited_indices": [0],
                    "target_xy": [180.0, 140.0],
                    "heading_deg": 128.5,
                    "reanchored_seq": 1,
                    "tour_path": [[100.0, 120.0], [180.0, 140.0]],
                    "telemetry": {"loop": 2, "estimated_s": 120.0, "elapsed_s": 45.2, "rate_per_hour": 36.5},
                }
                self.assertTrue(
                    pub.publish(
                        active=True,
                        phase="fishing_tour",
                        island_id="isle_fish",
                        fishing_tour=tour,
                    )
                )
                # Increment reanchored_seq within throttle window -> must bypass throttle and flush.
                now[0] += 0.01
                tour2 = dict(tour, reanchored_seq=2)
                self.assertTrue(
                    pub.publish(
                        active=True,
                        phase="fishing_tour",
                        island_id="isle_fish",
                        fishing_tour=tour2,
                    )
                )
                self.assertEqual(pub.last_transport, "udp+disk")
                pkts = [p for p in _drain_udp(sock) if p.get("kind") == "minimap"]
                self.assertEqual(len(pkts), 2)
                ft = pkts[-1]["payload"]["fishing_tour"]
                self.assertEqual(ft["current_index"], 1)
                self.assertEqual(ft["visited_indices"], [0])
                self.assertEqual(ft["target_xy"], [180.0, 140.0])
                self.assertEqual(ft["heading_deg"], 128.5)
                self.assertEqual(ft["reanchored_seq"], 2)
                self.assertEqual(len(ft["tour_points"]), 2)
                self.assertEqual(pkts[-1]["payload"]["reanchored_seq"], 2)
        finally:
            sock.close()

    def test_vision_frame_udp_emission_and_clear(self) -> None:
        sock, port = _bind_udp_receiver()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ep = debug_hud.endpoint_path(root)
                ep.parent.mkdir(parents=True, exist_ok=True)
                ep.write_text(json.dumps({"host": "127.0.0.1", "port": port}), encoding="utf-8")

                sent = debug_hud.emit_vision_frame(
                    debug_hud.VisionFramePayload(
                        source_w=1920,
                        source_h=1080,
                        ttl_ms=2500,
                        headline="Auto Fishing",
                        status="Tracking fish shadow",
                        boxes=[
                            {
                                "x": 0.42,
                                "y": 0.55,
                                "w": 0.08,
                                "h": 0.06,
                                "category": "fish_shadow",
                                "label": "Fish Shadow",
                                "score": 0.91,
                                "color": "#38BDF8",
                                "normalized": True,
                            },
                            {"x": 0.1, "y": 0.1, "w": 0.0, "h": 0.1},  # invalid zero-width ignored
                        ],
                        waypoint={
                            "target_x": 1100.0,
                            "target_y": 520.0,
                            "label": "Spot #2",
                            "distance": 6.4,
                            "collision_warning": True,
                            "warning_text": "Eaves",
                        },
                        backpack_slots=[
                            {
                                "x": 0.62,
                                "y": 0.25,
                                "w": 0.05,
                                "h": 0.08,
                                "state": "scanning",
                                "index": 3,
                                "name": "Carp",
                                "confidence": 0.95,
                                "normalized": True,
                            }
                        ],
                        backpack_summary="Fish 12/14",
                    ),
                    root=root,
                )
                self.assertTrue(sent)
                self.assertTrue(debug_hud.clear_vision_frame(root=root))

                pkts = [p for p in _drain_udp(sock) if p.get("kind") == "vision"]
                self.assertEqual(len(pkts), 2)
                frame = pkts[0]
                self.assertEqual(frame["source_w"], 1920)
                self.assertEqual(frame["source_h"], 1080)
                self.assertEqual(frame["ttl_ms"], 2500)
                self.assertFalse(frame["clear"])
                self.assertEqual(frame["headline"], "Auto Fishing")
                self.assertEqual(len(frame["boxes"]), 1)
                self.assertEqual(frame["boxes"][0]["category"], "fish_shadow")
                self.assertAlmostEqual(frame["boxes"][0]["x"], 0.42 * 1920, places=1)
                self.assertEqual(frame["waypoint"]["target_x"], 1100.0)
                self.assertTrue(frame["waypoint"]["collision_warning"])
                self.assertEqual(len(frame["backpack_slots"]), 1)
                self.assertEqual(frame["backpack_slots"][0]["index"], 3)
                self.assertEqual(frame["backpack_slots"][0]["name"], "Carp")
                self.assertEqual(frame["backpack_summary"], "Fish 12/14")
                self.assertTrue(pkts[1]["clear"])
                self.assertEqual(pkts[1]["boxes"], [])
                self.assertEqual(pkts[1]["backpack_slots"], [])
        finally:
            sock.close()

    def test_fishing_tour_world_grid_and_sequence_points_scale_by_tile_px(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_path = root / "cache" / "runtime" / "minimap_state.json"
            pub = MinimapStatePublisher(state_path, udp_root=root, enable_udp=False)
            wt4_tour = {
                "tour_points": [
                    {"id": 1, "x": 10.0, "y": 12.0, "view_yaw_deg": 45.0},
                    [15.0, 20.0],
                ],
                "current_index": 0,
                "visited_indices": [],
                "target_xy": [10.0, 12.0],
                "heading_deg": 45.0,
                "reanchored_seq": 3,
                "coord_space": "world_grid",
            }
            self.assertTrue(
                pub.publish(
                    active=True,
                    phase="fishing_tour",
                    island_id="isle_wt4",
                    tile_px=10.0,
                    fishing_tour=wt4_tour,
                )
            )
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            ft = saved["fishing_tour"]
            self.assertEqual(len(ft["tour_points"]), 2)
            self.assertEqual(ft["tour_points"][0]["x"], 100.0)
            self.assertEqual(ft["tour_points"][0]["y"], 120.0)
            self.assertEqual(ft["tour_points"][1]["x"], 150.0)
            self.assertEqual(ft["tour_points"][1]["y"], 200.0)
            self.assertEqual(ft["target_xy"], [100.0, 120.0])
            self.assertEqual(ft["reanchored_seq"], 3)

    def test_fused_map_views_layer_extraction_and_atomic_export(self) -> None:
        img_cache = np.full((32, 32, 3), (86, 138, 86), dtype=np.uint8)
        img_scan = np.full((32, 32, 3), (120, 140, 160), dtype=np.uint8)
        views = SimpleNamespace(
            cache_view=SimpleNamespace(available=True, image=img_cache),
            scan_view=SimpleNamespace(available=True, image=img_scan),
            available_views=lambda: ("cache", "scan"),
            fusion_meta={"views": ["cache", "scan"]},
        )
        self.assertEqual(extract_map_views_layers(views), ["cache", "scan", "fused"])
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "isle_fused"
            result = export_fused_map_layers(views, out_dir)
            self.assertEqual(result["available_layers"], ["cache", "scan", "fused"])
            self.assertTrue((out_dir / "pano_cache.png").is_file())
            self.assertTrue((out_dir / "pano_scan.png").is_file())


if __name__ == "__main__":
    unittest.main()
