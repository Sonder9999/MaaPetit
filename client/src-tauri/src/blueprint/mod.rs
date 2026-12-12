//! 蓝图施工与土建标记纯后端模块
//!
//! 独立封装为无副作用纯模块，便于后续与其他地图模块复用。

pub mod cache_reader;
pub mod diff_engine;
pub mod models;
pub mod petitmaker_v3;

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::fs;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use serde_json::json;

    use super::cache_reader::{
        discover_cache_sets, expand_btid_water_to_vertex_lattice, parse_btid, parse_nvdb,
        rasterize_navmesh, should_use_ublk,
    };
    use super::diff_engine::{compute_diff, compute_save_delta};
    use super::models::{
        BlueprintCell, BlueprintGrid, DiffCellKind, GridRect, LayerFilterKind, MapKey, WorldGrid,
        HEXIA_HEIGHT, HEXIA_OFFSET_X, HEXIA_OFFSET_Y, HEXIA_WIDTH, ZONE_GRASS,
    };
    use super::petitmaker_v3::{
        export_petitmaker_v3_json, parse_petitmaker_v3_json, rle_decode, rle_encode,
    };

    fn build_synthetic_btid(scene: u32, map_id: u32, cells: &[(i16, i16)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"BTID");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&scene.to_le_bytes());
        buf.extend_from_slice(&map_id.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
        buf.extend_from_slice(&1u32.to_le_bytes()); // region_count = 1
        // Region header (24 bytes)
        buf.extend_from_slice(&1u16.to_le_bytes()); // id
        buf.extend_from_slice(&1u16.to_le_bytes()); // type
        buf.extend_from_slice(&0i16.to_le_bytes()); // minX
        buf.extend_from_slice(&0i16.to_le_bytes()); // minZ
        buf.extend_from_slice(&0i16.to_le_bytes()); // maxX
        buf.extend_from_slice(&0i16.to_le_bytes()); // maxZ
        buf.extend_from_slice(&0f32.to_le_bytes()); // cx
        buf.extend_from_slice(&0f32.to_le_bytes()); // cz
        buf.extend_from_slice(&(cells.len() as u32).to_le_bytes());
        for &(gx, gz) in cells {
            buf.extend_from_slice(&gx.to_le_bytes());
            buf.extend_from_slice(&gz.to_le_bytes());
        }
        buf
    }

    fn build_synthetic_nvdb(
        map_id: u32,
        quads: &[(f32, f32, f32, f32, f32, u16)],
    ) -> Vec<u8> {
        // Build VAND tile payload
        let n_poly = quads.len() as i32;
        let n_vert = (quads.len() * 4) as i32;
        let mut tile = vec![0u8; 72];
        tile[0..4].copy_from_slice(b"VAND");
        tile[4..8].copy_from_slice(&16i32.to_le_bytes());
        tile[20..24].copy_from_slice(&n_poly.to_le_bytes());
        tile[24..28].copy_from_slice(&n_vert.to_le_bytes());

        for &(x0, z0, x1, z1, y, _) in quads {
            let verts = [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)];
            for (vx, vy, vz) in verts {
                tile.extend_from_slice(&vx.to_le_bytes());
                tile.extend_from_slice(&vy.to_le_bytes());
                tile.extend_from_slice(&vz.to_le_bytes());
            }
        }
        for (i, &(_, _, _, _, _, flags)) in quads.iter().enumerate() {
            let base = (i * 4) as u16;
            let mut poly = [0u8; 32];
            poly[0..2].copy_from_slice(&base.to_le_bytes());
            poly[2..4].copy_from_slice(&(base + 1).to_le_bytes());
            poly[4..6].copy_from_slice(&(base + 2).to_le_bytes());
            poly[6..8].copy_from_slice(&(base + 3).to_le_bytes());
            poly[24..26].copy_from_slice(&flags.to_le_bytes());
            poly[27] = 0; // kind = walkable poly
            poly[28] = 4; // 4 vertices
            tile.extend_from_slice(&poly);
        }

        let name = b"NavmeshSurface_0";
        let mut surface_body = Vec::new();
        surface_body.extend_from_slice(&(name.len() as u32).to_le_bytes());
        surface_body.extend_from_slice(name);
        surface_body.extend_from_slice(&1u32.to_le_bytes()); // tile_count = 1
        surface_body.extend_from_slice(&(tile.len() as u32).to_le_bytes());
        surface_body.extend_from_slice(&tile);
        surface_body.extend_from_slice(&[0u8; 16]); // trailing tile metadata

        let mut nvdb = Vec::new();
        nvdb.extend_from_slice(b"NVDB");
        nvdb.extend_from_slice(&map_id.to_le_bytes());
        nvdb.extend_from_slice(&0u32.to_le_bytes());
        nvdb.extend_from_slice(&0u32.to_le_bytes());
        nvdb.extend_from_slice(&1u32.to_le_bytes()); // surfaces = 1
        nvdb.extend_from_slice(&(surface_body.len() as u32).to_le_bytes());
        nvdb.extend_from_slice(&surface_body);
        nvdb
    }

    #[test]
    fn test_petitmaker_v3_roundtrip_and_corner_trims() {
        let total = HEXIA_WIDTH * HEXIA_HEIGHT;
        let mut tokens = vec!["_".to_string(); total];
        tokens[10 * HEXIA_WIDTH + 20] = "t1:2:SSCS".to_string();
        tokens[10 * HEXIA_WIDTH + 21] = "t1:3".to_string();
        tokens[15 * HEXIA_WIDTH + 30] = "t2:0".to_string();
        tokens[15 * HEXIA_WIDTH + 31] = "t2:1".to_string();

        let encoded = rle_encode(&tokens);
        let decoded = rle_decode(&encoded).unwrap();
        assert_eq!(decoded.len(), total);
        assert_eq!(decoded[10 * HEXIA_WIDTH + 20], "t1:2:SSCS");

        let json_str = json!({
            "version": 3,
            "templateId": "hexia",
            "cells": encoded,
            "objects": []
        })
        .to_string();

        let grid = parse_petitmaker_v3_json(&json_str, Some("HexiaTest"), None).unwrap();
        assert_eq!(grid.width, HEXIA_WIDTH);
        assert_eq!(grid.height, HEXIA_HEIGHT);
        assert!(grid.plaza_rect.is_some());
        assert_eq!(grid.cell(20, 10), BlueprintCell::new(1, 2, true));
        assert_eq!(grid.cell(21, 10), BlueprintCell::new(1, 3, true));
        assert_eq!(grid.cell(30, 15), BlueprintCell::new(2, 0, true));
        assert_eq!(grid.cell(31, 15), BlueprintCell::new(2, 1, true));

        // 导出后再次解析应保持关键格子一致
        let exported = export_petitmaker_v3_json(&grid, None, false).unwrap();
        let reparsed = parse_petitmaker_v3_json(&exported, None, None).unwrap();
        assert_eq!(reparsed.cell(20, 10), BlueprintCell::new(1, 2, true));
        assert_eq!(reparsed.cell(21, 10), BlueprintCell::new(1, 3, true));
        assert_eq!(reparsed.cell(30, 15), BlueprintCell::new(2, 0, true));
        assert_eq!(reparsed.cell(31, 15), BlueprintCell::new(2, 1, true));
    }

    #[test]
    fn test_petitmaker_v3_custom_template_zones_mask() {
        let zones: Vec<String> = ["0", "1", "2", "2", "2", "2", "2", "2", "0"]
            .into_iter()
            .map(ToString::to_string)
            .collect();
        let cells: Vec<String> = ["_", "_", "t1:1", "t1:2", "t2:0", "_", "t1:3", "_", "_"]
            .into_iter()
            .map(ToString::to_string)
            .collect();

        let json_str = json!({
            "version": 3,
            "templateId": "custom-deadbeef",
            "template": {
                "id": "custom-deadbeef",
                "name": "MiniIsland",
                "width": 3,
                "height": 3,
                "zones": rle_encode(&zones)
            },
            "cells": rle_encode(&cells),
            "objects": []
        })
        .to_string();

        let grid = parse_petitmaker_v3_json(&json_str, None, None).unwrap();
        assert_eq!(grid.name, "MiniIsland");
        assert!(!grid.cell(0, 0).is_buildable);
        assert!(!grid.cell(1, 0).is_buildable);
        assert!(grid.cell(2, 0).is_buildable);
        assert_eq!(grid.cell(2, 0).elevation, 1);
        assert!(grid.cell(1, 1).is_water());
        assert_eq!(grid.cell(0, 2).elevation, 3);
    }

    #[test]
    fn test_petitmaker_v3_rejects_invalid_version_and_bad_json() {
        assert!(parse_petitmaker_v3_json("{not valid json", None, None).is_err());

        let bad_ver = json!({
            "version": 2,
            "templateId": "hexia",
            "cells": "10*_",
            "objects": []
        })
        .to_string();
        assert!(parse_petitmaker_v3_json(&bad_ver, None, None).is_err());

        let bad_len = json!({
            "version": 3,
            "templateId": "hexia",
            "cells": "10*_",
            "objects": []
        })
        .to_string();
        assert!(parse_petitmaker_v3_json(&bad_len, None, None).is_err());
    }

    #[test]
    fn test_btid_binary_parser_and_invalid_magic() {
        let sample = [(416i16, 208i16), (417, 208), (418, 209)];
        let buf = build_synthetic_btid(2, 10000031, &sample);

        let parsed = parse_btid(&buf, Some(MapKey { scene: 2, map_id: 10000031 })).unwrap();
        assert_eq!(parsed, sample);

        let mut bad = buf.clone();
        bad[0] = b'X';
        assert!(parse_btid(&bad, None).is_err());
    }

    #[test]
    fn test_nvdb_parser_and_06m_elevation_quantization() {
        let grid = WorldGrid::default();
        let nvdb = build_synthetic_nvdb(
            10000031,
            &[
                (0.0, 0.0, 1.8, 1.8, 0.0, 1),
                (3.0, 0.0, 4.8, 1.8, 0.6, 1),
                (6.0, 0.0, 7.8, 1.8, 1.8, 8),
            ],
        );

        let polys = parse_nvdb(&nvdb, 0, Some(MapKey { scene: 2, map_id: 10000031 })).unwrap();
        assert_eq!(polys.len(), 3);

        let nav = rasterize_navmesh(&polys, grid, 4, false);
        let (c0, r0) = grid.world_position(0.9, 0.9);
        let (c1, r1) = grid.world_position(3.9, 0.9);
        let (c2, r2) = grid.world_position(6.9, 0.9);

        let h0 = nav.cell_height[r0.round() as usize * grid.width + c0.round() as usize];
        let h1 = nav.cell_height[r1.round() as usize * grid.width + c1.round() as usize];
        let h2 = nav.cell_height[r2.round() as usize * grid.width + c2.round() as usize];
        let f2 = nav.flags[r2.round() as usize * grid.width + c2.round() as usize];

        assert!((h0 - 0.0).abs() < 0.05);
        assert!((h1 - 0.6).abs() < 0.05);
        assert!((h2 - 1.8).abs() < 0.05);
        assert_eq!(f2, 8);
        assert_eq!((h0 as f64 / 0.6 + 0.5).floor() as i32, 0);
        assert_eq!((h1 as f64 / 0.6 + 0.5).floor() as i32, 1);
        assert_eq!((h2 as f64 / 0.6 + 0.5).floor() as i32, 3);
    }

    #[test]
    fn test_vertex_lattice_half_cell_alignment_and_2x2_water_expansion() {
        let grid = WorldGrid::default();
        let x0 = (78.583f32 - 81.0) * 0.6;
        let x1 = (99.417f32 - 81.0) * 0.6;
        let z0 = (89.0f32 - 91.5) * 0.6;
        let z1 = (89.0f32 - 64.5) * 0.6;

        let nvdb = build_synthetic_nvdb(10000030, &[(x0, z0, x1, z1, 0.6, 1)]);
        let polys = parse_nvdb(&nvdb, 0, Some(MapKey { scene: 2, map_id: 10000030 })).unwrap();
        let aligned = rasterize_navmesh(&polys, grid, 6, true);

        let r_mid = HEXIA_OFFSET_Y + 75;
        let c78 = HEXIA_OFFSET_X + 78;
        let c79 = HEXIA_OFFSET_X + 79;
        let c99 = HEXIA_OFFSET_X + 99;
        let c100 = HEXIA_OFFSET_X + 100;

        assert!(aligned.cell_height[r_mid * grid.width + c78].is_nan());
        assert!((aligned.cell_height[r_mid * grid.width + c79] - 0.6).abs() < 0.05);
        assert!((aligned.cell_height[r_mid * grid.width + c99] - 0.6).abs() < 0.05);
        assert!(aligned.cell_height[r_mid * grid.width + c100].is_nan());

        // 5x5 BTID 水池扩展为 6x6 PetitMaker 顶点水池
        let mut btid_water = vec![false; 20 * 20];
        let ground = vec![ZONE_GRASS; 20 * 20];
        for r in 5..=9 {
            for c in 5..=9 {
                btid_water[r * 20 + c] = true;
            }
        }
        let expanded = expand_btid_water_to_vertex_lattice(&btid_water, &ground, 20, 20);
        let water_count = expanded.iter().filter(|&&b| b).count();
        assert_eq!(water_count, 36);
        assert!(expanded[5 * 20 + 5]);
        assert!(expanded[10 * 20 + 10]);
        assert!(!expanded[4 * 20 + 5]);
        assert!(!expanded[11 * 20 + 10]);
    }

    #[test]
    fn test_stale_ublk_rejected_when_nvdb_or_btid_newer() {
        let t0 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let t_live_nav = t0 + Duration::from_secs(3600);
        let t_live_btid = t0 + Duration::from_secs(3660);

        assert!(!should_use_ublk(Some(t_live_nav), Some(t_live_btid), Some(t0)));
        assert!(!should_use_ublk(Some(t_live_nav), None, Some(t0)));
        assert!(!should_use_ublk(Some(t0), Some(t_live_btid), Some(t0)));
        assert!(!should_use_ublk(Some(t_live_nav), Some(t_live_btid), None));

        assert!(should_use_ublk(
            Some(t_live_nav),
            Some(t_live_btid),
            Some(t_live_btid)
        ));
        assert!(should_use_ublk(
            Some(t_live_nav),
            Some(t_live_btid),
            Some(t_live_btid - Duration::from_secs(3))
        ));
    }

    #[test]
    fn test_cache_discovery_picks_latest_navmesh_mtime() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let temp_root = std::env::temp_dir().join(format!("maapetit_bp_disc_{unique}"));
        let nav_dir = temp_root.join("Navmesh").join("Uid_90001");
        let btid_dir = temp_root.join("BlockTerrainInfo").join("Uid_90001");
        fs::create_dir_all(&nav_dir).unwrap();
        fs::create_dir_all(&btid_dir).unwrap();

        let older_nav = nav_dir.join("navmesh_2_10000031_111111.nav");
        let newer_nav = nav_dir.join("navmesh_2_10000031_999999.nav");
        fs::write(&older_nav, [1u8, 2, 3]).unwrap();
        std::thread::sleep(Duration::from_millis(30));
        fs::write(&newer_nav, [4u8, 5, 6]).unwrap();
        fs::write(
            btid_dir.join("2_10000031_OpenArea.bin"),
            build_synthetic_btid(2, 10000031, &[(416, 208)]),
        )
        .unwrap();

        let sets = discover_cache_sets(Some(&temp_root), None);
        let _ = fs::remove_dir_all(&temp_root);

        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].uid, "90001");
        assert_eq!(sets[0].map_key_prefix, "2_10000031");
        assert!(sets[0]
            .latest_navmesh_path
            .ends_with("navmesh_2_10000031_999999.nav"));
    }

    #[test]
    fn test_diff_engine_directional_deltas_and_water_states() {
        let mut target_cells = vec![BlueprintCell::new(0, 0, true); 25];
        let mut live_cells = vec![BlueprintCell::new(0, 0, true); 25];

        target_cells[0] = BlueprintCell::new(1, 1, true);
        live_cells[0] = BlueprintCell::new(1, 1, true);

        target_cells[1] = BlueprintCell::new(1, 2, true); // TooLow (+2)
        target_cells[2] = BlueprintCell::new(1, 1, true); // TooHigh (-1)
        live_cells[2] = BlueprintCell::new(1, 2, true);

        target_cells[3] = BlueprintCell::new(2, 0, true); // MissingWater
        live_cells[4] = BlueprintCell::new(2, 0, true); // ExtraWater

        target_cells[5] = BlueprintCell::new(2, 1, true); // WaterElevationMismatch (+1)
        live_cells[5] = BlueprintCell::new(2, 0, true);

        let plaza = Some(GridRect {
            x: 3,
            y: 3,
            width: 2,
            height: 2,
        });
        let target = BlueprintGrid {
            width: 5,
            height: 5,
            template_id: "custom-1".to_string(),
            name: "T".to_string(),
            cells: target_cells,
            plaza_rect: plaza,
            object_count: 0,
            source_path: None,
        };
        let live = BlueprintGrid {
            width: 5,
            height: 5,
            template_id: "custom-1".to_string(),
            name: "L".to_string(),
            cells: live_cells,
            plaza_rect: plaza,
            object_count: 0,
            source_path: None,
        };

        let diff = compute_diff(&target, Some(&live), &HashSet::new());
        assert_eq!(diff.cells[0].kind, DiffCellKind::AlignedFeature);
        assert_eq!(diff.cells[1].kind, DiffCellKind::TooLow);
        assert_eq!(diff.cells[1].elevation_delta, 2);
        assert_eq!(diff.cells[2].kind, DiffCellKind::TooHigh);
        assert_eq!(diff.cells[2].elevation_delta, -1);
        assert_eq!(diff.cells[3].kind, DiffCellKind::MissingWater);
        assert_eq!(diff.cells[4].kind, DiffCellKind::ExtraWater);
        assert_eq!(diff.cells[5].kind, DiffCellKind::WaterElevationMismatch);
        assert_eq!(diff.cells[3 * 5 + 3].kind, DiffCellKind::OutOfBounds);

        assert_eq!(diff.too_low_count, 1);
        assert_eq!(diff.too_high_count, 1);
        assert_eq!(diff.missing_water_count, 1);
        assert_eq!(diff.extra_water_count, 1);
        assert_eq!(diff.water_mismatch_count, 1);
        assert_eq!(diff.total_mismatch_count, 5);
    }

    #[test]
    fn test_connected_component_zones_and_manual_progress() {
        let mut target_cells = vec![BlueprintCell::new(0, 0, true); 20 * 20];
        let mut live_cells = vec![BlueprintCell::new(0, 0, true); 20 * 20];

        // Zone A: 3x3 L1 plateau (5/9 done)
        for y in 1..=3 {
            for x in 1..=3 {
                target_cells[y * 20 + x] = BlueprintCell::new(1, 1, true);
            }
        }
        for x in 1..=3 {
            live_cells[1 * 20 + x] = BlueprintCell::new(1, 1, true);
        }
        live_cells[2 * 20 + 1] = BlueprintCell::new(1, 1, true);
        live_cells[2 * 20 + 2] = BlueprintCell::new(1, 1, true);

        // Zone B: 2x3 lake (0/6 done)
        for y in 14..=16 {
            for x in 15..=16 {
                target_cells[y * 20 + x] = BlueprintCell::new(2, 0, true);
            }
        }

        let target = BlueprintGrid {
            width: 20,
            height: 20,
            template_id: "custom-z".to_string(),
            name: "Zones".to_string(),
            cells: target_cells,
            plaza_rect: Some(GridRect {
                x: 8,
                y: 8,
                width: 4,
                height: 4,
            }),
            object_count: 0,
            source_path: None,
        };
        let live_prev = BlueprintGrid {
            width: 20,
            height: 20,
            template_id: "custom-z".to_string(),
            name: "LivePrev".to_string(),
            cells: live_cells.clone(),
            plaza_rect: target.plaza_rect,
            object_count: 0,
            source_path: None,
        };

        let mut manual_done = HashSet::new();
        manual_done.insert("L1_1_1".to_string());
        let diff_prev = compute_diff(&target, Some(&live_prev), &manual_done);
        assert_eq!(diff_prev.zones.len(), 2);

        let plateau = diff_prev
            .zones
            .iter()
            .find(|z| z.layer_kind == LayerFilterKind::Elevation)
            .unwrap();
        assert_eq!(plateau.total_cells, 9);
        assert_eq!(plateau.done_cells, 5);
        assert_eq!(plateau.diff_cells, 4);
        assert!(plateau.manual_done);

        let lake = diff_prev
            .zones
            .iter()
            .find(|z| z.layer_kind == LayerFilterKind::Water)
            .unwrap();
        assert_eq!(lake.total_cells, 6);
        assert_eq!(lake.diff_cells, 6);
        assert!(!lake.manual_done);

        // Complete 2 more cells and verify SavePulseDelta
        live_cells[2 * 20 + 3] = BlueprintCell::new(1, 1, true);
        live_cells[3 * 20 + 1] = BlueprintCell::new(1, 1, true);
        let live_next = BlueprintGrid {
            cells: live_cells,
            ..live_prev
        };
        let diff_next = compute_diff(&target, Some(&live_next), &manual_done);
        let pulse = compute_save_delta(Some(&diff_prev), &diff_next, "16:30:00".to_string());
        assert_eq!(pulse.newly_completed, 2);
        assert_eq!(pulse.regressed, 0);
        assert_eq!(pulse.remaining_issues, 8);
    }
}
