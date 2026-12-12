//! 分层 2D 施工 Diff 与 4-邻域连通分量区块拆解引擎

use std::collections::{HashSet, VecDeque};

use super::models::{
    BlueprintCell, BlueprintDiffResult, BlueprintGrid, BlueprintZoneItem, DiffCell, DiffCellKind,
    LayerFilterKind, SavePulseDelta,
};

pub const DEFAULT_MAX_ELEVATION_LAYER: u8 = 4;

pub fn detect_max_elevation_layer(
    live: Option<&BlueprintGrid>,
    target: Option<&BlueprintGrid>,
) -> u8 {
    if live.is_none() && target.is_none() {
        return DEFAULT_MAX_ELEVATION_LAYER;
    }
    let max_live = live.map(BlueprintGrid::max_elevation_layer).unwrap_or(0);
    let max_target = target.map(BlueprintGrid::max_elevation_layer).unwrap_or(0);
    max_live.max(max_target).max(1)
}

pub fn compute_diff(
    target: &BlueprintGrid,
    live: Option<&BlueprintGrid>,
    manual_done_keys: &HashSet<String>,
) -> BlueprintDiffResult {
    let w = target.width;
    let h = target.height;
    let has_live = live.map(|l| l.width == w && l.height == h).unwrap_or(false);

    let mut cells = vec![
        DiffCell {
            kind: DiffCellKind::OutOfBounds,
            elevation_delta: 0,
            live: BlueprintCell::default(),
            target: BlueprintCell::default(),
            zone_id: 0,
        };
        w * h
    ];

    let mut total_target_features = 0usize;
    let mut completed_target_features = 0usize;
    let mut too_low = 0usize;
    let mut too_high = 0usize;
    let mut missing_water = 0usize;
    let mut extra_water = 0usize;
    let mut water_mismatch = 0usize;

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let t = target.cells[idx];
            let l = if has_live {
                live.unwrap().cells[idx]
            } else {
                BlueprintCell::new(0, 0, t.is_buildable)
            };

            let is_plaza = target.plaza_rect.map(|pr| pr.contains(x, y)).unwrap_or(false);
            let buildable = t.is_buildable && (!has_live || l.is_buildable || !t.is_ground());
            if !buildable || is_plaza {
                cells[idx] = DiffCell {
                    kind: DiffCellKind::OutOfBounds,
                    elevation_delta: 0,
                    live: l,
                    target: t,
                    zone_id: 0,
                };
                continue;
            }

            let is_target_feature = !t.is_ground();
            if is_target_feature {
                total_target_features += 1;
            }

            let (kind, delta) = if t.is_water() && l.is_water() {
                if t.elevation == l.elevation {
                    completed_target_features += 1;
                    (DiffCellKind::AlignedFeature, 0)
                } else {
                    water_mismatch += 1;
                    let d = (t.elevation as i16 - l.elevation as i16).clamp(-127, 127) as i8;
                    (DiffCellKind::WaterElevationMismatch, d)
                }
            } else if t.is_water() && !l.is_water() {
                missing_water += 1;
                (DiffCellKind::MissingWater, (t.elevation as i16).clamp(0, 127) as i8)
            } else if !t.is_water() && l.is_water() {
                extra_water += 1;
                (DiffCellKind::ExtraWater, (-(l.elevation as i16)).clamp(-127, 0) as i8)
            } else {
                let te = t.effective_land_elevation() as i16;
                let le = l.effective_land_elevation() as i16;
                if te == le {
                    if is_target_feature {
                        completed_target_features += 1;
                    }
                    let k = if te == 0 {
                        DiffCellKind::AlignedEmpty
                    } else {
                        DiffCellKind::AlignedFeature
                    };
                    (k, 0)
                } else if te > le {
                    too_low += 1;
                    (DiffCellKind::TooLow, (te - le).clamp(1, 127) as i8)
                } else {
                    too_high += 1;
                    (DiffCellKind::TooHigh, (te - le).clamp(-127, -1) as i8)
                }
            };

            cells[idx] = DiffCell {
                kind,
                elevation_delta: delta,
                live: l,
                target: t,
                zone_id: 0,
            };
        }
    }

    let zones = partition_zones(target, &mut cells, manual_done_keys);
    let total_mismatch = too_low + too_high + missing_water + extra_water + water_mismatch;
    let completion_percent = if total_target_features > 0 {
        ((completed_target_features as f64 * 1000.0) / total_target_features as f64).round() / 10.0
    } else if total_mismatch == 0 {
        100.0
    } else {
        0.0
    };

    let max_elevation_layer = detect_max_elevation_layer(live, Some(target));

    BlueprintDiffResult {
        width: w,
        height: h,
        cells,
        zones,
        total_target_feature_cells: total_target_features,
        completed_target_feature_cells: completed_target_features,
        too_low_count: too_low,
        too_high_count: too_high,
        missing_water_count: missing_water,
        extra_water_count: extra_water,
        water_mismatch_count: water_mismatch,
        total_mismatch_count: total_mismatch,
        completion_percent,
        max_elevation_layer,
        plaza_rect: target.plaza_rect,
        has_live_data: has_live,
    }
}

pub fn compute_save_delta(
    previous: Option<&BlueprintDiffResult>,
    current: &BlueprintDiffResult,
    synced_at: String,
) -> SavePulseDelta {
    let mut newly_completed = 0usize;
    let mut regressed = 0usize;

    if let Some(prev) = previous {
        if prev.width == current.width && prev.height == current.height {
            for (p, c) in prev.cells.iter().zip(current.cells.iter()) {
                let prev_bad = p.is_mismatch();
                let curr_bad = c.is_mismatch();
                if prev_bad && !curr_bad {
                    newly_completed += 1;
                } else if !prev_bad && curr_bad {
                    regressed += 1;
                }
            }
        }
    }

    SavePulseDelta {
        synced_at,
        newly_completed,
        regressed,
        total_done: current.completed_target_feature_cells,
        total_target: current.total_target_feature_cells,
        remaining_issues: current.total_mismatch_count,
    }
}

struct RawZone {
    layer_kind: LayerFilterKind,
    layer_number: u8,
    tag: String,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
    total: usize,
    done: usize,
    coords: Vec<(usize, usize)>,
}

fn bucket_of(c: BlueprintCell) -> i16 {
    if c.is_water() {
        -1
    } else if c.is_mountain() {
        c.elevation as i16
    } else {
        0
    }
}

fn partition_zones(
    target: &BlueprintGrid,
    cells: &mut [DiffCell],
    manual_done_keys: &HashSet<String>,
) -> Vec<BlueprintZoneItem> {
    let w = target.width;
    let h = target.height;
    let mut visited = vec![false; w * h];
    let mut raw_zones: Vec<RawZone> = Vec::new();
    let mut queue = VecDeque::new();
    let dirs: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if visited[idx] {
                continue;
            }
            let diff = cells[idx];
            if diff.kind == DiffCellKind::OutOfBounds {
                continue;
            }
            let bucket = bucket_of(diff.target);
            if bucket == 0 {
                continue;
            }

            visited[idx] = true;
            queue.push_back((x, y));

            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut total = 0usize;
            let mut done = 0usize;
            let mut coords = Vec::new();

            while let Some((cx, cy)) = queue.pop_front() {
                coords.push((cx, cy));
                total += 1;
                if !cells[cy * w + cx].is_mismatch() {
                    done += 1;
                }
                if cx < min_x {
                    min_x = cx;
                }
                if cx > max_x {
                    max_x = cx;
                }
                if cy < min_y {
                    min_y = cy;
                }
                if cy > max_y {
                    max_y = cy;
                }

                for (dx, dy) in dirs {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx < 0 || ny < 0 || (nx as usize) >= w || (ny as usize) >= h {
                        continue;
                    }
                    let (nx, ny) = (nx as usize, ny as usize);
                    let nidx = ny * w + nx;
                    if visited[nidx] {
                        continue;
                    }
                    if cells[nidx].kind == DiffCellKind::OutOfBounds {
                        continue;
                    }
                    if bucket_of(cells[nidx].target) != bucket {
                        continue;
                    }
                    visited[nidx] = true;
                    queue.push_back((nx, ny));
                }
            }

            let (layer_kind, layer_number, tag) = if bucket == -1 {
                (LayerFilterKind::Water, 0u8, "W".to_string())
            } else {
                (
                    LayerFilterKind::Elevation,
                    bucket as u8,
                    format!("L{bucket}"),
                )
            };

            raw_zones.push(RawZone {
                layer_kind,
                layer_number,
                tag,
                min_x,
                min_y,
                max_x,
                max_y,
                total,
                done,
                coords,
            });
        }
    }

    let mut filtered: Vec<RawZone> = if raw_zones.len() > 12 {
        raw_zones.into_iter().filter(|z| z.total >= 3).collect()
    } else {
        raw_zones
    };

    filtered.sort_by(|a, b| {
        let a_diff = a.total.saturating_sub(a.done);
        let b_diff = b.total.saturating_sub(b.done);
        let a_work = a_diff > 0;
        let b_work = b_diff > 0;
        b_work
            .cmp(&a_work)
            .then_with(|| b_diff.cmp(&a_diff))
            .then_with(|| b.total.cmp(&a.total))
            .then_with(|| a.min_y.cmp(&b.min_y))
            .then_with(|| a.min_x.cmp(&b.min_x))
    });

    let (ref_x, ref_y) = match target.plaza_rect {
        Some(pr) => (pr.x as f64 + pr.width as f64 * 0.5, pr.y as f64 + pr.height as f64 * 0.5),
        None => (w as f64 * 0.5, h as f64 * 0.5),
    };

    let mut result = Vec::with_capacity(filtered.len());
    for (idx, z) in filtered.into_iter().enumerate() {
        let zone_id = idx + 1;
        for (cx, cy) in &z.coords {
            cells[*cy * w + *cx].zone_id = zone_id;
        }
        let width = z.max_x - z.min_x + 1;
        let height = z.max_y - z.min_y + 1;
        let center_x = (z.min_x + z.max_x + 1) as f64 * 0.5;
        let center_y = (z.min_y + z.max_y + 1) as f64 * 0.5;
        let compass = format_compass(center_x - ref_x, center_y - ref_y);
        let zone_key = format!("{}_{}_{}", z.tag, z.min_x, z.min_y);
        let manual_done = manual_done_keys.contains(&zone_key);
        let diff_cells = z.total.saturating_sub(z.done);
        let progress_percent = if z.total > 0 {
            ((z.done as f64 * 1000.0) / z.total as f64).round() / 10.0
        } else {
            100.0
        };

        let name = format!("{compass} {} #{zone_id}", z.tag);
        result.push(BlueprintZoneItem {
            id: zone_id,
            zone_key,
            name,
            layer_tag: z.tag,
            layer_kind: z.layer_kind,
            layer_number: z.layer_number,
            min_x: z.min_x,
            min_y: z.min_y,
            max_x: z.max_x,
            max_y: z.max_y,
            width,
            height,
            center_x,
            center_y,
            total_cells: z.total,
            done_cells: z.done,
            diff_cells,
            progress_percent,
            manual_done,
        });
    }

    result
}

fn format_compass(dx: f64, dy: f64) -> &'static str {
    const DEAD: f64 = 14.0;
    match (dy < -DEAD, dy > DEAD, dx < -DEAD, dx > DEAD) {
        (true, _, true, _) => "NW",
        (true, _, _, true) => "NE",
        (true, _, _, _) => "N",
        (_, true, true, _) => "SW",
        (_, true, _, true) => "SE",
        (_, true, _, _) => "S",
        (_, _, true, _) => "W",
        (_, _, _, true) => "E",
        _ => "C",
    }
}
