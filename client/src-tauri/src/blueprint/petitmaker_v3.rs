//! PetitMaker v3 JSON 蓝图编解码模块（兼容 petitmaker.com.cn 谷地工坊）

use serde_json::{json, Value};

use super::models::{BlueprintCell, BlueprintGrid, GridRect, HEXIA_HEIGHT, HEXIA_WIDTH};

pub const PETITMAKER_SAVE_VERSION: u64 = 3;
const FNV_BASIS: u32 = 0x811C_9DC5;
const FNV_PRIME: u32 = 0x0100_0193;
const MAX_RLE_CELLS: usize = 256 * 256;

pub fn fnv1a_32(text: &str) -> u32 {
    let mut hash = FNV_BASIS;
    for ch in text.encode_utf16() {
        hash = (hash ^ (ch as u32)).wrapping_mul(FNV_PRIME);
    }
    hash
}

pub fn compute_planet_template_id(width: usize, height: usize, zones: &[u8]) -> String {
    let mut rows_text = String::with_capacity(width * height + height);
    for y in 0..height {
        if y > 0 {
            rows_text.push('/');
        }
        let base = y * width;
        for x in 0..width {
            rows_text.push(char::from(b'0' + zones[base + x].min(2)));
        }
    }
    let payload = format!("{width}|{height}|0|0|0|0|0|{rows_text}|");
    format!("custom-{:08x}", fnv1a_32(&payload))
}

pub fn rle_encode(tokens: &[String]) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    let mut runs = Vec::new();
    let mut curr = &tokens[0];
    let mut count = 1usize;

    for tok in &tokens[1..] {
        if tok == curr {
            count += 1;
        } else {
            if count > 1 {
                runs.push(format!("{count}*{curr}"));
            } else {
                runs.push(curr.clone());
            }
            curr = tok;
            count = 1;
        }
    }
    if count > 1 {
        runs.push(format!("{count}*{curr}"));
    } else {
        runs.push(curr.clone());
    }
    runs.join(",")
}

pub fn rle_decode(encoded: &str) -> Result<Vec<String>, String> {
    if encoded.trim().is_empty() {
        return Ok(Vec::new());
    }
    let mut output = Vec::new();
    for part in encoded.split(',') {
        if let Some((cnt_str, tok)) = part.split_once('*') {
            let cnt: usize = cnt_str
                .trim()
                .parse()
                .map_err(|_| format!("Invalid RLE repeat count: '{part}'"))?;
            if output.len().saturating_add(cnt) > MAX_RLE_CELLS {
                return Err("Blueprint RLE decoded size exceeds safety limit".to_string());
            }
            for _ in 0..cnt {
                output.push(tok.to_string());
            }
        } else {
            if output.len() + 1 > MAX_RLE_CELLS {
                return Err("Blueprint RLE decoded size exceeds safety limit".to_string());
            }
            output.push(part.to_string());
        }
    }
    Ok(output)
}

pub fn format_terrain_token(terrain_type: u8, elevation: u8) -> String {
    if terrain_type == 0 || (terrain_type == 1 && elevation == 0) {
        return "_".to_string();
    }
    format!("t{terrain_type}:{elevation}")
}

/// 解析单个 PetitMaker 格子词条："_" -> (0, 0), "t1:2" 或 "t1:2:SSCS" -> (1, 2), "t2:0" -> (2, 0)
pub fn parse_cell_token(token: &str) -> (u8, u8) {
    let trimmed = token.trim();
    if trimmed.is_empty() || trimmed == "_" {
        return (0, 0);
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 4 && (bytes[0] == b't' || bytes[0] == b'T') {
        if let Some(first_colon) = trimmed.find(':') {
            if first_colon > 1 {
                if let Ok(t_type) = trimmed[1..first_colon].parse::<i32>() {
                    let rest = &trimmed[first_colon + 1..];
                    let elev_str = match rest.find(':') {
                        Some(second) => &rest[..second],
                        None => rest,
                    };
                    if let Ok(elev) = elev_str.parse::<i32>() {
                        return (t_type.clamp(0, 2) as u8, elev.clamp(0, 255) as u8);
                    }
                }
            }
        }
    }
    (0, 0)
}

pub fn parse_petitmaker_v3_json(
    json_text: &str,
    fallback_name: Option<&str>,
    source_path: Option<String>,
) -> Result<BlueprintGrid, String> {
    if json_text.trim().is_empty() {
        return Err("Blueprint JSON content is empty.".to_string());
    }

    let root: Value =
        serde_json::from_str(json_text).map_err(|e| format!("Invalid blueprint JSON: {e}"))?;
    let version = root.get("version").and_then(Value::as_u64).unwrap_or(0);
    if version != PETITMAKER_SAVE_VERSION {
        return Err(format!(
            "Only PetitMaker v{PETITMAKER_SAVE_VERSION} blueprints are supported (found version {version})."
        ));
    }

    let template_id = root
        .get("templateId")
        .and_then(Value::as_str)
        .unwrap_or("hexia")
        .to_string();
    let template_obj = root.get("template").and_then(Value::as_object);
    let terrain_obj = root.get("terrain").and_then(Value::as_object);

    let cells_rle = root
        .get("cells")
        .and_then(Value::as_str)
        .or_else(|| {
            terrain_obj
                .and_then(|o| o.get("cells"))
                .and_then(Value::as_str)
        })
        .ok_or_else(|| "Blueprint JSON is missing the 'cells' field.".to_string())?;

    let tokens = rle_decode(cells_rle)?;
    if tokens.is_empty() {
        return Err("Blueprint 'cells' decoded to empty grid.".to_string());
    }

    let is_hexia = template_id.eq_ignore_ascii_case("hexia");
    let mut width = template_obj
        .and_then(|o| o.get("width"))
        .and_then(Value::as_u64)
        .or_else(|| terrain_obj.and_then(|o| o.get("width")).and_then(Value::as_u64))
        .map(|v| v as usize)
        .unwrap_or(if is_hexia { HEXIA_WIDTH } else { 0 });
    let mut height = template_obj
        .and_then(|o| o.get("height"))
        .and_then(Value::as_u64)
        .or_else(|| terrain_obj.and_then(|o| o.get("height")).and_then(Value::as_u64))
        .map(|v| v as usize)
        .unwrap_or(if is_hexia { HEXIA_HEIGHT } else { 0 });

    if width == 0 || height == 0 {
        if tokens.len() == HEXIA_WIDTH * HEXIA_HEIGHT {
            width = HEXIA_WIDTH;
            height = HEXIA_HEIGHT;
        } else {
            return Err(format!(
                "Cannot infer blueprint dimensions (cells={}, templateId={}).",
                tokens.len(),
                template_id
            ));
        }
    }

    if tokens.len() != width * height {
        return Err(format!(
            "Blueprint cell count mismatch: expected {}x{}={}, got {}.",
            width,
            height,
            width * height,
            tokens.len()
        ));
    }

    let zone_tokens: Option<Vec<String>> = template_obj
        .and_then(|o| o.get("zones"))
        .and_then(Value::as_str)
        .and_then(|z| rle_decode(z).ok())
        .filter(|decoded| decoded.len() == width * height);

    let mut cells = Vec::with_capacity(width * height);
    for (idx, tok) in tokens.iter().enumerate() {
        let is_buildable = zone_tokens
            .as_ref()
            .map(|zt| zt[idx] == "2")
            .unwrap_or(true);
        let (terrain_type, elevation) = parse_cell_token(tok);
        cells.push(BlueprintCell::new(terrain_type, elevation, is_buildable));
    }

    let plaza_rect = if is_hexia && width == HEXIA_WIDTH && height == HEXIA_HEIGHT {
        Some(GridRect::hexia_plaza())
    } else {
        None
    };

    let object_count = root
        .get("objects")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);

    let name = template_obj
        .and_then(|o| o.get("name"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            fallback_name
                .filter(|s| !s.trim().is_empty())
                .map(ToString::to_string)
        })
        .unwrap_or_else(|| template_id.clone());

    Ok(BlueprintGrid {
        width,
        height,
        template_id,
        name,
        cells,
        plaza_rect,
        object_count,
        source_path,
    })
}

/// 将 BlueprintGrid 导出为兼容 PetitMaker v3 的 JSON 字符串
/// 自动应用 V-WTR-02（高地水体四向堤岸支撑）与 V-MTN-03（4层及以上 3x3 底座校验）
pub fn export_petitmaker_v3_json(
    grid: &BlueprintGrid,
    planet_name: Option<&str>,
    enforce_rules: bool,
) -> Result<String, String> {
    let w = grid.width;
    let h = grid.height;
    if w == 0 || h == 0 || grid.cells.len() != w * h {
        return Err("Invalid blueprint grid dimensions for export.".to_string());
    }

    let use_hexia = grid.template_id.eq_ignore_ascii_case("hexia")
        && w == HEXIA_WIDTH
        && h == HEXIA_HEIGHT;

    let mut zones = vec![0u8; w * h];
    let mut is_water = vec![false; w * h];
    let mut water_elev = vec![0u8; w * h];
    let mut land_elev = vec![0u8; w * h];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let cell = grid.cells[idx];
            if !cell.is_buildable {
                zones[idx] = 0;
                continue;
            }
            zones[idx] = 2;

            if use_hexia {
                if let Some(pr) = grid.plaza_rect {
                    if pr.contains(x, y) {
                        land_elev[idx] = 1;
                        continue;
                    }
                }
            }

            if cell.is_water() {
                is_water[idx] = true;
                water_elev[idx] = cell.elevation;
            } else {
                land_elev[idx] = cell.effective_land_elevation();
            }
        }
    }

    if enforce_rules {
        // V-WTR-02: 高地水体 (e >= 1) 四向相邻陆地高程须 >= e
        let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if !is_water[idx] || water_elev[idx] < 1 {
                    continue;
                }
                let we = water_elev[idx];
                for (dy, dx) in dirs {
                    let ny = y as isize + dy;
                    let nx = x as isize + dx;
                    if ny < 0 || nx < 0 || ny >= h as isize || nx >= w as isize {
                        continue;
                    }
                    let nidx = (ny as usize) * w + (nx as usize);
                    if zones[nidx] == 2 && !is_water[nidx] && land_elev[nidx] < we {
                        land_elev[nidx] = we;
                    }
                }
            }
        }

        // V-MTN-03: 4 层及以上山体须具备完整 3x3 底座 >= max(1, N - 3)
        let mut changed = true;
        while changed {
            changed = false;
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    if is_water[idx] || land_elev[idx] < 4 {
                        continue;
                    }
                    let lv = land_elev[idx];
                    let min_base = lv.saturating_sub(3).max(1);
                    if !has_3x3_base(&zones, &is_water, &water_elev, &land_elev, w, h, x, y, min_base)
                    {
                        land_elev[idx] = lv - 1;
                        changed = true;
                    }
                }
            }
        }
    }

    let mut cell_tokens = Vec::with_capacity(w * h);
    let mut zone_tokens = Vec::with_capacity(w * h);
    for idx in 0..(w * h) {
        zone_tokens.push(zones[idx].to_string());
        if zones[idx] != 2 {
            cell_tokens.push("_".to_string());
        } else if is_water[idx] {
            cell_tokens.push(format_terrain_token(2, water_elev[idx]));
        } else if land_elev[idx] > 0 {
            cell_tokens.push(format_terrain_token(1, land_elev[idx]));
        } else {
            cell_tokens.push("_".to_string());
        }
    }

    let saved_at = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    let cells_encoded = rle_encode(&cell_tokens);

    let payload = if use_hexia {
        json!({
            "version": PETITMAKER_SAVE_VERSION,
            "templateId": "hexia",
            "cells": cells_encoded,
            "objects": [],
            "metadata": {
                "savedAt": saved_at,
                "source": "maapetit-blueprint-guide"
            }
        })
    } else {
        let tid = compute_planet_template_id(w, h, &zones);
        let chunks_x = ((w + 15) / 16).max(1);
        let chunks_y = ((h + 15) / 16).max(1);
        let raw_name = planet_name.unwrap_or(&grid.name);
        let safe_name: String = raw_name.chars().take(24).collect();
        json!({
            "version": PETITMAKER_SAVE_VERSION,
            "templateId": tid,
            "template": {
                "id": tid,
                "name": safe_name,
                "width": w,
                "height": h,
                "zones": rle_encode(&zone_tokens),
                "landmarks": [],
                "chunkGrid": {
                    "origin": { "x": 0, "y": 0 },
                    "columns": chunks_x,
                    "rows": chunks_y
                }
            },
            "cells": cells_encoded,
            "objects": [],
            "metadata": {
                "savedAt": saved_at,
                "source": "maapetit-blueprint-guide"
            }
        })
    };

    serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Failed to serialize PetitMaker v3 JSON: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn has_3x3_base(
    zones: &[u8],
    is_water: &[bool],
    water_elev: &[u8],
    land_elev: &[u8],
    w: usize,
    h: usize,
    cx: usize,
    cy: usize,
    min_base: u8,
) -> bool {
    if cx == 0 || cy == 0 || cx + 1 >= w || cy + 1 >= h {
        return false;
    }
    for dy in -1isize..=1 {
        for dx in -1isize..=1 {
            let ny = (cy as isize + dy) as usize;
            let nx = (cx as isize + dx) as usize;
            let idx = ny * w + nx;
            if zones[idx] != 2 {
                return false;
            }
            let e = if is_water[idx] {
                water_elev[idx]
            } else {
                land_elev[idx]
            };
            if e < min_base {
                return false;
            }
        }
    }
    true
}
