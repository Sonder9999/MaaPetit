//! 本地游戏地形缓存（NVDB + BTID）只读解析与几何融合模块
//!
//! 严格只读访问本地缓存文件，不修改任何游戏文件、不注入进程。
//! 复刻经过验证的几何对齐规则：
//! - NVDB `+0.5` 顶点晶格对齐，消除广场与高台半格溢出；
//! - BTID 水体 `2x2` 角点扩展，将 5x5 BTID 水池准确对齐至 6x6 PetitMaker 顶点水池；
//! - 自动跳过陈旧的 `SceneUgcCache` UBLK 文件，优先采用保存退出建设模式后刷新的最新 NVDB + BTID。

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::models::{
    BlueprintCell, BlueprintGrid, DiscoveredCacheSet, GridRect, MapKey, WorldGrid, HEXIA_HEIGHT,
    HEXIA_OFFSET_X, HEXIA_OFFSET_Y, HEXIA_WIDTH, ZONE_BEACH, ZONE_GRASS, ZONE_SEA,
};

pub const KNOWN_BTID_LAYERS: &[&str] = &[
    "Beach",
    "Cliff",
    "Farmland",
    "Fishing",
    "OpenArea",
    "RiverBank",
    "SeaCatchingArea",
];

const MAX_CACHE_FILE_BYTES: u64 = 64 * 1024 * 1024;
const METERS_PER_TIER: f64 = 0.6;
const SUBMERGED_WATERFALL_BED_METERS: f32 = -0.35;
const UBLK_FRESHNESS_TOLERANCE_SECS: u64 = 5;

#[derive(Debug, Clone)]
pub struct NavPolygon {
    pub vertices: Vec<(f32, f32, f32)>,
    pub flags: u16,
}

#[derive(Debug, Clone)]
pub struct NavGrid {
    pub width: usize,
    pub height: usize,
    pub cell_height: Vec<f32>,
    pub flags: Vec<u16>,
    pub coverage: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LiveCacheLoadOutput {
    pub grid: BlueprintGrid,
    pub uid: String,
    pub map_key: MapKey,
    pub navmesh_path: String,
    pub layer_count: usize,
    pub synced_at: String,
    pub ublk_skipped: bool,
}

fn read_u16_le(data: &[u8], off: usize) -> Result<u16, String> {
    let slice = data
        .get(off..off + 2)
        .ok_or_else(|| "Unexpected EOF reading u16".to_string())?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_i16_le(data: &[u8], off: usize) -> Result<i16, String> {
    let slice = data
        .get(off..off + 2)
        .ok_or_else(|| "Unexpected EOF reading i16".to_string())?;
    Ok(i16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(data: &[u8], off: usize) -> Result<u32, String> {
    let slice = data
        .get(off..off + 4)
        .ok_or_else(|| "Unexpected EOF reading u32".to_string())?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_i32_le(data: &[u8], off: usize) -> Result<i32, String> {
    let slice = data
        .get(off..off + 4)
        .ok_or_else(|| "Unexpected EOF reading i32".to_string())?;
    Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_f32_le(data: &[u8], off: usize) -> Result<f32, String> {
    let slice = data
        .get(off..off + 4)
        .ok_or_else(|| "Unexpected EOF reading f32".to_string())?;
    Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// 校验文件大小上限并执行只读字节读取
pub fn read_file_bounded(path: &Path) -> Result<Vec<u8>, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("Failed to stat cache file '{}': {e}", path.display()))?;
    if meta.len() > MAX_CACHE_FILE_BYTES {
        return Err(format!(
            "Cache file '{}' exceeds {} MB safety limit ({} bytes).",
            path.display(),
            MAX_CACHE_FILE_BYTES / (1024 * 1024),
            meta.len()
        ));
    }
    fs::read(path).map_err(|e| format!("Failed to read cache file '{}': {e}", path.display()))
}

/// 仅当 UBLK 不早于最新 NVDB/BTID（5 秒容差内）时才允许使用；
/// 游戏内编辑地形后 NVDB/BTID 会立刻刷新，而 SceneUgcCache UBLK 可能滞后数小时。
pub fn should_use_ublk(
    navmesh_utc: Option<SystemTime>,
    latest_btid_utc: Option<SystemTime>,
    ublk_utc: Option<SystemTime>,
) -> bool {
    let Some(ublk_time) = ublk_utc else {
        return false;
    };
    let latest_live = match (navmesh_utc, latest_btid_utc) {
        (Some(a), Some(b)) => Some(if a >= b { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let Some(live_time) = latest_live else {
        return true;
    };
    let threshold = live_time
        .checked_sub(Duration::from_secs(UBLK_FRESHNESS_TOLERANCE_SECS))
        .unwrap_or(UNIX_EPOCH);
    ublk_time >= threshold
}

/// 解析 BTID v2 二进制文件，返回全部 (gx, gz) 格坐标
pub fn parse_btid(data: &[u8], expected_key: Option<MapKey>) -> Result<Vec<(i16, i16)>, String> {
    if data.len() < 24 {
        return Err("Truncated BTID header.".to_string());
    }
    if &data[0..4] != b"BTID" {
        return Err("Invalid BTID magic.".to_string());
    }
    let version = read_u32_le(data, 4)?;
    let scene = read_u32_le(data, 8)?;
    let map_id = read_u32_le(data, 12)?;
    let region_count = read_u32_le(data, 20)? as usize;

    if version != 2 {
        return Err(format!("Unsupported BTID version: {version}"));
    }
    if let Some(key) = expected_key {
        if scene != key.scene || map_id != key.map_id {
            return Err(format!(
                "BTID belongs to {scene}_{map_id}, expected {}.",
                key.prefix()
            ));
        }
    }

    let mut offset = 24usize;
    let mut all_cells = Vec::new();
    for _ in 0..region_count {
        if offset + 24 > data.len() {
            return Err("Truncated BTID region header.".to_string());
        }
        let count = read_u32_le(data, offset + 20)? as usize;
        offset += 24;
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| "BTID cell count overflow.".to_string())?;
        if offset + byte_len > data.len() {
            return Err("Truncated BTID region cells.".to_string());
        }
        all_cells.reserve(count);
        for i in 0..count {
            let gx = read_i16_le(data, offset + i * 4)?;
            let gz = read_i16_le(data, offset + i * 4 + 2)?;
            all_cells.push((gx, gz));
        }
        offset += byte_len;
    }

    if offset != data.len() {
        return Err("Unexpected trailing bytes after BTID regions.".to_string());
    }
    Ok(all_cells)
}

/// 解析 NVDB 二进制文件指定 Surface（通常为 0 即 NavmeshSurface_0）
pub fn parse_nvdb(
    data: &[u8],
    surface: usize,
    expected_key: Option<MapKey>,
) -> Result<Vec<NavPolygon>, String> {
    if data.len() < 20 {
        return Err("Truncated NVDB header.".to_string());
    }
    if &data[0..4] != b"NVDB" {
        return Err("Invalid NVDB magic.".to_string());
    }
    let map_id = read_u32_le(data, 4)?;
    let surfaces = read_u32_le(data, 16)? as usize;
    if surface >= surfaces {
        return Err(format!(
            "Requested NVDB surface {surface} out of range (total {surfaces})."
        ));
    }
    if let Some(key) = expected_key {
        if map_id != key.map_id {
            return Err(format!(
                "NVDB map_id {map_id} does not match expected {}.",
                key.map_id
            ));
        }
    }

    let mut offset = 20usize;
    for index in 0..=surface {
        if offset + 8 > data.len() {
            return Err("Truncated NVDB surface header.".to_string());
        }
        let size = read_u32_le(data, offset)? as usize;
        let name_len = read_u32_le(data, offset + 4)? as usize;
        let end = offset
            .checked_add(4)
            .and_then(|v| v.checked_add(size))
            .ok_or_else(|| "NVDB surface size overflow.".to_string())?;
        let mut cursor = offset
            .checked_add(8)
            .and_then(|v| v.checked_add(name_len))
            .ok_or_else(|| "NVDB surface name overflow.".to_string())?;
        if cursor + 4 > end || end > data.len() {
            return Err("Truncated NVDB surface.".to_string());
        }
        offset = end;
        if index < surface {
            continue;
        }

        let tile_count = read_u32_le(data, cursor)? as usize;
        cursor += 4;
        let mut polygons = Vec::new();

        for _ in 0..tile_count {
            if cursor + 4 > end {
                return Err("Truncated NVDB tile length.".to_string());
            }
            let length = read_u32_le(data, cursor)? as usize;
            let start = cursor + 4;
            cursor = start
                .checked_add(length)
                .and_then(|v| v.checked_add(16))
                .ok_or_else(|| "NVDB tile length overflow.".to_string())?;
            if length < 72 || cursor > end {
                return Err("Truncated NVDB tile.".to_string());
            }
            if &data[start..start + 4] != b"VAND" {
                return Err("Unsupported navmesh tile magic.".to_string());
            }
            let tile_version = read_i32_le(data, start + 4)?;
            if tile_version != 16 {
                return Err(format!("Unsupported navmesh tile version: {tile_version}"));
            }
            let n_poly = read_i32_le(data, start + 20)?;
            let n_vert = read_i32_le(data, start + 24)?;
            if n_poly < 0 || n_vert < 0 {
                return Err("Negative NVDB polygon or vertex count.".to_string());
            }
            let n_poly = n_poly as usize;
            let n_vert = n_vert as usize;
            let verts_start = start + 72;
            let poly_start = verts_start + n_vert * 12;
            if poly_start + n_poly * 32 > start + length {
                return Err("Invalid NVDB vertex or polygon bounds.".to_string());
            }

            let mut verts = Vec::with_capacity(n_vert);
            for v in 0..n_vert {
                let vo = verts_start + v * 12;
                let vx = read_f32_le(data, vo)?;
                let vy = read_f32_le(data, vo + 4)?;
                let vz = read_f32_le(data, vo + 8)?;
                verts.push((vx, vy, vz));
            }

            for p in 0..n_poly {
                let po = poly_start + p * 32;
                let kind = data[po + 27];
                if kind != 0 {
                    continue;
                }
                let n = data[po + 28] as usize;
                if !(3..=6).contains(&n) {
                    return Err("Invalid NVDB polygon vertex count.".to_string());
                }
                let flags = read_u16_le(data, po + 24)?;
                let mut poly_verts = Vec::with_capacity(n);
                for k in 0..n {
                    let v_idx = read_u16_le(data, po + k * 2)? as usize;
                    if v_idx >= n_vert {
                        return Err("NVDB polygon vertex index out of range.".to_string());
                    }
                    poly_verts.push(verts[v_idx]);
                }
                polygons.push(NavPolygon {
                    vertices: poly_verts,
                    flags,
                });
            }
        }
        return Ok(polygons);
    }

    Err("Missing NVDB surface.".to_string())
}

/// 纯 Rust 多采样光栅化 NVDB 多边形至 WorldGrid，支持 +0.5 顶点晶格对齐
pub fn rasterize_navmesh(
    polygons: &[NavPolygon],
    grid: WorldGrid,
    samples: usize,
    vertex_aligned: bool,
) -> NavGrid {
    let samples = samples.max(1);
    let sh = grid.height * samples;
    let sw = grid.width * samples;
    let lattice_shift = if vertex_aligned { 0.5 } else { 0.0 };

    let mut height_buf = vec![f32::NAN; sh * sw];
    let mut flag_buf = vec![0u16; sh * sw];

    let mut order: Vec<usize> = (0..polygons.len()).collect();
    order.sort_by(|&a, &b| {
        let avg_a = polygons[a].vertices.iter().map(|v| v.1 as f64).sum::<f64>()
            / polygons[a].vertices.len().max(1) as f64;
        let avg_b = polygons[b].vertices.iter().map(|v| v.1 as f64).sum::<f64>()
            / polygons[b].vertices.len().max(1) as f64;
        avg_a
            .partial_cmp(&avg_b)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    for idx in order {
        let poly = &polygons[idx];
        let n = poly.vertices.len();
        if n < 3 {
            continue;
        }
        let mut xy = Vec::with_capacity(n);
        let mut min_px = i32::MAX;
        let mut min_py = i32::MAX;
        let mut max_px = i32::MIN;
        let mut max_py = i32::MIN;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut sum_y = 0.0f64;

        for &(vx, vy, vz) in &poly.vertices {
            let (mut ex, mut ey) = grid.world_to_cell_edge(vx as f64, vz as f64);
            ex += lattice_shift;
            ey += lattice_shift;
            xy.push((ex, ey));

            let px = (ex * samples as f64 - 0.5).floor() as i32;
            let py = (ey * samples as f64 - 0.5).floor() as i32;
            let px_hi = (ex * samples as f64 - 0.5).ceil() as i32;
            let py_hi = (ey * samples as f64 - 0.5).ceil() as i32;
            if px < min_px {
                min_px = px;
            }
            if py < min_py {
                min_py = py;
            }
            if px_hi > max_px {
                max_px = px_hi;
            }
            if py_hi > max_py {
                max_py = py_hi;
            }
            if vy < min_y {
                min_y = vy;
            }
            if vy > max_y {
                max_y = vy;
            }
            sum_y += vy as f64;
        }

        let left = min_px.max(0) as usize;
        let top = min_py.max(0) as usize;
        let right = ((max_px + 1).max(0) as usize).min(sw);
        let bottom = ((max_py + 1).max(0) as usize).min(sh);
        if right <= left || bottom <= top {
            continue;
        }

        let plane = fit_plane(&xy, &poly.vertices);
        let avg_y = (sum_y / n as f64) as f32;

        for py in top..bottom {
            let gy = (py as f64 + 0.5) / samples as f64;
            let row_off = py * sw;
            for px in left..right {
                let gx = (px as f64 + 0.5) / samples as f64;
                if !point_in_polygon(gx, gy, &xy) {
                    continue;
                }
                let val = match plane {
                    Some((a, b, c)) => ((gx * a + gy * b + c) as f32).clamp(min_y, max_y),
                    None => avg_y,
                };
                let cur = height_buf[row_off + px];
                if cur.is_nan() || cur <= val + 0.0001 {
                    height_buf[row_off + px] = val;
                    flag_buf[row_off + px] = poly.flags;
                }
            }
        }
    }

    // 聚合至每个格子（中位数高程、众数 flags、覆盖率）
    let total_samples = samples * samples;
    let mut out_height = vec![f32::NAN; grid.width * grid.height];
    let mut out_flags = vec![0u16; grid.width * grid.height];
    let mut out_cov = vec![0.0f32; grid.width * grid.height];
    let mut cell_heights = Vec::with_capacity(total_samples);
    let mut flag_counts: HashMap<u16, usize> = HashMap::with_capacity(8);

    for r in 0..grid.height {
        let y0 = r * samples;
        for c in 0..grid.width {
            let x0 = c * samples;
            cell_heights.clear();
            flag_counts.clear();

            for dy in 0..samples {
                let row_off = (y0 + dy) * sw + x0;
                for dx in 0..samples {
                    let h = height_buf[row_off + dx];
                    if !h.is_nan() {
                        cell_heights.push(h);
                        let f = flag_buf[row_off + dx];
                        *flag_counts.entry(f).or_insert(0) += 1;
                    }
                }
            }

            let out_idx = r * grid.width + c;
            if cell_heights.is_empty() {
                continue;
            }
            cell_heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = cell_heights.len() / 2;
            out_height[out_idx] = if cell_heights.len() % 2 == 1 {
                cell_heights[mid]
            } else {
                0.5 * (cell_heights[mid - 1] + cell_heights[mid])
            };
            out_cov[out_idx] = cell_heights.len() as f32 / total_samples as f32;

            let mut best_flag = 0u16;
            let mut best_cnt = 0usize;
            for (&f, &cnt) in &flag_counts {
                if cnt > best_cnt {
                    best_cnt = cnt;
                    best_flag = f;
                }
            }
            out_flags[out_idx] = best_flag;
        }
    }

    NavGrid {
        width: grid.width,
        height: grid.height,
        cell_height: out_height,
        flags: out_flags,
        coverage: out_cov,
    }
}

fn point_in_polygon(px: f64, py: f64, poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let intersect =
            ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// 通过正规方程 A^T A x = A^T b（3x3 高斯消元）拟合多边形平面 y = a*x + b*z + c
fn fit_plane(xy: &[(f64, f64)], verts: &[(f32, f32, f32)]) -> Option<(f64, f64, f64)> {
    let mut m = [[0.0f64; 4]; 3];
    for (i, &(x, y)) in xy.iter().enumerate() {
        let h = verts[i].1 as f64;
        let row = [x, y, 1.0];
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] += row[r] * row[c];
            }
            m[r][3] += row[r] * h;
        }
    }

    for col in 0..3 {
        let mut pivot = col;
        let mut max_abs = m[col][col].abs();
        for r in (col + 1)..3 {
            if m[r][col].abs() > max_abs {
                max_abs = m[r][col].abs();
                pivot = r;
            }
        }
        if max_abs < 1e-10 {
            return None;
        }
        m.swap(col, pivot);
        let div = m[col][col];
        for c in col..4 {
            m[col][c] /= div;
        }
        for r in 0..3 {
            if r == col {
                continue;
            }
            let factor = m[r][col];
            for c in col..4 {
                m[r][c] -= factor * m[col][c];
            }
        }
    }

    let (a, b, c) = (m[0][3], m[1][3], m[2][3]);
    if a.is_finite() && b.is_finite() && c.is_finite() {
        Some((a, b, c))
    } else {
        None
    }
}

/// 将 BTID 水体（单元晶格）向右下 2x2 扩展至 PetitMaker 顶点晶格，
/// 使 5x5 BTID 水池准确映射为 6x6 顶点水池。
pub fn expand_btid_water_to_vertex_lattice(
    btid_water: &[bool],
    ground: &[u8],
    width: usize,
    height: usize,
) -> Vec<bool> {
    let mut expanded = vec![false; width * height];
    for r in 0..height {
        for c in 0..width {
            if !btid_water[r * width + c] {
                continue;
            }
            for dr in 0..=1 {
                let nr = r + dr;
                if nr >= height {
                    continue;
                }
                for dc in 0..=1 {
                    let nc = c + dc;
                    if nc >= width {
                        continue;
                    }
                    let nidx = nr * width + nc;
                    if ground[nidx] == ZONE_GRASS {
                        expanded[nidx] = true;
                    }
                }
            }
        }
    }
    expanded
}

fn get_layer<'a>(
    layers: &'a HashMap<String, Vec<bool>>,
    name: &str,
    fallback: &'a [bool],
) -> &'a [bool] {
    layers.get(name).map(Vec::as_slice).unwrap_or(fallback)
}

fn morph_close_cross(mask: &[bool], width: usize, height: usize) -> Vec<bool> {
    let dirs: [(isize, isize); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];
    let mut dilated = vec![false; width * height];
    for r in 0..height {
        for c in 0..width {
            if !mask[r * width + c] {
                continue;
            }
            for (dr, dc) in dirs {
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr >= 0 && nc >= 0 && (nr as usize) < height && (nc as usize) < width {
                    dilated[nr as usize * width + nc as usize] = true;
                }
            }
        }
    }
    let mut eroded = vec![false; width * height];
    for r in 0..height {
        for c in 0..width {
            let mut all = true;
            for (dr, dc) in dirs {
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr < 0
                    || nc < 0
                    || (nr as usize) >= height
                    || (nc as usize) >= width
                    || !dilated[nr as usize * width + nc as usize]
                {
                    all = false;
                    break;
                }
            }
            eroded[r * width + c] = all;
        }
    }
    eroded
}

fn flood_fill_enclosed(barrier: &[bool], width: usize, height: usize) -> Vec<bool> {
    let pw = width + 2;
    let ph = height + 2;
    let mut visited = vec![false; pw * ph];
    let mut queue = VecDeque::new();
    visited[0] = true;
    queue.push_back((0usize, 0usize));

    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some((r, c)) = queue.pop_front() {
        for (dr, dc) in dirs {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nc < 0 || (nr as usize) >= ph || (nc as usize) >= pw {
                continue;
            }
            let (nr, nc) = (nr as usize, nc as usize);
            let pidx = nr * pw + nc;
            if visited[pidx] {
                continue;
            }
            if nr >= 1 && nr <= height && nc >= 1 && nc <= width {
                if barrier[(nr - 1) * width + (nc - 1)] {
                    continue;
                }
            }
            visited[pidx] = true;
            queue.push_back((nr, nc));
        }
    }

    let mut enclosed = vec![false; width * height];
    for r in 0..height {
        for c in 0..width {
            if !visited[(r + 1) * pw + (c + 1)] && !barrier[r * width + c] {
                enclosed[r * width + c] = true;
            }
        }
    }
    enclosed
}

fn label_connected_4(mask: &[bool], width: usize, height: usize) -> (Vec<usize>, usize) {
    let mut labels = vec![0usize; width * height];
    let mut next_label = 0usize;
    let mut queue = VecDeque::new();
    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

    for r in 0..height {
        for c in 0..width {
            let idx = r * width + c;
            if !mask[idx] || labels[idx] != 0 {
                continue;
            }
            next_label += 1;
            labels[idx] = next_label;
            queue.push_back((r, c));
            while let Some((cr, cc)) = queue.pop_front() {
                for (dr, dc) in dirs {
                    let nr = cr as isize + dr;
                    let nc = cc as isize + dc;
                    if nr < 0 || nc < 0 || (nr as usize) >= height || (nc as usize) >= width {
                        continue;
                    }
                    let nidx = nr as usize * width + nc as usize;
                    if mask[nidx] && labels[nidx] == 0 {
                        labels[nidx] = next_label;
                        queue.push_back((nr as usize, nc as usize));
                    }
                }
            }
        }
    }
    (labels, next_label)
}

/// 融合 NVDB + BTID 计算海岸线与可建造草地区域（0=海, 1=沙滩, 2=草地）
pub fn compute_coast_ground(nav: &NavGrid, layers: &HashMap<String, Vec<bool>>) -> Vec<u8> {
    let w = nav.width;
    let h = nav.height;
    let empty = vec![false; w * h];

    let catching = get_layer(layers, "SeaCatchingArea", &empty);
    let raw_beach = get_layer(layers, "Beach", &empty);
    let open_area = get_layer(layers, "OpenArea", &empty);
    let river_bank = get_layer(layers, "RiverBank", &empty);
    let cliff = get_layer(layers, "Cliff", &empty);
    let farmland = get_layer(layers, "Farmland", &empty);
    let fishing = get_layer(layers, "Fishing", &empty);

    let mut beach = vec![false; w * h];
    let mut coast = vec![false; w * h];
    let mut land_evidence = vec![false; w * h];
    let mut land = vec![false; w * h];

    for idx in 0..(w * h) {
        let mh = nav.cell_height[idx];
        let submerged_catching = catching[idx] && !mh.is_nan() && mh < -0.22;
        beach[idx] = raw_beach[idx] && !submerged_catching;
        coast[idx] = beach[idx] || catching[idx];

        let above_shore = nav.coverage[idx] >= 0.35 && !mh.is_nan() && mh >= -0.05;
        let ev = (open_area[idx]
            || river_bank[idx]
            || cliff[idx]
            || farmland[idx]
            || fishing[idx])
            && !coast[idx];
        land_evidence[idx] = ev;
        land[idx] = (above_shore || ev) && !coast[idx];
    }

    let closed = morph_close_cross(&land, w, h);
    for idx in 0..(w * h) {
        if closed[idx] && !coast[idx] {
            land[idx] = true;
        }
    }

    let (labels, _) = label_connected_4(&land, w, h);
    let mut valid_labels = HashSet::new();
    for idx in 0..(w * h) {
        if land_evidence[idx] && labels[idx] > 0 {
            valid_labels.insert(labels[idx]);
        }
    }
    for idx in 0..(w * h) {
        land[idx] = land[idx] && valid_labels.contains(&labels[idx]);
    }

    let enclosed = flood_fill_enclosed(&land, w, h);
    let mut ground = vec![ZONE_SEA; w * h];
    for idx in 0..(w * h) {
        if enclosed[idx] && !coast[idx] {
            land[idx] = true;
        }
        if beach[idx] {
            ground[idx] = ZONE_BEACH;
        } else if land[idx] {
            ground[idx] = ZONE_GRASS;
        }
    }
    ground
}

/// 融合 BTID RiverBank 封闭空洞、Fishing 格与 NVDB 瀑布落水池，输出内陆水体掩码
pub fn detect_inland_water(
    ground: &[u8],
    nav: &NavGrid,
    layers: &HashMap<String, Vec<bool>>,
    align_btid_to_vertex_lattice: bool,
) -> (Vec<bool>, Vec<bool>) {
    let w = nav.width;
    let h = nav.height;
    let empty = vec![false; w * h];
    let river_bank = get_layer(layers, "RiverBank", &empty);
    let open_area = get_layer(layers, "OpenArea", &empty);
    let fishing = get_layer(layers, "Fishing", &empty);

    let enclosed = flood_fill_enclosed(river_bank, w, h);
    let mut btid_water = vec![false; w * h];
    for idx in 0..(w * h) {
        if ground[idx] != ZONE_GRASS {
            continue;
        }
        if (enclosed[idx] && !open_area[idx]) || fishing[idx] {
            btid_water[idx] = true;
        }
    }

    let mut water = if align_btid_to_vertex_lattice {
        expand_btid_water_to_vertex_lattice(&btid_water, ground, w, h)
    } else {
        btid_water
    };

    // 邻接瀑布落水池（NVDB Y <= -0.35m）
    let mut waterfall_drops = vec![false; w * h];
    let mut submerged = vec![false; w * h];
    let mut any_submerged = false;
    for idx in 0..(w * h) {
        let mh = nav.cell_height[idx];
        if ground[idx] == ZONE_GRASS
            && !water[idx]
            && !mh.is_nan()
            && mh <= SUBMERGED_WATERFALL_BED_METERS
        {
            submerged[idx] = true;
            any_submerged = true;
        }
    }

    if any_submerged {
        let (sub_labels, _) = label_connected_4(&submerged, w, h);
        let mut valid_sub = HashSet::new();
        let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        for r in 0..h {
            for c in 0..w {
                let idx = r * w + c;
                if !submerged[idx] {
                    continue;
                }
                for (dr, dc) in dirs {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nc >= 0 && (nr as usize) < h && (nc as usize) < w {
                        if water[nr as usize * w + nc as usize] {
                            valid_sub.insert(sub_labels[idx]);
                            break;
                        }
                    }
                }
            }
        }
        for idx in 0..(w * h) {
            if submerged[idx] && valid_sub.contains(&sub_labels[idx]) {
                water[idx] = true;
                waterfall_drops[idx] = true;
            }
        }
    }

    (water, waterfall_drops)
}

fn fill_height_gaps(
    level: &mut [u8],
    known: &[bool],
    ground: &[u8],
    water: &[bool],
    width: usize,
    height: usize,
    max_dist: usize,
) {
    let mut visited = vec![false; width * height];
    let mut queue = VecDeque::new();
    for r in 0..height {
        for c in 0..width {
            let idx = r * width + c;
            if known[idx] {
                visited[idx] = true;
                queue.push_back((r, c, 0usize, level[idx]));
            }
        }
    }
    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    while let Some((r, c, dist, tier)) = queue.pop_front() {
        if dist >= max_dist {
            continue;
        }
        for (dr, dc) in dirs {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nc < 0 || (nr as usize) >= height || (nc as usize) >= width {
                continue;
            }
            let nidx = nr as usize * width + nc as usize;
            if visited[nidx] || ground[nidx] != ZONE_GRASS || water[nidx] {
                continue;
            }
            visited[nidx] = true;
            level[nidx] = tier;
            queue.push_back((nr as usize, nc as usize, dist + 1, tier));
        }
    }
}

fn compute_water_elevations(
    water: &[bool],
    land_elev: &[u8],
    known: &[bool],
    ground: &[u8],
    waterfall_drops: &[bool],
    width: usize,
    height: usize,
) -> Vec<u8> {
    let mut result = vec![0u8; width * height];
    let (labels, num_labels) = label_connected_4(water, width, height);
    if num_labels == 0 {
        return result;
    }

    let mut ring_hist: Vec<HashMap<u8, usize>> = vec![HashMap::new(); num_labels + 1];
    let dirs8: [(isize, isize); 8] = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ];

    for r in 0..height {
        for c in 0..width {
            let lbl = labels[r * width + c];
            if lbl == 0 {
                continue;
            }
            for (dr, dc) in dirs8 {
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr < 0 || nc < 0 || (nr as usize) >= height || (nc as usize) >= width {
                    continue;
                }
                let nidx = nr as usize * width + nc as usize;
                if ground[nidx] != ZONE_GRASS || water[nidx] || !known[nidx] {
                    continue;
                }
                *ring_hist[lbl].entry(land_elev[nidx]).or_insert(0) += 1;
            }
        }
    }

    let mut mode_elev = vec![0u8; num_labels + 1];
    for lbl in 1..=num_labels {
        let mut best_lv = 0u8;
        let mut best_cnt = 0usize;
        for (&lv, &cnt) in &ring_hist[lbl] {
            if cnt > best_cnt {
                best_cnt = cnt;
                best_lv = lv;
            }
        }
        mode_elev[lbl] = best_lv;
    }

    for idx in 0..(width * height) {
        let lbl = labels[idx];
        if lbl > 0 {
            result[idx] = mode_elev[lbl];
        }
    }

    // 瀑布落水池从紧邻更高崖壁回推真实台层
    let dirs4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    let mut resolved = vec![false; width * height];
    let mut queue = VecDeque::new();
    for r in 0..height {
        for c in 0..width {
            let idx = r * width + c;
            if !waterfall_drops[idx] || !water[idx] {
                continue;
            }
            let base_elev = result[idx];
            let mut higher_hist: HashMap<u8, usize> = HashMap::new();
            for (dr, dc) in dirs4 {
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr < 0 || nc < 0 || (nr as usize) >= height || (nc as usize) >= width {
                    continue;
                }
                let nidx = nr as usize * width + nc as usize;
                if ground[nidx] == ZONE_GRASS && !water[nidx] && land_elev[nidx] > base_elev {
                    *higher_hist.entry(land_elev[nidx]).or_insert(0) += 1;
                }
            }
            if !higher_hist.is_empty() {
                let mut best_lv = u8::MAX;
                let mut best_cnt = 0usize;
                for (&lv, &cnt) in &higher_hist {
                    if cnt > best_cnt || (cnt == best_cnt && lv < best_lv) {
                        best_cnt = cnt;
                        best_lv = lv;
                    }
                }
                if best_lv != u8::MAX {
                    result[idx] = best_lv;
                    resolved[idx] = true;
                    queue.push_back((r, c));
                }
            }
        }
    }

    while let Some((r, c)) = queue.pop_front() {
        let tier = result[r * width + c];
        for (dr, dc) in dirs4 {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nc < 0 || (nr as usize) >= height || (nc as usize) >= width {
                continue;
            }
            let nidx = nr as usize * width + nc as usize;
            if waterfall_drops[nidx] && water[nidx] && !resolved[nidx] {
                result[nidx] = tier;
                resolved[nidx] = true;
                queue.push_back((nr as usize, nc as usize));
            }
        }
    }

    result
}

/// 根据标准 Unity 持久化目录与用户配置游戏路径，动态探测所有有效本地缓存集合
/// 绝不硬编码任何盘符或个人路径。
pub fn discover_cache_sets(
    custom_root_override: Option<&Path>,
    game_executable_path: Option<&Path>,
) -> Vec<DiscoveredCacheSet> {
    let roots = collect_candidate_cache_roots(custom_root_override, game_executable_path);
    let mut best_by_group: HashMap<(String, String, u32, u32), (u128, DiscoveredCacheSet)> =
        HashMap::new();

    for root in roots {
        for (mtime_nanos, item) in enumerate_valid_sets(&root) {
            let key = (
                item.root_path.to_ascii_uppercase(),
                item.uid.clone(),
                item.map_key.scene,
                item.map_key.map_id,
            );
            let replace = match best_by_group.get(&key) {
                Some((existing_nanos, _)) => mtime_nanos > *existing_nanos,
                None => true,
            };
            if replace {
                best_by_group.insert(key, (mtime_nanos, item));
            }
        }
    }

    let mut pairs: Vec<(u128, DiscoveredCacheSet)> = best_by_group.into_values().collect();
    pairs.sort_by(|a, b| b.0.cmp(&a.0));
    pairs.into_iter().map(|(_, item)| item).collect()
}

fn push_if_valid_cache_root(dir: &Path, roots: &mut Vec<PathBuf>, seen: &mut HashSet<String>) {
    if dir.join("Navmesh").is_dir() && dir.join("BlockTerrainInfo").is_dir() {
        let canon = dir.to_path_buf();
        let key = canon.to_string_lossy().to_ascii_uppercase();
        if seen.insert(key) {
            roots.push(canon);
        }
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let sub = entry.path();
            if sub.is_dir()
                && sub.join("Navmesh").is_dir()
                && sub.join("BlockTerrainInfo").is_dir()
            {
                let key = sub.to_string_lossy().to_ascii_uppercase();
                if seen.insert(key) {
                    roots.push(sub);
                }
            }
        }
    }
}

fn collect_candidate_cache_roots(
    custom_root_override: Option<&Path>,
    game_executable_path: Option<&Path>,
) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut seen = HashSet::new();

    if let Some(custom) = custom_root_override {
        if custom.is_dir() {
            push_if_valid_cache_root(custom, &mut roots, &mut seen);
            if !roots.is_empty() {
                return roots;
            }
        }
    }

    // 1. 标准 Unity persistentDataPath: %USERPROFILE%\AppData\LocalLow\miHoYo\*
    if let Ok(user_profile) = std::env::var("USERPROFILE") {
        let mihoyo_dir = PathBuf::from(user_profile)
            .join("AppData")
            .join("LocalLow")
            .join("miHoYo");
        if mihoyo_dir.is_dir() {
            if let Ok(entries) = fs::read_dir(&mihoyo_dir) {
                for entry in entries.flatten() {
                    let sub = entry.path();
                    if sub.is_dir() {
                        push_if_valid_cache_root(&sub, &mut roots, &mut seen);
                    }
                }
            }
        }
    }

    // 2. 用户已配置的游戏目录附近
    if let Some(exe_path) = game_executable_path {
        let base_dir = if exe_path.is_file() {
            exe_path.parent().map(Path::to_path_buf)
        } else if exe_path.is_dir() {
            Some(exe_path.to_path_buf())
        } else {
            None
        };
        if let Some(dir) = base_dir {
            push_if_valid_cache_root(&dir, &mut roots, &mut seen);
        }
    }

    roots
}

fn parse_navmesh_filename(filename: &str) -> Option<MapKey> {
    let lower = filename.to_ascii_lowercase();
    if !lower.starts_with("navmesh_") || !lower.ends_with(".nav") {
        return None;
    }
    let body = &lower["navmesh_".len()..lower.len() - ".nav".len()];
    let mut parts = body.split('_');
    let scene: u32 = parts.next()?.parse().ok()?;
    let map_id: u32 = parts.next()?.parse().ok()?;
    let _hash = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    Some(MapKey { scene, map_id })
}

fn file_mtime_nanos_and_secs(path: &Path) -> (u128, u64) {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_nanos(), d.as_secs()))
        .unwrap_or((0, 0))
}

fn enumerate_valid_sets(root: &Path) -> Vec<(u128, DiscoveredCacheSet)> {
    let nav_root = root.join("Navmesh");
    let btid_root = root.join("BlockTerrainInfo");
    if !nav_root.is_dir() || !btid_root.is_dir() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let Ok(uid_entries) = fs::read_dir(&nav_root) else {
        return out;
    };

    for entry in uid_entries.flatten() {
        let uid_dir = entry.path();
        if !uid_dir.is_dir() {
            continue;
        }
        let dir_name = entry.file_name().to_string_lossy().to_string();
        let Some(uid) = dir_name.strip_prefix("Uid_") else {
            continue;
        };
        if uid.is_empty() || !uid.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let btid_dir = btid_root.join(&dir_name);
        if !btid_dir.is_dir() {
            continue;
        }

        let Ok(nav_files) = fs::read_dir(&uid_dir) else {
            continue;
        };
        for nav_entry in nav_files.flatten() {
            let nav_path = nav_entry.path();
            if !nav_path.is_file() {
                continue;
            }
            let fname = nav_entry.file_name().to_string_lossy().to_string();
            let Some(map_key) = parse_navmesh_filename(&fname) else {
                continue;
            };
            if map_key.scene != 2 {
                continue;
            }

            let prefix = map_key.prefix();
            let layer_count = KNOWN_BTID_LAYERS
                .iter()
                .filter(|layer| btid_dir.join(format!("{prefix}_{layer}.bin")).is_file())
                .count();
            if layer_count == 0 {
                continue;
            }

            let ublk_path = root
                .join("SceneUgcCache")
                .join(&dir_name)
                .join(format!("{prefix}.ublk"));

            let (mtime_nanos, mtime_secs) = file_mtime_nanos_and_secs(&nav_path);
            out.push((
                mtime_nanos,
                DiscoveredCacheSet {
                    root_path: root.to_string_lossy().to_string(),
                    uid: uid.to_string(),
                    map_key,
                    map_key_prefix: prefix,
                    navmesh_dir: uid_dir.to_string_lossy().to_string(),
                    btid_dir: btid_dir.to_string_lossy().to_string(),
                    latest_navmesh_path: nav_path.to_string_lossy().to_string(),
                    last_write_epoch_secs: mtime_secs,
                    layer_count,
                    has_ublk: ublk_path.is_file(),
                },
            ));
        }
    }

    out
}

/// 只读加载指定或最新的本地 NVDB + BTID 缓存，转换为对齐的 BlueprintGrid（优先 Hexia 169x140）
pub fn load_live_cache(
    custom_root_override: Option<&Path>,
    game_executable_path: Option<&Path>,
    uid_filter: Option<&str>,
    map_key_filter: Option<MapKey>,
) -> Result<LiveCacheLoadOutput, String> {
    let sets = discover_cache_sets(custom_root_override, game_executable_path);
    let selected = sets
        .into_iter()
        .find(|item| {
            let uid_ok = uid_filter.map(|u| item.uid == u).unwrap_or(true);
            let key_ok = map_key_filter.map(|k| item.map_key == k).unwrap_or(true);
            uid_ok && key_ok
        })
        .ok_or_else(|| {
            "No valid local NVDB/BTID terrain cache found. Enter your island in-game or select the cache folder manually.".to_string()
        })?;

    let nav_path = PathBuf::from(&selected.latest_navmesh_path);
    let btid_dir = PathBuf::from(&selected.btid_dir);

    let nv_bytes = read_file_bounded(&nav_path)?;
    let nav_mtime = fs::metadata(&nav_path).and_then(|m| m.modified()).ok();

    let mut latest_btid_mtime: Option<SystemTime> = None;
    let mut layer_cells: HashMap<String, Vec<(i16, i16)>> = HashMap::new();
    let prefix = selected.map_key.prefix();

    for &layer_name in KNOWN_BTID_LAYERS {
        let layer_path = btid_dir.join(format!("{prefix}_{layer_name}.bin"));
        if !layer_path.is_file() {
            continue;
        }
        if let Ok(mt) = fs::metadata(&layer_path).and_then(|m| m.modified()) {
            latest_btid_mtime = match latest_btid_mtime {
                Some(prev) if prev >= mt => Some(prev),
                _ => Some(mt),
            };
        }
        let bytes = read_file_bounded(&layer_path)?;
        let cells = parse_btid(&bytes, Some(selected.map_key))?;
        layer_cells.insert(layer_name.to_string(), cells);
    }

    let ublk_path = PathBuf::from(&selected.root_path)
        .join("SceneUgcCache")
        .join(format!("Uid_{}", selected.uid))
        .join(format!("{prefix}.ublk"));
    let ublk_mtime = if ublk_path.is_file() {
        fs::metadata(&ublk_path).and_then(|m| m.modified()).ok()
    } else {
        None
    };
    let ublk_skipped = ublk_mtime.is_some()
        && !should_use_ublk(nav_mtime, latest_btid_mtime, ublk_mtime);

    let polys = parse_nvdb(&nv_bytes, 0, Some(selected.map_key))?;
    if polys.is_empty() {
        return Err("Navmesh Surface_0 contains no walkable polygons.".to_string());
    }

    let grid = WorldGrid::default();
    let mut layer_masks: HashMap<String, Vec<bool>> = HashMap::new();
    for (name, cells) in &layer_cells {
        let mut mask = vec![false; grid.width * grid.height];
        for &(gx, gz) in cells {
            let ix = gx as i32 - grid.gx_min;
            let iy = grid.gz_max_exclusive() - 1 - gz as i32;
            if ix >= 0 && iy >= 0 && (ix as usize) < grid.width && (iy as usize) < grid.height {
                mask[iy as usize * grid.width + ix as usize] = true;
            }
        }
        layer_masks.insert(name.clone(), mask);
    }

    // 直接采用 +0.5 顶点晶格对齐与 2x2 BTID 水体扩展（绕过陈旧 UBLK）
    let nav = rasterize_navmesh(&polys, grid, 6, true);
    let ground = compute_coast_ground(&nav, &layer_masks);
    let (inland_water, waterfall_drops) = detect_inland_water(&ground, &nav, &layer_masks, true);

    let mut land_elev = vec![0u8; grid.width * grid.height];
    let mut known = vec![false; grid.width * grid.height];
    for idx in 0..(grid.width * grid.height) {
        if ground[idx] != ZONE_GRASS || inland_water[idx] {
            continue;
        }
        let h = nav.cell_height[idx];
        if !h.is_nan() && h >= -0.15 && nav.coverage[idx] >= 0.35 {
            known[idx] = true;
            let tier = ((h as f64 / METERS_PER_TIER + 0.5).floor() as i32).clamp(0, 9) as u8;
            land_elev[idx] = tier;
        }
    }

    fill_height_gaps(
        &mut land_elev,
        &known,
        &ground,
        &inland_water,
        grid.width,
        grid.height,
        10,
    );
    let water_elev = compute_water_elevations(
        &inland_water,
        &land_elev,
        &known,
        &ground,
        &waterfall_drops,
        grid.width,
        grid.height,
    );

    let use_hexia = grid.width >= HEXIA_OFFSET_X + HEXIA_WIDTH
        && grid.height >= HEXIA_OFFSET_Y + HEXIA_HEIGHT;
    let out_w = if use_hexia { HEXIA_WIDTH } else { grid.width };
    let out_h = if use_hexia { HEXIA_HEIGHT } else { grid.height };
    let ox = if use_hexia { HEXIA_OFFSET_X } else { 0 };
    let oy = if use_hexia { HEXIA_OFFSET_Y } else { 0 };

    let mut out_cells = Vec::with_capacity(out_w * out_h);
    for y in 0..out_h {
        let r = oy + y;
        for x in 0..out_w {
            let c = ox + x;
            let sidx = r * grid.width + c;
            if ground[sidx] != ZONE_GRASS {
                out_cells.push(BlueprintCell::new(0, 0, false));
                continue;
            }
            if inland_water[sidx] {
                out_cells.push(BlueprintCell::new(2, water_elev[sidx], true));
            } else if land_elev[sidx] > 0 {
                out_cells.push(BlueprintCell::new(1, land_elev[sidx], true));
            } else {
                out_cells.push(BlueprintCell::new(0, 0, true));
            }
        }
    }

    let blueprint_grid = BlueprintGrid {
        width: out_w,
        height: out_h,
        template_id: if use_hexia {
            "hexia".to_string()
        } else {
            format!("custom-{prefix}")
        },
        name: format!("Live ({prefix})"),
        cells: out_cells,
        plaza_rect: if use_hexia {
            Some(GridRect::hexia_plaza())
        } else {
            None
        },
        object_count: 0,
        source_path: Some(selected.latest_navmesh_path.clone()),
    };

    let synced_at = chrono::Local::now().format("%H:%M:%S").to_string();

    Ok(LiveCacheLoadOutput {
        grid: blueprint_grid,
        uid: selected.uid,
        map_key: selected.map_key,
        navmesh_path: selected.latest_navmesh_path,
        layer_count: layer_cells.len(),
        synced_at,
        ublk_skipped,
    })
}
