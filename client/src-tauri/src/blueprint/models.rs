//! 蓝图施工与土建标记核心数据结构

use serde::{Deserialize, Serialize};

pub const HEXIA_WIDTH: usize = 169;
pub const HEXIA_HEIGHT: usize = 140;
pub const HEXIA_OFFSET_X: usize = 15;
pub const HEXIA_OFFSET_Y: usize = 23;
pub const PLAZA_HEXIA_X: usize = 79;
pub const PLAZA_HEXIA_Y: usize = 64;
pub const PLAZA_WIDTH: usize = 20;
pub const PLAZA_HEIGHT: usize = 27;

pub const ZONE_SEA: u8 = 0;
pub const ZONE_BEACH: u8 = 1;
pub const ZONE_GRASS: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MapKey {
    pub scene: u32,
    pub map_id: u32,
}

impl Default for MapKey {
    fn default() -> Self {
        Self {
            scene: 2,
            map_id: 10000030,
        }
    }
}

impl MapKey {
    pub fn prefix(self) -> String {
        format!("{}_{}", self.scene, self.map_id)
    }
}

/// 13x12 区块对齐岛屿网格（208x192 扩建岛或 208x144 初始岛）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldGrid {
    pub gx_min: i32,
    pub gz_min: i32,
    pub width: usize,
    pub height: usize,
    pub meters_per_cell: f64,
    pub origin_gx: f64,
    pub origin_gz: f64,
}

impl Default for WorldGrid {
    fn default() -> Self {
        Self {
            gx_min: 320,
            gz_min: 128,
            width: 208,
            height: 192,
            meters_per_cell: 0.6,
            origin_gx: 416.0,
            origin_gz: 208.0,
        }
    }
}

impl WorldGrid {
    pub fn gx_max_exclusive(self) -> i32 {
        self.gx_min + self.width as i32
    }

    pub fn gz_max_exclusive(self) -> i32 {
        self.gz_min + self.height as i32
    }

    pub fn grid_position(self, gx: f64, gz: f64) -> (f64, f64) {
        (gx - self.gx_min as f64, (self.gz_min + self.height as i32 - 1) as f64 - gz)
    }

    pub fn world_to_cell_edge(self, x: f64, z: f64) -> (f64, f64) {
        (
            x / self.meters_per_cell + self.origin_gx - self.gx_min as f64,
            self.gz_max_exclusive() as f64 - (z / self.meters_per_cell + self.origin_gz),
        )
    }

    pub fn world_position(self, x: f64, z: f64) -> (f64, f64) {
        self.grid_position(
            x / self.meters_per_cell + self.origin_gx,
            z / self.meters_per_cell + self.origin_gz,
        )
    }
}

/// 单格地形数据：terrain_type 0=平地, 1=山地/高地(t1:e), 2=水体(t2:e)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlueprintCell {
    pub terrain_type: u8,
    pub elevation: u8,
    pub is_buildable: bool,
}

impl BlueprintCell {
    pub const fn new(terrain_type: u8, elevation: u8, is_buildable: bool) -> Self {
        Self {
            terrain_type,
            elevation,
            is_buildable,
        }
    }

    pub const fn is_water(self) -> bool {
        self.terrain_type == 2
    }

    pub const fn is_mountain(self) -> bool {
        self.terrain_type == 1 && self.elevation > 0
    }

    pub const fn is_ground(self) -> bool {
        self.terrain_type == 0 || (self.terrain_type == 1 && self.elevation == 0)
    }

    pub const fn effective_land_elevation(self) -> u8 {
        if self.terrain_type == 1 {
            self.elevation
        } else {
            0
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GridRect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl GridRect {
    pub const fn hexia_plaza() -> Self {
        Self {
            x: PLAZA_HEXIA_X,
            y: PLAZA_HEXIA_Y,
            width: PLAZA_WIDTH + 1,
            height: PLAZA_HEIGHT + 1,
        }
    }

    pub const fn contains(self, px: usize, py: usize) -> bool {
        px >= self.x && px < self.x + self.width && py >= self.y && py < self.y + self.height
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlueprintGrid {
    pub width: usize,
    pub height: usize,
    pub template_id: String,
    pub name: String,
    /// 行优先一维数组，长度固定为 width * height
    pub cells: Vec<BlueprintCell>,
    pub plaza_rect: Option<GridRect>,
    pub object_count: usize,
    pub source_path: Option<String>,
}

impl BlueprintGrid {
    pub fn cell(&self, x: usize, y: usize) -> BlueprintCell {
        self.cells[y * self.width + x]
    }

    pub fn max_elevation_layer(&self) -> u8 {
        let mut max_layer = 0u8;
        for y in 0..self.height {
            for x in 0..self.width {
                if let Some(pr) = self.plaza_rect {
                    if pr.contains(x, y) {
                        continue;
                    }
                }
                let cell = self.cell(x, y);
                if !cell.is_buildable {
                    continue;
                }
                if cell.is_mountain() && cell.elevation > max_layer {
                    max_layer = cell.elevation;
                }
            }
        }
        max_layer
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DiffCellKind {
    OutOfBounds,
    AlignedEmpty,
    AlignedFeature,
    TooLow,
    TooHigh,
    MissingWater,
    ExtraWater,
    WaterElevationMismatch,
}

impl DiffCellKind {
    pub const fn is_mismatch(self) -> bool {
        matches!(
            self,
            Self::TooLow
                | Self::TooHigh
                | Self::MissingWater
                | Self::ExtraWater
                | Self::WaterElevationMismatch
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiffCell {
    pub kind: DiffCellKind,
    pub elevation_delta: i8,
    pub live: BlueprintCell,
    pub target: BlueprintCell,
    pub zone_id: usize,
}

impl DiffCell {
    pub const fn is_mismatch(self) -> bool {
        self.kind.is_mismatch()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LayerFilterKind {
    DeltaOverview,
    Elevation,
    Water,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlueprintZoneItem {
    pub id: usize,
    /// 稳定区块标识，用于持久化用户手动勾选的土建完成标记
    pub zone_key: String,
    pub name: String,
    pub layer_tag: String,
    pub layer_kind: LayerFilterKind,
    pub layer_number: u8,
    pub min_x: usize,
    pub min_y: usize,
    pub max_x: usize,
    pub max_y: usize,
    pub width: usize,
    pub height: usize,
    pub center_x: f64,
    pub center_y: f64,
    pub total_cells: usize,
    pub done_cells: usize,
    pub diff_cells: usize,
    pub progress_percent: f64,
    pub manual_done: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SavePulseDelta {
    pub synced_at: String,
    pub newly_completed: usize,
    pub regressed: usize,
    pub total_done: usize,
    pub total_target: usize,
    pub remaining_issues: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlueprintDiffResult {
    pub width: usize,
    pub height: usize,
    pub cells: Vec<DiffCell>,
    pub zones: Vec<BlueprintZoneItem>,
    pub total_target_feature_cells: usize,
    pub completed_target_feature_cells: usize,
    pub too_low_count: usize,
    pub too_high_count: usize,
    pub missing_water_count: usize,
    pub extra_water_count: usize,
    pub water_mismatch_count: usize,
    pub total_mismatch_count: usize,
    pub completion_percent: f64,
    pub max_elevation_layer: u8,
    pub plaza_rect: Option<GridRect>,
    pub has_live_data: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveredCacheSet {
    pub root_path: String,
    pub uid: String,
    pub map_key: MapKey,
    pub map_key_prefix: String,
    pub navmesh_dir: String,
    pub btid_dir: String,
    pub latest_navmesh_path: String,
    pub last_write_epoch_secs: u64,
    pub layer_count: usize,
    pub has_ublk: bool,
}
