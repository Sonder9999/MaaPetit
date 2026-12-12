export interface MapKey {
  scene: number;
  mapId: number;
}

export interface BlueprintCell {
  terrainType: number; // 0 = flat, 1 = mountain/raised (t1:e), 2 = water (t2:e)
  elevation: number;
  isBuildable: boolean;
}

export interface GridRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface BlueprintGrid {
  width: number;
  height: number;
  templateId: string;
  name: string;
  cells: BlueprintCell[];
  plazaRect: GridRect | null;
  objectCount: number;
  sourcePath: string | null;
}

export type DiffCellKind =
  | 'outOfBounds'
  | 'alignedEmpty'
  | 'alignedFeature'
  | 'tooLow'
  | 'tooHigh'
  | 'missingWater'
  | 'extraWater'
  | 'waterElevationMismatch';

export interface DiffCell {
  kind: DiffCellKind;
  elevationDelta: number;
  live: BlueprintCell;
  target: BlueprintCell;
  zoneId: number;
}

export type LayerFilterKind = 'deltaOverview' | 'elevation' | 'water';

export interface BlueprintZoneItem {
  id: number;
  zoneKey: string;
  name: string;
  layerTag: string;
  layerKind: LayerFilterKind;
  layerNumber: number;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  width: number;
  height: number;
  centerX: number;
  centerY: number;
  totalCells: number;
  doneCells: number;
  diffCells: number;
  progressPercent: number;
  manualDone: boolean;
}

export interface SavePulseDelta {
  syncedAt: string;
  newlyCompleted: number;
  regressed: number;
  totalDone: number;
  totalTarget: number;
  remainingIssues: number;
}

export interface BlueprintDiffResult {
  width: number;
  height: number;
  cells: DiffCell[];
  zones: BlueprintZoneItem[];
  totalTargetFeatureCells: number;
  completedTargetFeatureCells: number;
  tooLowCount: number;
  tooHighCount: number;
  missingWaterCount: number;
  extraWaterCount: number;
  waterMismatchCount: number;
  totalMismatchCount: number;
  completionPercent: number;
  maxElevationLayer: number;
  plazaRect: GridRect | null;
  hasLiveData: boolean;
}

export interface DiscoveredCacheSet {
  rootPath: string;
  uid: string;
  mapKey: MapKey;
  mapKeyPrefix: string;
  navmeshDir: string;
  btidDir: string;
  latestNavmeshPath: string;
  lastWriteEpochSecs: number;
  layerCount: number;
  hasUblk: boolean;
}

export interface BlueprintOverlayConfig {
  open: boolean;
  opacity: number;
  clickThrough: boolean;
  width: number;
  height: number;
  layerMode: string;
  viewMode: string;
}

export interface BlueprintSnapshotResponse {
  riskAcknowledged: boolean;
  customCacheDir: string | null;
  watching: boolean;
  watchedUid: string | null;
  watchedMapPrefix: string | null;
  liveGrid: BlueprintGrid | null;
  liveUid: string | null;
  liveMapPrefix: string | null;
  liveSyncedAt: string | null;
  liveLayerCount: number;
  ublkSkipped: boolean;
  targetGrid: BlueprintGrid | null;
  diff: BlueprintDiffResult | null;
  savePulse: SavePulseDelta | null;
  maxElevationLayer: number;
  overlay: BlueprintOverlayConfig;
}

export type BlueprintViewMode = 'diff' | 'live' | 'target';
export type BlueprintLayerMode = 'overview' | 'water' | `L${number}`;
