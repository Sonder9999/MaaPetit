import { invoke } from '@tauri-apps/api/core';
import { apiGet } from '@/utils/backendApi';
import { isTauri } from '@/utils/paths';
import type {
  BlueprintOverlayConfig,
  BlueprintSnapshotResponse,
  DiscoveredCacheSet,
} from '@/types/blueprint';

export async function getBlueprintState(): Promise<BlueprintSnapshotResponse> {
  if (!isTauri()) {
    return apiGet<BlueprintSnapshotResponse>('/blueprint/snapshot');
  }
  return invoke<BlueprintSnapshotResponse>('blueprint_get_state');
}

export async function acknowledgeBlueprintRisk(): Promise<BlueprintSnapshotResponse> {
  return invoke<BlueprintSnapshotResponse>('blueprint_acknowledge_risk');
}

export async function setCustomCacheDir(
  customCacheDir: string | null,
): Promise<BlueprintSnapshotResponse> {
  return invoke<BlueprintSnapshotResponse>('blueprint_set_custom_cache_dir', {
    customCacheDir,
  });
}

export async function discoverBlueprintCaches(
  customRootOverride?: string | null,
  gameExecutablePath?: string | null,
): Promise<DiscoveredCacheSet[]> {
  if (!isTauri()) return [];
  return invoke<DiscoveredCacheSet[]>('blueprint_discover_caches', {
    customRootOverride: customRootOverride ?? null,
    gameExecutablePath: gameExecutablePath ?? null,
  });
}

export async function loadLiveTerrainCache(params?: {
  customRootOverride?: string | null;
  gameExecutablePath?: string | null;
  uidFilter?: string | null;
  scene?: number | null;
  mapId?: number | null;
}): Promise<BlueprintSnapshotResponse> {
  return invoke<BlueprintSnapshotResponse>('blueprint_load_live_cache', {
    customRootOverride: params?.customRootOverride ?? null,
    gameExecutablePath: params?.gameExecutablePath ?? null,
    uidFilter: params?.uidFilter ?? null,
    scene: params?.scene ?? null,
    mapId: params?.mapId ?? null,
  });
}

export async function startBlueprintWatch(target: DiscoveredCacheSet): Promise<BlueprintSnapshotResponse> {
  return invoke<BlueprintSnapshotResponse>('blueprint_start_watch', {
    rootPath: target.rootPath,
    uid: target.uid,
    scene: target.mapKey.scene,
    mapId: target.mapKey.mapId,
  });
}

export async function stopBlueprintWatch(): Promise<BlueprintSnapshotResponse> {
  return invoke<BlueprintSnapshotResponse>('blueprint_stop_watch');
}

export async function importBlueprintJson(
  jsonContent: string,
  fallbackName?: string | null,
  sourcePath?: string | null,
): Promise<BlueprintSnapshotResponse> {
  return invoke<BlueprintSnapshotResponse>('blueprint_import_json', {
    jsonContent,
    fallbackName: fallbackName ?? null,
    sourcePath: sourcePath ?? null,
  });
}

export async function clearBlueprintTarget(): Promise<BlueprintSnapshotResponse> {
  return invoke<BlueprintSnapshotResponse>('blueprint_clear_target');
}

export async function exportLiveBlueprintJson(planetName?: string | null): Promise<string> {
  return invoke<string>('blueprint_export_live_json', {
    planetName: planetName ?? null,
  });
}

export async function toggleBlueprintZoneDone(
  zoneKey: string,
  done: boolean,
): Promise<BlueprintSnapshotResponse> {
  return invoke<BlueprintSnapshotResponse>('blueprint_toggle_zone_done', {
    zoneKey,
    done,
  });
}

export async function syncBlueprintOverlay(
  config: BlueprintOverlayConfig,
): Promise<BlueprintOverlayConfig> {
  return invoke<BlueprintOverlayConfig>('blueprint_overlay_sync', { config });
}

export async function setBlueprintOverlayClickThrough(clickThrough: boolean): Promise<boolean> {
  return invoke<boolean>('blueprint_overlay_set_click_through', { clickThrough });
}

export async function setBlueprintOverlaySize(width: number, height: number): Promise<void> {
  return invoke<void>('blueprint_overlay_set_size', { width, height });
}
