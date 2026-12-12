import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { listen } from '@tauri-apps/api/event';
import { open as openDialog, save as saveDialog } from '@tauri-apps/plugin-dialog';
import { writeTextFile } from '@tauri-apps/plugin-fs';
import {
  Download,
  Eye,
  FolderOpen,
  Layers,
  PictureInPicture2,
  Radio,
  RefreshCw,
  ShieldAlert,
  Trash2,
  Upload,
} from 'lucide-react';
import { toast } from 'sonner';
import { isTauri } from '@/utils/paths';
import {
  acknowledgeBlueprintRisk,
  clearBlueprintTarget,
  discoverBlueprintCaches,
  exportLiveBlueprintJson,
  getBlueprintState,
  importBlueprintJson,
  loadLiveTerrainCache,
  setCustomCacheDir,
  startBlueprintWatch,
  stopBlueprintWatch,
  syncBlueprintOverlay,
  toggleBlueprintZoneDone,
} from '@/services/blueprintService';
import type {
  BlueprintLayerMode,
  BlueprintSnapshotResponse,
  BlueprintViewMode,
  BlueprintZoneItem,
  DiscoveredCacheSet,
} from '@/types/blueprint';
import { BlueprintCanvas } from '@/components/blueprint/BlueprintCanvas';
import { BlueprintZoneList } from '@/components/blueprint/BlueprintZoneList';

export function BlueprintGuidePage() {
  const { t } = useTranslation();
  const tauriRuntime = isTauri();
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [snapshot, setSnapshot] = useState<BlueprintSnapshotResponse | null>(null);
  const [caches, setCaches] = useState<DiscoveredCacheSet[]>([]);
  const [selectedCacheKey, setSelectedCacheKey] = useState<string>('');
  const [viewMode, setViewMode] = useState<BlueprintViewMode>('diff');
  const [layerMode, setLayerMode] = useState<BlueprintLayerMode>('overview');
  const [selectedZoneId, setSelectedZoneId] = useState<number | null>(null);
  const [focusZone, setFocusZone] = useState<BlueprintZoneItem | null>(null);
  const [focusSeq, setFocusSeq] = useState(0);
  const [loading, setLoading] = useState(false);

  const cacheKeyOf = (c: DiscoveredCacheSet) => `${c.rootPath}|${c.uid}|${c.mapKeyPrefix}`;

  const refreshCaches = useCallback(async (customDir?: string | null) => {
    if (!tauriRuntime) return;
    try {
      const list = await discoverBlueprintCaches(customDir ?? null, null);
      setCaches(list);
      setSelectedCacheKey((prev) => {
        if (prev && list.some((item) => cacheKeyOf(item) === prev)) return prev;
        return list.length > 0 ? cacheKeyOf(list[0]) : '';
      });
    } catch (err) {
      toast.error(String(err));
    }
  }, [tauriRuntime]);

  useEffect(() => {
    let disposed = false;
    void getBlueprintState()
      .then((snap) => {
        if (disposed) return;
        setSnapshot(snap);
        if (snap.riskAcknowledged && tauriRuntime) {
          void refreshCaches(snap.customCacheDir);
        }
      })
      .catch((err) => {
        if (!disposed) toast.error(String(err));
      });

    if (!tauriRuntime) return () => { disposed = true; };

    let unlisten: (() => void) | null = null;
    void listen<BlueprintSnapshotResponse>('blueprint-state-updated', (ev) => {
      if (!disposed && ev.payload) {
        setSnapshot(ev.payload);
      }
    }).then((fn) => {
      if (disposed) fn();
      else unlisten = fn;
    });

    return () => {
      disposed = true;
      unlisten?.();
    };
  }, [tauriRuntime, refreshCaches]);

  const selectedCache = useMemo(
    () => caches.find((c) => cacheKeyOf(c) === selectedCacheKey) ?? caches[0] ?? null,
    [caches, selectedCacheKey],
  );

  const layerOptions = useMemo(() => {
    const maxL = Math.max(4, snapshot?.maxElevationLayer ?? 4);
    const items: Array<{ key: BlueprintLayerMode; label: string }> = [
      { key: 'overview', label: t('blueprint.layer.overview', '总览差值') },
      { key: 'water', label: t('blueprint.layer.water', '水体') },
    ];
    for (let i = 1; i <= maxL; i++) {
      items.push({
        key: `L${i}` as BlueprintLayerMode,
        label: t('blueprint.layer.elevation', { tier: i, defaultValue: `${i}层` }),
      });
    }
    return items;
  }, [snapshot?.maxElevationLayer, t]);

  const handleAcknowledgeRisk = async () => {
    try {
      const snap = await acknowledgeBlueprintRisk();
      setSnapshot(snap);
      await refreshCaches(snap.customCacheDir);
    } catch (err) {
      toast.error(String(err));
    }
  };

  const handlePickCacheDir = async () => {
    if (!tauriRuntime) return;
    try {
      const selected = await openDialog({ directory: true, multiple: false });
      if (typeof selected !== 'string' || !selected) return;
      const snap = await setCustomCacheDir(selected);
      setSnapshot(snap);
      await refreshCaches(selected);
      toast.success(t('blueprint.cacheDirUpdated', '已更新本地缓存目录'));
    } catch (err) {
      toast.error(String(err));
    }
  };

  const handleLoadLiveCache = async () => {
    if (!tauriRuntime) return;
    setLoading(true);
    try {
      const snap = await loadLiveTerrainCache({
        customRootOverride: selectedCache?.rootPath ?? snapshot?.customCacheDir ?? null,
        uidFilter: selectedCache?.uid ?? null,
        scene: selectedCache?.mapKey.scene ?? null,
        mapId: selectedCache?.mapKey.mapId ?? null,
      });
      setSnapshot(snap);
      if (!snap.targetGrid) {
        setViewMode('live');
      }
      toast.success(t('blueprint.liveLoaded', '已刷新本地实时地形'));
    } catch (err) {
      toast.error(String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleToggleWatch = async () => {
    if (!tauriRuntime) return;
    try {
      if (snapshot?.watching) {
        const snap = await stopBlueprintWatch();
        setSnapshot(snap);
      } else {
        if (!selectedCache) {
          toast.error(t('blueprint.noCacheSelected', '未检测到可用本地缓存，请先手动指定目录'));
          return;
        }
        const snap = await startBlueprintWatch(selectedCache);
        setSnapshot(snap);
        toast.success(t('blueprint.watchStarted', '已开启自动监听，游戏内保存退出星球建设后将自动刷新'));
      }
    } catch (err) {
      toast.error(String(err));
    }
  };

  const handleImportFile = async (file: File) => {
    try {
      const text = await file.text();
      const baseName = file.name.replace(/\.json$/i, '');
      const snap = await importBlueprintJson(text, baseName, file.name);
      setSnapshot(snap);
      setViewMode('diff');
      setSelectedZoneId(null);
      toast.success(t('blueprint.importSuccess', { name: baseName, defaultValue: `已载入蓝图：${baseName}` }));
    } catch (err) {
      toast.error(String(err));
    }
  };

  const handleExportLive = async () => {
    if (!tauriRuntime) return;
    try {
      const jsonText = await exportLiveBlueprintJson(snapshot?.liveMapPrefix ?? 'PetitIsland');
      const savePath = await saveDialog({
        defaultPath: `petitmaker_${snapshot?.liveMapPrefix ?? 'island'}.json`,
        filters: [{ name: 'PetitMaker v3 JSON', extensions: ['json'] }],
      });
      if (!savePath) return;
      await writeTextFile(savePath, jsonText);
      toast.success(t('blueprint.exportSuccess', '已导出 PetitMaker v3 蓝图 JSON'));
    } catch (err) {
      toast.error(String(err));
    }
  };

  const handleToggleOverlay = async () => {
    if (!tauriRuntime || !snapshot) return;
    try {
      const nextOpen = !snapshot.overlay.open;
      await syncBlueprintOverlay({
        ...snapshot.overlay,
        open: nextOpen,
        clickThrough: false,
        layerMode,
        viewMode,
      });
    } catch (err) {
      toast.error(String(err));
    }
  };

  const handleToggleZoneDone = async (zoneKey: string, done: boolean) => {
    if (!tauriRuntime) return;
    try {
      const snap = await toggleBlueprintZoneDone(zoneKey, done);
      setSnapshot(snap);
    } catch (err) {
      toast.error(String(err));
    }
  };

  const handleSelectZone = (zone: BlueprintZoneItem) => {
    setSelectedZoneId(zone.id);
    setFocusZone(zone);
    setFocusSeq((s) => s + 1);
  };

  const diff = snapshot?.diff ?? null;
  const riskRequired = tauriRuntime && snapshot !== null && !snapshot.riskAcknowledged;

  return (
    <div className="flex-1 min-h-0 flex flex-col bg-bg-canvas p-4 gap-3 overflow-hidden relative">
      {/* 首次进入只读风险确认弹层 */}
      {riskRequired && (
        <div className="absolute inset-0 z-40 bg-black/55 backdrop-blur-[2px] flex items-center justify-center p-4">
          <div className="mp-card max-w-[480px] w-full p-5 space-y-4 shadow-[var(--mp-shadow-dialog)]">
            <div className="flex items-start gap-3">
              <div className="w-9 h-9 rounded-[10px] bg-amber-500/15 text-amber-500 flex items-center justify-center shrink-0">
                <ShieldAlert className="w-5 h-5" />
              </div>
              <div className="space-y-1">
                <h2 className="text-[15px] font-semibold text-text-primary">
                  {t('blueprint.riskTitle', '本地缓存只读解析声明')}
                </h2>
                <p className="text-[12.5px] leading-relaxed text-text-secondary">
                  {t(
                    'blueprint.riskBody',
                    '蓝图施工功能仅以只读方式解析游戏本地生成的 NVDB 与 BTID 地形缓存文件，绝不修改任何游戏文件、不注入游戏进程、不干涉联机通信。确认后即可启用本地缓存探测与施工对比。',
                  )}
                </p>
              </div>
            </div>
            <div className="flex justify-end">
              <button
                type="button"
                onClick={handleAcknowledgeRisk}
                className="px-4 h-8 rounded-[8px] bg-accent text-white text-[13px] font-medium hover:opacity-90 transition-opacity"
              >
                {t('blueprint.riskConfirm', '已知晓，启用只读解析')}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 顶部控制栏 */}
      <div className="mp-card px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <div className="flex items-center gap-1.5 pr-1">
            <Layers className="w-4 h-4 text-accent shrink-0" />
            <h1 className="text-[14px] font-semibold text-text-primary whitespace-nowrap">
              {t('blueprint.title', '蓝图施工')}
            </h1>
          </div>

          {tauriRuntime && (
            <>
              <select
                value={selectedCacheKey}
                onChange={(e) => setSelectedCacheKey(e.target.value)}
                className="h-8 px-2.5 rounded-[8px] bg-bg-elevated border border-border-subtle text-[12px] text-text-primary max-w-[210px]"
              >
                {caches.length === 0 ? (
                  <option value="">{t('blueprint.noCacheFound', '未发现本地缓存')}</option>
                ) : (
                  caches.map((item) => (
                    <option key={cacheKeyOf(item)} value={cacheKeyOf(item)}>
                      UID {item.uid} · {item.mapKeyPrefix} ({item.layerCount}L)
                    </option>
                  ))
                )}
              </select>

              <button
                type="button"
                onClick={handlePickCacheDir}
                className="h-8 px-2.5 rounded-[8px] bg-bg-elevated hover:bg-bg-hover border border-border-subtle text-[12px] text-text-primary inline-flex items-center gap-1.5 transition-colors"
              >
                <FolderOpen className="w-3.5 h-3.5 text-text-secondary" />
                <span>{t('blueprint.selectCacheDir', '缓存目录')}</span>
              </button>

              <button
                type="button"
                disabled={loading}
                onClick={handleLoadLiveCache}
                className="h-8 px-2.5 rounded-[8px] bg-accent text-white text-[12px] font-medium hover:opacity-90 disabled:opacity-50 inline-flex items-center gap-1.5 transition-opacity"
              >
                <RefreshCw className={clsx('w-3.5 h-3.5', loading && 'animate-spin')} />
                <span>{t('blueprint.loadLive', '读取实景')}</span>
              </button>

              <button
                type="button"
                onClick={handleToggleWatch}
                className={clsx(
                  'h-8 px-2.5 rounded-[8px] border text-[12px] inline-flex items-center gap-1.5 transition-colors',
                  snapshot?.watching
                    ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-500 font-medium'
                    : 'bg-bg-elevated border-border-subtle text-text-secondary hover:text-text-primary',
                )}
              >
                <Radio className="w-3.5 h-3.5" />
                <span>
                  {snapshot?.watching
                    ? t('blueprint.watchingOn', '监听中')
                    : t('blueprint.watchOff', '自动刷新')}
                </span>
              </button>
            </>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {tauriRuntime && (
            <>
              <input
                ref={fileInputRef}
                type="file"
                accept=".json,application/json"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handleImportFile(file);
                  e.target.value = '';
                }}
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="h-8 px-2.5 rounded-[8px] bg-bg-elevated hover:bg-bg-hover border border-border-subtle text-[12px] text-text-primary inline-flex items-center gap-1.5 transition-colors"
              >
                <Upload className="w-3.5 h-3.5 text-text-secondary" />
                <span>{t('blueprint.importJson', '导入蓝图')}</span>
              </button>

              {snapshot?.targetGrid && (
                <button
                  type="button"
                  onClick={() => void clearBlueprintTarget().then(setSnapshot)}
                  title={t('blueprint.clearTarget', '清除目标蓝图')}
                  className="h-8 px-2 rounded-[8px] bg-bg-elevated hover:bg-bg-hover border border-border-subtle text-text-secondary hover:text-red-500 inline-flex items-center transition-colors"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              )}

              <button
                type="button"
                disabled={!snapshot?.liveGrid}
                onClick={handleExportLive}
                className="h-8 px-2.5 rounded-[8px] bg-bg-elevated hover:bg-bg-hover border border-border-subtle text-[12px] text-text-primary disabled:opacity-45 inline-flex items-center gap-1.5 transition-colors"
              >
                <Download className="w-3.5 h-3.5 text-text-secondary" />
                <span>{t('blueprint.exportV3', '导出 v3')}</span>
              </button>

              <button
                type="button"
                onClick={handleToggleOverlay}
                className={clsx(
                  'h-8 px-2.5 rounded-[8px] border text-[12px] inline-flex items-center gap-1.5 transition-colors',
                  snapshot?.overlay.open
                    ? 'bg-[var(--mp-selected-bg)] border-[var(--mp-selected-border)] text-accent font-medium'
                    : 'bg-bg-elevated border-border-subtle text-text-primary hover:bg-bg-hover',
                )}
              >
                <PictureInPicture2 className="w-3.5 h-3.5" />
                <span>
                  {snapshot?.overlay.open
                    ? t('blueprint.closeOverlay', '关闭浮窗')
                    : t('blueprint.openOverlay', '迷你浮窗')}
                </span>
              </button>
            </>
          )}
        </div>
      </div>

      {/* 统计 KPI 与保存脉冲栏 */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-2 shrink-0">
        <div className="mp-card px-3 py-2">
          <div className="text-[11px] text-text-muted">{t('blueprint.kpi.progress', '施工完成率')}</div>
          <div className="text-[16px] font-semibold text-text-primary tabular-nums">
            {diff ? `${diff.completionPercent.toFixed(1)}%` : '--'}
          </div>
        </div>
        <div className="mp-card px-3 py-2">
          <div className="text-[11px] text-text-muted">{t('blueprint.kpi.addTerrain', '需垫高 (+土块)')}</div>
          <div className="text-[16px] font-semibold text-emerald-500 tabular-nums">
            {diff ? diff.tooLowCount : 0}
          </div>
        </div>
        <div className="mp-card px-3 py-2">
          <div className="text-[11px] text-text-muted">{t('blueprint.kpi.removeTerrain', '需铲平 (-土块)')}</div>
          <div className="text-[16px] font-semibold text-rose-500 tabular-nums">
            {diff ? diff.tooHighCount : 0}
          </div>
        </div>
        <div className="mp-card px-3 py-2">
          <div className="text-[11px] text-text-muted">{t('blueprint.kpi.waterDiff', '水面挖掘 / 回填')}</div>
          <div className="text-[16px] font-semibold text-sky-500 tabular-nums">
            {diff ? `${diff.missingWaterCount} / ${diff.extraWaterCount}` : '0 / 0'}
          </div>
        </div>
        <div className="mp-card px-3 py-2 col-span-2 md:col-span-1">
          <div className="text-[11px] text-text-muted">{t('blueprint.kpi.lastSync', '最近同步')}</div>
          <div className="text-[12px] font-medium text-text-primary truncate tabular-nums mt-0.5">
            {snapshot?.savePulse
              ? `${snapshot.savePulse.syncedAt} (+${snapshot.savePulse.newlyCompleted} / -${snapshot.savePulse.regressed})`
              : snapshot?.liveSyncedAt ?? '--'}
          </div>
        </div>
      </div>

      {/* 主体：左侧画布 + 层/模式工具条，右侧施工区块清单 */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-[1fr_300px] gap-3 overflow-hidden">
        <div className="mp-card p-3 flex flex-col gap-2.5 min-h-0 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
            {/* 视图模式 */}
            <div className="inline-flex rounded-[8px] bg-bg-elevated p-0.5 border border-border-subtle">
              {(
                [
                  { id: 'diff', label: t('blueprint.mode.diff', '施工对比') },
                  { id: 'live', label: t('blueprint.mode.live', '当前实景') },
                  { id: 'target', label: t('blueprint.mode.target', '目标蓝图') },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setViewMode(m.id)}
                  className={clsx(
                    'px-2.5 h-7 rounded-[6px] text-[12px] transition-colors inline-flex items-center gap-1',
                    viewMode === m.id
                      ? 'bg-[var(--mp-selected-bg)] text-accent font-semibold'
                      : 'text-text-secondary hover:text-text-primary',
                  )}
                >
                  <Eye className="w-3 h-3" />
                  <span>{m.label}</span>
                </button>
              ))}
            </div>

            {/* 高度层过滤 */}
            <div className="flex flex-wrap items-center gap-1">
              {layerOptions.map((opt) => (
                <button
                  key={opt.key}
                  type="button"
                  onClick={() => setLayerMode(opt.key)}
                  className={clsx(
                    'px-2 h-7 rounded-[6px] text-[11.5px] border transition-colors',
                    layerMode === opt.key
                      ? 'bg-[var(--mp-selected-bg)] border-[var(--mp-selected-border)] text-accent font-semibold'
                      : 'bg-bg-elevated border-border-subtle text-text-secondary hover:text-text-primary',
                  )}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <BlueprintCanvas
            liveGrid={snapshot?.liveGrid ?? null}
            targetGrid={snapshot?.targetGrid ?? null}
            diff={diff}
            viewMode={viewMode}
            layerMode={layerMode}
            selectedZoneId={selectedZoneId}
            focusZone={focusZone}
            focusSeq={focusSeq}
            onSelectZone={setSelectedZoneId}
          />

          {/* 紧凑图例 */}
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-text-secondary shrink-0">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-[#34d399]" />
              {t('blueprint.legend.add', '需垫高')}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-[#f87171]" />
              {t('blueprint.legend.remove', '需铲平')}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-[#38bdf8]" />
              {t('blueprint.legend.digWater', '需挖水')}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-[#fbbf24]" />
              {t('blueprint.legend.fillWater', '需回填')}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-[#c084fc]" />
              {t('blueprint.legend.waterElev', '水位差')}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-[2px] bg-[#4a8058]" />
              {t('blueprint.legend.aligned', '已对齐')}
            </span>
          </div>
        </div>

        <BlueprintZoneList
          zones={diff?.zones ?? []}
          selectedZoneId={selectedZoneId}
          layerMode={layerMode}
          readOnly={!tauriRuntime}
          onSelectZone={handleSelectZone}
          onToggleManualDone={handleToggleZoneDone}
        />
      </div>
    </div>
  );
}
