import { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { listen } from '@tauri-apps/api/event';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { GripHorizontal, Layers, MousePointerClick, X } from 'lucide-react';
import {
  getBlueprintState,
  setBlueprintOverlayClickThrough,
  setBlueprintOverlaySize,
  syncBlueprintOverlay,
} from '@/services/blueprintService';
import type {
  BlueprintLayerMode,
  BlueprintSnapshotResponse,
  BlueprintViewMode,
} from '@/types/blueprint';
import { BlueprintCanvas } from '@/components/blueprint/BlueprintCanvas';

export function BlueprintOverlayApp() {
  const { t } = useTranslation();
  const [snapshot, setSnapshot] = useState<BlueprintSnapshotResponse | null>(null);
  const [layerMode, setLayerMode] = useState<BlueprintLayerMode>('overview');
  const [viewMode, setViewMode] = useState<BlueprintViewMode>('diff');
  const [opacity, setOpacity] = useState<number>(0.88);
  const [clickThrough, setClickThrough] = useState<boolean>(false);
  const resizingRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    startW: number;
    startH: number;
  }>({ active: false, startX: 0, startY: 0, startW: 380, startH: 360 });

  useEffect(() => {
    let disposed = false;
    void getBlueprintState().then((snap) => {
      if (disposed) return;
      setSnapshot(snap);
      setOpacity(snap.overlay.opacity);
      setClickThrough(snap.overlay.clickThrough);
      setLayerMode((snap.overlay.layerMode as BlueprintLayerMode) || 'overview');
      setViewMode((snap.overlay.viewMode as BlueprintViewMode) || 'diff');
    });

    let unlisten: (() => void) | null = null;
    void listen<BlueprintSnapshotResponse>('blueprint-state-updated', (ev) => {
      if (!disposed && ev.payload) {
        setSnapshot(ev.payload);
        setOpacity(ev.payload.overlay.opacity);
        setClickThrough(ev.payload.overlay.clickThrough);
      }
    }).then((fn) => {
      if (disposed) fn();
      else unlisten = fn;
    });

    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  const layerCycleOrder = useMemo<BlueprintLayerMode[]>(() => {
    const maxL = Math.max(4, snapshot?.maxElevationLayer ?? 4);
    const list: BlueprintLayerMode[] = ['overview', 'water'];
    for (let i = 1; i <= maxL; i++) {
      list.push(`L${i}` as BlueprintLayerMode);
    }
    return list;
  }, [snapshot?.maxElevationLayer]);

  const handleCycleLayer = () => {
    const idx = layerCycleOrder.indexOf(layerMode);
    const next = layerCycleOrder[(idx + 1) % layerCycleOrder.length];
    setLayerMode(next);
  };

  const handleToggleClickThrough = async () => {
    const next = !clickThrough;
    setClickThrough(next);
    try {
      await setBlueprintOverlayClickThrough(next);
    } catch {
      setClickThrough(!next);
    }
  };

  const handleClose = async () => {
    if (snapshot) {
      await syncBlueprintOverlay({ ...snapshot.overlay, open: false });
    } else {
      await getCurrentWindow().close();
    }
  };

  const handleResizeStart = (e: React.PointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    resizingRef.current = {
      active: true,
      startX: e.screenX,
      startY: e.screenY,
      startW: window.innerWidth,
      startH: window.innerHeight,
    };
  };

  const handleResizeMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!resizingRef.current.active) return;
    const nextW = Math.max(260, Math.min(900, resizingRef.current.startW + (e.screenX - resizingRef.current.startX)));
    const nextH = Math.max(220, Math.min(800, resizingRef.current.startH + (e.screenY - resizingRef.current.startY)));
    void setBlueprintOverlaySize(nextW, nextH);
  };

  const handleResizeEnd = (e: React.PointerEvent<HTMLDivElement>) => {
    resizingRef.current.active = false;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // ignore
    }
  };

  const diff = snapshot?.diff ?? null;

  return (
    <div
      style={{ opacity }}
      className="w-screen h-screen flex flex-col rounded-[10px] overflow-hidden bg-[#101722]/95 text-slate-100 border border-white/15 shadow-2xl select-none relative"
    >
      {/* 顶部拖拽与控制栏 */}
      <div
        onMouseDown={() => {
          void getCurrentWindow().startDragging();
        }}
        className="h-9 px-2.5 bg-[#182232]/95 border-b border-white/10 flex items-center justify-between gap-2 cursor-move shrink-0"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          <GripHorizontal className="w-3.5 h-3.5 text-slate-400 shrink-0" />
          <span className="text-[12px] font-semibold truncate">
            {t('blueprint.overlayTitle', '施工悬浮窗')}
          </span>
          {diff && (
            <span className="text-[11px] text-emerald-400 font-medium tabular-nums shrink-0">
              {diff.completionPercent.toFixed(1)}%
            </span>
          )}
        </div>

        <div
          className="flex items-center gap-1 shrink-0"
          onMouseDown={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            onClick={handleCycleLayer}
            title={t('blueprint.cycleLayer', '切换高度层')}
            className="h-6 px-1.5 rounded bg-white/10 hover:bg-white/20 text-[11px] inline-flex items-center gap-1"
          >
            <Layers className="w-3 h-3" />
            <span>{layerMode === 'overview' ? 'ALL' : layerMode === 'water' ? 'W' : layerMode}</span>
          </button>

          <button
            type="button"
            onClick={handleToggleClickThrough}
            title={t('blueprint.toggleClickThrough', '切换鼠标穿透')}
            className={`h-6 px-1.5 rounded text-[11px] inline-flex items-center ${
              clickThrough ? 'bg-amber-500/30 text-amber-200' : 'bg-white/10 hover:bg-white/20'
            }`}
          >
            <MousePointerClick className="w-3 h-3" />
          </button>

          <input
            type="range"
            min={0.35}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            title={t('blueprint.opacity', '透明度')}
            className="w-14 accent-sky-400 cursor-pointer"
          />

          <button
            type="button"
            onClick={handleClose}
            title={t('common.close', '关闭')}
            className="w-6 h-6 rounded hover:bg-rose-500/30 inline-flex items-center justify-center"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* 画布区域 */}
      <div className="flex-1 min-h-0 p-1.5 flex">
        <BlueprintCanvas
          liveGrid={snapshot?.liveGrid ?? null}
          targetGrid={snapshot?.targetGrid ?? null}
          diff={diff}
          viewMode={diff ? viewMode : 'live'}
          layerMode={layerMode}
          selectedZoneId={null}
          compact
        />
      </div>

      {/* 底部摘要与右下角尺寸调节手柄 */}
      <div className="h-6 px-2.5 bg-[#182232]/90 border-t border-white/10 flex items-center justify-between text-[10.5px] text-slate-300 tabular-nums shrink-0">
        <span>
          {diff
            ? `+${diff.tooLowCount} / -${diff.tooHighCount} | W ${diff.missingWaterCount}/${diff.extraWaterCount}`
            : snapshot?.liveMapPrefix ?? t('blueprint.waitingData', '等待数据')}
        </span>
        <div
          onPointerDown={handleResizeStart}
          onPointerMove={handleResizeMove}
          onPointerUp={handleResizeEnd}
          title={t('blueprint.resizeHandle', '拖拽调整尺寸')}
          className="w-4 h-4 cursor-nwse-resize flex items-end justify-end text-slate-400 hover:text-white"
        >
          <span className="block w-2.5 h-2.5 border-r-2 border-b-2 border-current rounded-br-[2px]" />
        </div>
      </div>
    </div>
  );
}
