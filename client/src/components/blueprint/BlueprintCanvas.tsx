import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import type {
  BlueprintCell,
  BlueprintDiffResult,
  BlueprintGrid,
  BlueprintLayerMode,
  BlueprintViewMode,
  BlueprintZoneItem,
  DiffCell,
} from '@/types/blueprint';

export interface BlueprintCanvasProps {
  liveGrid: BlueprintGrid | null;
  targetGrid: BlueprintGrid | null;
  diff: BlueprintDiffResult | null;
  viewMode: BlueprintViewMode;
  layerMode: BlueprintLayerMode;
  selectedZoneId: number | null;
  focusZone?: BlueprintZoneItem | null;
  focusSeq?: number;
  compact?: boolean;
  onSelectZone?: (zoneId: number | null) => void;
}

const ELEVATION_COLORS: Record<number, [number, number, number]> = {
  0: [120, 175, 112],
  1: [104, 196, 118],
  2: [224, 174, 72],
  3: [232, 126, 62],
  4: [174, 108, 224],
  5: [226, 98, 160],
  6: [132, 106, 232],
  7: [94, 126, 236],
  8: [68, 176, 236],
};

function matchesLayerFilter(cell: DiffCell, layerMode: BlueprintLayerMode): boolean {
  if (layerMode === 'overview') return true;
  if (layerMode === 'water') {
    return cell.target.terrainType === 2 || cell.live.terrainType === 2;
  }
  const layerNum = Number(layerMode.slice(1));
  const tMatch = cell.target.terrainType === 1 && cell.target.elevation === layerNum;
  const lMatch = cell.live.terrainType === 1 && cell.live.elevation === layerNum;
  return tMatch || lMatch;
}

function matchesCellLayer(cell: BlueprintCell, layerMode: BlueprintLayerMode): boolean {
  if (layerMode === 'overview') return true;
  if (layerMode === 'water') return cell.terrainType === 2;
  const layerNum = Number(layerMode.slice(1));
  return cell.terrainType === 1 && cell.elevation === layerNum;
}

function colorForSingleCell(
  cell: BlueprintCell,
  layerMode: BlueprintLayerMode,
): [number, number, number, number] {
  if (!cell.isBuildable) return [24, 34, 48, 255];
  const active = matchesCellLayer(cell, layerMode);
  if (cell.terrainType === 2) {
    const boost = Math.min(cell.elevation * 16, 48);
    return active
      ? [36 + boost, 168 + Math.min(boost, 40), 218, 255]
      : [34, 62, 82, 255];
  }
  if (cell.terrainType === 1 && cell.elevation > 0) {
    const rgb = ELEVATION_COLORS[cell.elevation] ?? [160, 174, 192];
    return active
      ? [rgb[0], rgb[1], rgb[2], 255]
      : [Math.round(rgb[0] * 0.35), Math.round(rgb[1] * 0.35), Math.round(rgb[2] * 0.35), 255];
  }
  return layerMode === 'overview' ? [68, 104, 72, 255] : [42, 56, 48, 255];
}

function colorForDiffCell(
  cell: DiffCell,
  layerMode: BlueprintLayerMode,
  selectedZoneId: number | null,
): [number, number, number, number] {
  if (cell.kind === 'outOfBounds') return [22, 30, 42, 255];

  const inFilter = matchesLayerFilter(cell, layerMode);
  const dim = !inFilter || (selectedZoneId !== null && cell.zoneId !== selectedZoneId);

  let rgb: [number, number, number];
  switch (cell.kind) {
    case 'tooLow':
      rgb = [52, 211, 153]; // emerald: add terrain
      break;
    case 'tooHigh':
      rgb = [248, 113, 113]; // red: remove terrain
      break;
    case 'missingWater':
      rgb = [56, 189, 248]; // sky: dig water
      break;
    case 'extraWater':
      rgb = [251, 191, 36]; // amber: fill water
      break;
    case 'waterElevationMismatch':
      rgb = [192, 132, 252]; // purple: water tier mismatch
      break;
    case 'alignedFeature':
      rgb = cell.target.terrainType === 2 ? [38, 116, 148] : [74, 128, 88];
      break;
    default:
      rgb = [46, 64, 54];
      break;
  }

  if (dim && cell.kind !== 'alignedEmpty') {
    return [
      Math.round(rgb[0] * 0.38),
      Math.round(rgb[1] * 0.38),
      Math.round(rgb[2] * 0.38),
      255,
    ];
  }
  return [rgb[0], rgb[1], rgb[2], 255];
}

export function BlueprintCanvas({
  liveGrid,
  targetGrid,
  diff,
  viewMode,
  layerMode,
  selectedZoneId,
  focusZone,
  focusSeq = 0,
  compact = false,
  onSelectZone,
}: BlueprintCanvasProps) {
  const { t } = useTranslation();
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);

  const [transform, setTransform] = useState({ scale: 1, tx: 0, ty: 0 });
  const [hoverCell, setHoverCell] = useState<{ x: number; y: number } | null>(null);
  const [offscreenVersion, setOffscreenVersion] = useState(0);
  const dragRef = useRef<{
    active: boolean;
    moved: boolean;
    startX: number;
    startY: number;
    origTx: number;
    origTy: number;
  }>({ active: false, moved: false, startX: 0, startY: 0, origTx: 0, origTy: 0 });

  const activeDims = useMemo(() => {
    if (viewMode === 'diff' && diff) return { w: diff.width, h: diff.height, plaza: diff.plazaRect };
    if (viewMode === 'target' && targetGrid)
      return { w: targetGrid.width, h: targetGrid.height, plaza: targetGrid.plazaRect };
    if (liveGrid) return { w: liveGrid.width, h: liveGrid.height, plaza: liveGrid.plazaRect };
    if (targetGrid) return { w: targetGrid.width, h: targetGrid.height, plaza: targetGrid.plazaRect };
    return null;
  }, [viewMode, diff, liveGrid, targetGrid]);

  // 离屏像素缓存构建：仅在数据/视图/层过滤变化时重建 ImageData
  useEffect(() => {
    if (!activeDims) {
      offscreenRef.current = null;
      return;
    }
    const { w, h, plaza } = activeDims;
    const off = document.createElement('canvas');
    off.width = w;
    off.height = h;
    const ctx = off.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(w, h);
    const data = img.data;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        let rgba: [number, number, number, number];
        if (plaza && x >= plaza.x && x < plaza.x + plaza.width && y >= plaza.y && y < plaza.y + plaza.height) {
          rgba = [100, 116, 139, 255];
        } else if (viewMode === 'diff' && diff) {
          rgba = colorForDiffCell(diff.cells[idx], layerMode, selectedZoneId);
        } else if (viewMode === 'target' && targetGrid) {
          rgba = colorForSingleCell(targetGrid.cells[idx], layerMode);
        } else if (liveGrid) {
          rgba = colorForSingleCell(liveGrid.cells[idx], layerMode);
        } else if (targetGrid) {
          rgba = colorForSingleCell(targetGrid.cells[idx], layerMode);
        } else {
          rgba = [22, 30, 42, 255];
        }
        const p = idx * 4;
        data[p] = rgba[0];
        data[p + 1] = rgba[1];
        data[p + 2] = rgba[2];
        data[p + 3] = rgba[3];
      }
    }

    ctx.putImageData(img, 0, 0);
    offscreenRef.current = off;
    setOffscreenVersion((v) => v + 1);
  }, [activeDims, diff, liveGrid, targetGrid, viewMode, layerMode, selectedZoneId]);

  const fitToView = useCallback(() => {
    const container = containerRef.current;
    if (!container || !activeDims) return;
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    if (cw <= 0 || ch <= 0) return;
    const pad = compact ? 8 : 20;
    const scale = Math.max(0.5, Math.min((cw - pad * 2) / activeDims.w, (ch - pad * 2) / activeDims.h));
    const tx = (cw - activeDims.w * scale) * 0.5;
    const ty = (ch - activeDims.h * scale) * 0.5;
    setTransform({ scale, tx, ty });
  }, [activeDims, compact]);

  useEffect(() => {
    fitToView();
  }, [fitToView]);

  // 聚焦到指定施工区块
  useEffect(() => {
    if (!focusZone || !containerRef.current || !activeDims || focusSeq <= 0) return;
    const cw = containerRef.current.clientWidth;
    const ch = containerRef.current.clientHeight;
    if (cw <= 0 || ch <= 0) return;
    const targetScale = Math.min(
      10,
      Math.max(2.5, Math.min(cw / (focusZone.width + 12), ch / (focusZone.height + 12))),
    );
    const tx = cw * 0.5 - focusZone.centerX * targetScale;
    const ty = ch * 0.5 - focusZone.centerY * targetScale;
    setTransform({ scale: targetScale, tx, ty });
  }, [focusZone, focusSeq, activeDims]);

  // 主画布重绘（纯矩阵变换 + 可选区块高亮框 + 网格线）
  const redraw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;
    const cw = container.clientWidth;
    const ch = container.clientHeight;
    if (cw <= 0 || ch <= 0) return;

    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    const off = offscreenRef.current;
    if (!off || !activeDims) return;

    ctx.save();
    ctx.translate(transform.tx, transform.ty);
    ctx.scale(transform.scale, transform.scale);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0);

    // 放大到足够倍率时绘制轻量格子线
    if (transform.scale >= 6) {
      ctx.strokeStyle = 'rgba(255,255,255,0.12)';
      ctx.lineWidth = 1 / transform.scale;
      ctx.beginPath();
      for (let x = 0; x <= activeDims.w; x++) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, activeDims.h);
      }
      for (let y = 0; y <= activeDims.h; y++) {
        ctx.moveTo(0, y);
        ctx.lineTo(activeDims.w, y);
      }
      ctx.stroke();
    }

    // 选中施工区块边框高亮
    if (selectedZoneId !== null && diff) {
      const zone = diff.zones.find((z) => z.id === selectedZoneId);
      if (zone) {
        ctx.strokeStyle = '#facc15';
        ctx.lineWidth = Math.max(1.5 / transform.scale, 0.35);
        ctx.strokeRect(zone.minX, zone.minY, zone.width, zone.height);
      }
    }

    // 悬停格子框
    if (hoverCell) {
      ctx.strokeStyle = 'rgba(255,255,255,0.9)';
      ctx.lineWidth = Math.max(1.2 / transform.scale, 0.25);
      ctx.strokeRect(hoverCell.x, hoverCell.y, 1, 1);
    }

    ctx.restore();
  }, [activeDims, diff, hoverCell, offscreenVersion, selectedZoneId, transform]);

  useEffect(() => {
    const id = window.requestAnimationFrame(redraw);
    return () => window.cancelAnimationFrame(id);
  }, [redraw]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      redraw();
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [redraw]);

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!activeDims || !canvasRef.current) return;
    e.preventDefault();
    const rect = canvasRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    setTransform((prev) => {
      const nextScale = Math.min(16, Math.max(0.5, prev.scale * factor));
      const worldX = (mx - prev.tx) / prev.scale;
      const worldY = (my - prev.ty) / prev.scale;
      return {
        scale: nextScale,
        tx: mx - worldX * nextScale,
        ty: my - worldY * nextScale,
      };
    });
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0 && e.button !== 1) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      active: true,
      moved: false,
      startX: e.clientX,
      startY: e.clientY,
      origTx: transform.tx,
      origTy: transform.ty,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!activeDims || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
        dragRef.current.moved = true;
      }
      setTransform((prev) => ({
        ...prev,
        tx: dragRef.current.origTx + dx,
        ty: dragRef.current.origTy + dy,
      }));
      return;
    }

    const gx = Math.floor((mx - transform.tx) / transform.scale);
    const gy = Math.floor((my - transform.ty) / transform.scale);
    if (gx >= 0 && gx < activeDims.w && gy >= 0 && gy < activeDims.h) {
      setHoverCell({ x: gx, y: gy });
    } else {
      setHoverCell(null);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    if (!wasMoved && onSelectZone && diff && hoverCell) {
      const cell = diff.cells[hoverCell.y * diff.width + hoverCell.x];
      onSelectZone(cell && cell.zoneId > 0 ? cell.zoneId : null);
    }
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // ignore
    }
  };

  const hoverSummary = useMemo(() => {
    if (!hoverCell || !activeDims) return null;
    const idx = hoverCell.y * activeDims.w + hoverCell.x;
    const formatCell = (c: BlueprintCell) => {
      if (!c.isBuildable) return t('blueprint.cell.unbuildable', '不可建造');
      if (c.terrainType === 2) return t('blueprint.cell.water', { tier: c.elevation, defaultValue: `水体 (${c.elevation}层)` });
      if (c.terrainType === 1 && c.elevation > 0)
        return t('blueprint.cell.mountain', { tier: c.elevation, defaultValue: `${c.elevation}层高地` });
      return t('blueprint.cell.flat', '平地 (0层)');
    };

    if (viewMode === 'diff' && diff) {
      const dc = diff.cells[idx];
      return `(${hoverCell.x}, ${hoverCell.y}) | ${t('blueprint.hoverCurrent', '当前')}: ${formatCell(dc.live)} -> ${t('blueprint.hoverTarget', '目标')}: ${formatCell(dc.target)}`;
    }
    const grid = viewMode === 'target' ? targetGrid : liveGrid;
    if (grid) {
      return `(${hoverCell.x}, ${hoverCell.y}) | ${formatCell(grid.cells[idx])}`;
    }
    return null;
  }, [hoverCell, activeDims, viewMode, diff, liveGrid, targetGrid, t]);

  return (
    <div
      ref={containerRef}
      className="relative flex-1 min-h-0 w-full h-full overflow-hidden rounded-[10px] bg-[#141c27] border border-border-subtle select-none"
    >
      {activeDims ? (
        <canvas
          ref={canvasRef}
          onWheel={handleWheel}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => {
            dragRef.current.active = false;
            setHoverCell(null);
          }}
          onDoubleClick={fitToView}
          className="w-full h-full block cursor-grab active:cursor-grabbing"
        />
      ) : (
        <div className="w-full h-full flex items-center justify-center text-[13px] text-text-muted px-4 text-center">
          {t('blueprint.emptyCanvas', '请先读取本地地形缓存或导入 PetitMaker v3 蓝图')}
        </div>
      )}

      {hoverSummary && (
        <div className="pointer-events-none absolute left-2.5 bottom-2.5 px-2.5 py-1 rounded-[6px] bg-black/70 text-slate-100 text-[11px] font-medium tabular-nums backdrop-blur-sm border border-white/10">
          {hoverSummary}
        </div>
      )}

      {activeDims && !compact && (
        <button
          type="button"
          onClick={fitToView}
          className="absolute right-2.5 bottom-2.5 px-2 py-1 rounded-[6px] bg-black/65 hover:bg-black/80 text-slate-100 text-[11px] border border-white/15 transition-colors"
        >
          {t('blueprint.resetView', '重置视图')}
        </button>
      )}
    </div>
  );
}
