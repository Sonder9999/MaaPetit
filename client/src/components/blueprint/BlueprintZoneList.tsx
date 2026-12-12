import { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { CheckSquare, Crosshair, Square } from 'lucide-react';
import type { BlueprintLayerMode, BlueprintZoneItem } from '@/types/blueprint';

export interface BlueprintZoneListProps {
  zones: BlueprintZoneItem[];
  selectedZoneId: number | null;
  layerMode: BlueprintLayerMode;
  readOnly?: boolean;
  onSelectZone: (zone: BlueprintZoneItem) => void;
  onToggleManualDone: (zoneKey: string, done: boolean) => void;
}

export function BlueprintZoneList({
  zones,
  selectedZoneId,
  layerMode,
  readOnly = false,
  onSelectZone,
  onToggleManualDone,
}: BlueprintZoneListProps) {
  const { t } = useTranslation();
  const [hideCompleted, setHideCompleted] = useState(false);

  const visibleZones = useMemo(() => {
    return zones.filter((z) => {
      if (layerMode === 'water' && z.layerKind !== 'water') return false;
      if (layerMode.startsWith('L')) {
        const layerNum = Number(layerMode.slice(1));
        if (z.layerKind !== 'elevation' || z.layerNumber !== layerNum) return false;
      }
      if (hideCompleted && (z.diffCells === 0 || z.manualDone)) return false;
      return true;
    });
  }, [zones, layerMode, hideCompleted]);

  const manualDoneCount = useMemo(
    () => zones.filter((z) => z.manualDone || z.diffCells === 0).length,
    [zones],
  );

  return (
    <div className="mp-card flex flex-col min-h-0 h-full overflow-hidden">
      <div className="px-3 py-2.5 border-b border-border-subtle flex items-center justify-between gap-2 shrink-0">
        <div className="min-w-0">
          <div className="text-[13px] font-semibold text-text-primary truncate">
            {t('blueprint.zonesTitle', '施工区块清单')}
          </div>
          <div className="text-[11px] text-text-muted tabular-nums">
            {t('blueprint.zonesSummary', {
              done: manualDoneCount,
              total: zones.length,
              defaultValue: `已完成 ${manualDoneCount} / ${zones.length} 个区块`,
            })}
          </div>
        </div>
        <button
          type="button"
          onClick={() => setHideCompleted((v) => !v)}
          className={clsx(
            'px-2 py-1 rounded-[6px] text-[11px] border transition-colors shrink-0',
            hideCompleted
              ? 'bg-[var(--mp-selected-bg)] border-[var(--mp-selected-border)] text-accent font-medium'
              : 'bg-bg-elevated border-border-subtle text-text-secondary hover:text-text-primary',
          )}
        >
          {t('blueprint.hideDone', '隐藏已完成')}
        </button>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto p-2 space-y-1.5">
        {visibleZones.length === 0 ? (
          <div className="py-8 text-center text-[12px] text-text-muted">
            {t('blueprint.noZones', '当前筛选条件下无待施工区块')}
          </div>
        ) : (
          visibleZones.map((zone) => {
            const isSelected = selectedZoneId === zone.id;
            const isFinished = zone.diffCells === 0 || zone.manualDone;
            return (
              <div
                key={zone.zoneKey}
                className={clsx(
                  'rounded-[8px] border px-2.5 py-2 transition-colors',
                  isSelected
                    ? 'bg-[var(--mp-selected-bg)] border-[var(--mp-selected-border)]'
                    : 'bg-bg-elevated/60 border-border-subtle hover:bg-bg-hover',
                  isFinished && 'opacity-70',
                )}
              >
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={readOnly}
                    onClick={() => onToggleManualDone(zone.zoneKey, !zone.manualDone)}
                    title={t('blueprint.toggleMark', '切换土建完成标记')}
                    className={clsx(
                      'shrink-0 text-text-secondary hover:text-accent transition-colors',
                      readOnly && 'opacity-50 cursor-not-allowed',
                    )}
                  >
                    {zone.manualDone ? (
                      <CheckSquare className="w-4 h-4 text-accent" />
                    ) : (
                      <Square className="w-4 h-4" />
                    )}
                  </button>

                  <button
                    type="button"
                    onClick={() => onSelectZone(zone)}
                    className="flex-1 min-w-0 text-left flex items-center gap-1.5"
                  >
                    <span className="px-1.5 py-0.5 rounded bg-bg-canvas border border-border-subtle text-[10px] font-semibold text-text-secondary shrink-0">
                      {zone.layerTag}
                    </span>
                    <span className="text-[12px] font-medium text-text-primary truncate">
                      {zone.name}
                    </span>
                  </button>

                  <button
                    type="button"
                    onClick={() => onSelectZone(zone)}
                    title={t('blueprint.locateZone', '定位到画布')}
                    className="p-1 rounded hover:bg-bg-canvas text-text-muted hover:text-text-primary shrink-0"
                  >
                    <Crosshair className="w-3.5 h-3.5" />
                  </button>
                </div>

                <div className="mt-1.5 flex items-center justify-between text-[11px] text-text-muted tabular-nums">
                  <span>
                    ({zone.minX},{zone.minY}) {zone.width}x{zone.height}
                  </span>
                  <span>
                    {zone.doneCells}/{zone.totalCells} ({zone.progressPercent.toFixed(1)}%)
                  </span>
                </div>

                <div className="mt-1 h-1.5 w-full rounded-full bg-bg-canvas overflow-hidden">
                  <div
                    className={clsx(
                      'h-full rounded-full transition-all',
                      isFinished ? 'bg-emerald-500' : 'bg-accent',
                    )}
                    style={{ width: `${Math.min(100, Math.max(0, zone.progressPercent))}%` }}
                  />
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
