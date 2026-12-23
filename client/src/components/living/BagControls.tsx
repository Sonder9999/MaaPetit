import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import type { TFunction } from 'i18next';
import clsx from 'clsx';
import { Backpack, Play, RefreshCw, Square } from 'lucide-react';
import { presetBagSection, startBagScan, stopBagScan, toggleBagTab, useBag } from '@/services/bagService';
import { ALL_BAG_TABS, type BagTabId } from '@/services/backpackService';
import { BAG_SECTIONS, bagEntry, type BagShelf } from '@/utils/bagLiving';
import type { LivingCatalogId } from '@/utils/livingCatalog';
import { Button } from '../ui/Button';
import { DialogFrame } from '../ui/DialogFrame';
import { LivingIconDownloads } from './LivingIconDownloads';

/** 按游戏背包的页签叫：那里是「服装」，图鉴和万象收藏里是「服饰」 */
const TAB_LABELS: Readonly<Record<BagTabId, string>> = {
  furniture: 'bag.tabFurniture',
  clothing: 'bag.tabClothing',
  consumables: 'bag.tabConsumables',
  planting: 'bag.tabPlanting',
  creatures: 'bag.tabCreatures',
  other: 'bag.tabOther',
};

/** 「扫描背包」按钮和窗口；`section` 是所在的页面，默认只扫那一类 */
export function BagControls({ section }: { section: LivingCatalogId }) {
  const { t, i18n } = useTranslation();
  const [open, setOpen] = useState(false);
  const { busy, stopping, tabs, lines, shelves, fullResults, loadFailed } = useBag();
  const label = t(busy ? 'bag.running' : 'bag.trigger');

  const summary = (key: LivingCatalogId, shelf: BagShelf) => {
    const counts = Object.values(shelf.counts);
    const unread = counts.filter((count) => count === null).length;
    const carried = Object.keys(shelf.carried?.counts ?? {}).length;
    return (
      <div key={key} className="space-y-0.5" data-bag-summary={key}>
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="font-medium text-text-primary">
            {t('bag.found', { section: t(TAB_LABELS[key]), count: counts.length })}
          </span>
          <span className="tabular-nums text-text-muted">{t('bag.scannedAt', { time: bagTime(shelf.at, i18n.language) })}</span>
        </div>
        {shelf.unknown > 0 && <p className="text-warning">{t('bag.unknown', { count: shelf.unknown })}</p>}
        {unread > 0 && <p className="text-text-secondary">{t('bag.unread', { count: unread })}</p>}
        {carried > 0 && <p className="text-text-secondary">{t('bag.carried', { count: carried })}</p>}
      </div>
    );
  };
  const extraSummary = (key: Exclude<BagTabId, LivingCatalogId>) => {
    const tabResult = fullResults[key];
    if (!tabResult) return null;
    const items = tabResult.items ?? [];
    const unread = items.filter((item) => item.count === null || item.count === undefined).length;
    return (
      <div key={key} className="space-y-0.5" data-bag-summary={key}>
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="font-medium text-text-primary">
            {t('bag.found', { section: t(TAB_LABELS[key]), count: items.length })}
          </span>
        </div>
        {(tabResult.unknown ?? 0) > 0 && <p className="text-warning">{t('bag.unknown', { count: tabResult.unknown })}</p>}
        {unread > 0 && <p className="text-text-secondary">{t('bag.unread', { count: unread })}</p>}
      </div>
    );
  };
  const scanned = [
    ...BAG_SECTIONS.flatMap((key) => (shelves[key] ? [summary(key, shelves[key])] : [])),
    ...ALL_BAG_TABS.filter((key): key is Exclude<BagTabId, LivingCatalogId> => !(BAG_SECTIONS as readonly string[]).includes(key))
      .flatMap((key) => {
        const node = extraSummary(key);
        return node ? [node] : [];
      }),
  ];

  return (
    <>
      <Button
        variant="quiet"
        data-testid="bag-scan-trigger"
        className={clsx(busy && '!text-accent')}
        tooltip={t('bag.tip')}
        ariaLabel={label}
        icon={busy
          ? <RefreshCw className="w-3.5 h-3.5 animate-spin shrink-0" />
          : <Backpack className="w-3.5 h-3.5 shrink-0 text-accent" />}
        collapseLabel
        onClick={() => {
          presetBagSection(section);
          setOpen(true);
        }}
      >
        {label}
      </Button>

      <DialogFrame
        open={open}
        onClose={() => setOpen(false)}
        title={t('bag.title')}
        description={t('bag.instructions')}
        width={520}
        closeLabel={t('common.close')}
        testId="bag-scan-dialog"
        footer={
          <div className="flex items-center justify-end gap-2 w-full">
            {busy ? (
              <button
                type="button"
                className="mp-btn mp-btn-sm border-error/40 text-error hover:bg-error/10"
                disabled={stopping}
                onClick={stopBagScan}
              >
                <Square className="w-3.5 h-3.5" />
                <span>{t(stopping ? 'album.stopping' : 'album.stop')}</span>
              </button>
            ) : (
              <button type="button" data-testid="bag-scan-start" className="mp-btn mp-btn-sm mp-btn-primary" onClick={() => void startBagScan()}>
                <Play className="w-3.5 h-3.5" />
                <span>{t('bag.start')}</span>
              </button>
            )}
            <button type="button" className="mp-btn mp-btn-sm" onClick={() => setOpen(false)}>{t('common.close')}</button>
          </div>
        }
      >
        <div className="space-y-4 text-xs text-text-primary">
          <div className="space-y-1.5">
            <div className="font-medium text-text-secondary">{t('bag.scopeLabel')}</div>
            <div className="flex flex-wrap gap-2">
              {ALL_BAG_TABS.map((key) => {
                const selected = tabs.includes(key);
                return (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={selected}
                    disabled={busy}
                    onClick={() => toggleBagTab(key)}
                    className={clsx('mp-btn mp-btn-sm transition-colors', selected ? 'mp-btn-selected' : 'text-text-secondary')}
                  >
                    {t(TAB_LABELS[key])}
                  </button>
                );
              })}
            </div>
          </div>
          <ul className="list-disc space-y-1 pl-4 leading-relaxed text-text-secondary">
            <li>{t('bag.iconNote')}</li>
            <li>{t('bag.countNote')}</li>
          </ul>
          <LivingIconDownloads />
          {loadFailed && <p className="text-error" data-bag-load-failed>{t('bag.loadFailed')}</p>}
          {scanned.length > 0 && (
            <div className="rounded-md border border-border bg-bg-canvas p-3 space-y-2">{scanned}</div>
          )}
          <div className="space-y-1.5">
            <div className="font-medium text-text-secondary">{t('album.logs')}</div>
            <span className="sr-only" aria-live="polite">{lines[lines.length - 1] ?? ''}</span>
            <pre className="max-h-32 overflow-auto rounded-md border border-border bg-bg-canvas p-2.5 font-mono text-caption leading-5 text-text-secondary whitespace-pre-wrap break-words">
              {lines.length ? [...lines].reverse().join('\n') : t('bag.idle')}
            </pre>
          </div>
        </div>
      </DialogFrame>
    </>
  );
}

export function bagTime(at: number, language: string): string {
  return new Date(at).toLocaleString(language, { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false });
}

/** 「背包 ×2」；没看清数量时只说在背包里，沿用的旧数后面标明 */
export function bagCountText({ count, old }: { count: number | null; old: boolean }, t: TFunction): string {
  if (count === null) return t(old ? 'bag.inBagOld' : 'bag.inBag');
  return t(old ? 'bag.countOld' : 'bag.count', { count });
}

/** 卡片上的件数；不在背包里什么都不显示 */
export function BagCount({ shelf, id }: { shelf: BagShelf | undefined; id: string }) {
  const { t } = useTranslation();
  const entry = bagEntry(shelf, id);
  if (!entry) return null;
  return (
    <span
      data-bag-count={entry.count ?? ''}
      className={clsx('mp-pill mp-pill-sm tabular-nums', entry.old ? 'mp-pill-neutral' : 'mp-pill-accent')}
    >
      {bagCountText(entry, t)}
    </span>
  );
}
