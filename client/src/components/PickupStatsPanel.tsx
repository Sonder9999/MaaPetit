import { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { Calendar, Search } from 'lucide-react';
import { SelectDropdown } from './ui/SelectDropdown';
import { Segmented } from './ui/FeaturePage';
import { formatDateTime, type FishingStatsAccount } from './FishingReportPanel';

export type PickupSource = 'pickup' | 'catch' | 'bug' | 'other';
export type PickupSourceFilter = 'all' | PickupSource;
export type PickupSortBy = 'count' | 'recent';
export type PickupScopeMode = 'day' | 'all';

export interface PickupSourceCounts {
  pickup: number;
  catch: number;
  bug: number;
  other: number;
}

export interface PickupItemRecord {
  count: number;
  last_acquired_at?: string | null;
  sources?: Partial<Record<PickupSource, number>>;
}

export interface PickupEvent {
  name: string;
  qty: number;
  source: PickupSource;
  time: string;
}

export interface PickupDaySummary {
  total_items: number;
  unique_items: number;
  by_source: Partial<PickupSourceCounts>;
}

export interface PickupDayDoc {
  summary: PickupDaySummary;
  items: Record<string, PickupItemRecord>;
  events: PickupEvent[];
}

export interface PickupTotals {
  first_recorded_at?: string | null;
  active_days: number;
  total_items: number;
  unique_items: number;
  by_source: Partial<PickupSourceCounts>;
  items: Record<string, PickupItemRecord>;
}

export interface PickupStatsLedger {
  schema_version: number;
  scope: string;
  account_key: string;
  updated_at?: string | null;
  totals: PickupTotals;
  days: Record<string, PickupDayDoc>;
}

export interface PickupStatsResponse {
  selected_key: string;
  accounts: FishingStatsAccount[];
  stats: PickupStatsLedger;
}

export interface PickupItemRow {
  name: string;
  count: number;
  lastAcquiredAt: string | null;
  sources: Partial<Record<PickupSource, number>>;
}

export const PICKUP_SOURCES: readonly PickupSource[] = ['pickup', 'catch', 'bug', 'other'];

export function buildPickupStatsApiPath(
  basePath: '/pickup-stats' | '/pickup-stats/clear',
  accountKey?: string | null,
): string {
  const key = accountKey?.trim();
  if (!key) return basePath;
  return `${basePath}?accountKey=${encodeURIComponent(key)}`;
}

export function buildPickupStatsExportFilename(
  accountKey: string | null | undefined,
  todayKey: string,
): string {
  const key = accountKey?.trim();
  if (key && key !== 'default') {
    const safe = key.replace(/[^A-Za-z0-9_-]/g, '-');
    return `maapetit-pickup-stats-${safe}-${todayKey}.json`;
  }
  return `maapetit-pickup-stats-${todayKey}.json`;
}

export function filterAndSortPickupItems(
  items: Record<string, PickupItemRecord> | undefined | null,
  options: {
    query?: string;
    sourceFilter?: PickupSourceFilter;
    sortBy?: PickupSortBy;
  } = {},
): PickupItemRow[] {
  const query = (options.query ?? '').trim().toLowerCase();
  const sourceFilter = options.sourceFilter ?? 'all';
  const sortBy = options.sortBy ?? 'count';
  const rows: PickupItemRow[] = [];

  for (const [name, rec] of Object.entries(items ?? {})) {
    if (!name.trim()) continue;
    if (query && !name.toLowerCase().includes(query)) continue;
    const sources = rec.sources ?? {};
    const count =
      sourceFilter === 'all'
        ? rec.count ?? 0
        : sources[sourceFilter] ?? 0;
    if (count <= 0) continue;
    rows.push({
      name,
      count,
      lastAcquiredAt: rec.last_acquired_at ?? null,
      sources,
    });
  }

  return rows.sort((a, b) => {
    if (sortBy === 'recent') {
      const ta = a.lastAcquiredAt ?? '';
      const tb = b.lastAcquiredAt ?? '';
      if (tb !== ta) return tb.localeCompare(ta);
    }
    return b.count - a.count || a.name.localeCompare(b.name, 'zh-CN');
  });
}

export function hasPickupRecords(stats: PickupStatsLedger | null | undefined): boolean {
  if (!stats) return false;
  return (
    (stats.totals?.total_items ?? 0) > 0 ||
    Object.keys(stats.days ?? {}).length > 0
  );
}

const SOURCE_PILL_CLASS: Record<PickupSource, string> = {
  pickup: 'mp-pill-accent',
  catch: 'mp-pill-ok',
  bug: 'mp-pill-purple',
  other: 'mp-pill-neutral',
};

export interface PickupStatsPanelProps {
  data: PickupStatsResponse | null;
  loading: boolean;
  error: string;
  todayKey: string;
  selectedDay: string;
  onSelectedDayChange: (day: string) => void;
  onNavigateAssist?: () => void;
  canOpenAssist?: boolean;
}

export function PickupStatsPanel({
  data,
  loading,
  error,
  todayKey,
  selectedDay,
  onSelectedDayChange,
  onNavigateAssist,
  canOpenAssist = false,
}: PickupStatsPanelProps) {
  const { t } = useTranslation();
  const [scopeMode, setScopeMode] = useState<PickupScopeMode>('day');
  const [query, setQuery] = useState('');
  const [sourceFilter, setSourceFilter] = useState<PickupSourceFilter>('all');
  const [sortBy, setSortBy] = useState<PickupSortBy>('count');

  const stats = data?.stats;
  const availableDays = useMemo(() => {
    const keys = Object.keys(stats?.days ?? {}).sort().reverse();
    if (!keys.includes(todayKey)) {
      return [todayKey, ...keys];
    }
    return keys;
  }, [stats?.days, todayKey]);

  const activeDay = availableDays.includes(selectedDay) ? selectedDay : todayKey;
  const dayDoc = stats?.days?.[activeDay];
  const hasAny = hasPickupRecords(stats);

  const scopeItemsMap = scopeMode === 'day' ? dayDoc?.items : stats?.totals?.items;
  const scopeTotalItems =
    scopeMode === 'day'
      ? dayDoc?.summary?.total_items ?? 0
      : stats?.totals?.total_items ?? 0;
  const scopeUniqueItems =
    scopeMode === 'day'
      ? dayDoc?.summary?.unique_items ?? 0
      : stats?.totals?.unique_items ?? 0;
  const scopeBySource: PickupSourceCounts = useMemo(() => {
    const raw =
      scopeMode === 'day'
        ? dayDoc?.summary?.by_source
        : stats?.totals?.by_source;
    return {
      pickup: raw?.pickup ?? 0,
      catch: raw?.catch ?? 0,
      bug: raw?.bug ?? 0,
      other: raw?.other ?? 0,
    };
  }, [dayDoc?.summary?.by_source, scopeMode, stats?.totals?.by_source]);

  const rows = useMemo(
    () =>
      filterAndSortPickupItems(scopeItemsMap, {
        query,
        sourceFilter,
        sortBy,
      }),
    [query, scopeItemsMap, sortBy, sourceFilter],
  );

  const filteredTotal = useMemo(
    () => rows.reduce((sum, r) => sum + r.count, 0),
    [rows],
  );

  const recentEvents = useMemo(() => {
    const rawEvents: PickupEvent[] =
      scopeMode === 'day'
        ? dayDoc?.events ?? []
        : Object.keys(stats?.days ?? {})
            .sort()
            .flatMap((d) => stats?.days?.[d]?.events ?? []);
    const q = query.trim().toLowerCase();
    return rawEvents
      .filter((ev) => {
        if (sourceFilter !== 'all' && ev.source !== sourceFilter) return false;
        if (q && !ev.name.toLowerCase().includes(q)) return false;
        return true;
      })
      .slice(-30)
      .reverse();
  }, [dayDoc?.events, query, scopeMode, sourceFilter, stats?.days]);

  const sourceLabel = (src: PickupSource) => t(`pickupStats.source.${src}`);

  if (error) {
    return (
      <div className="mp-card p-6 text-center text-sm text-error">
        {t('pickupStats.loadFailed', { error })}
      </div>
    );
  }

  return (
    <div className="w-full flex flex-col gap-4 shrink-0 lg:flex-1 lg:min-h-0">
      {/* Scope & Day selector bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Segmented
            label={t('pickupStats.scopeLabel')}
            value={scopeMode}
            onChange={setScopeMode}
            options={[
              ['day', t('pickupStats.scopeDay')],
              ['all', t('pickupStats.scopeAll')],
            ]}
          />
          {scopeMode === 'day' && (
            <SelectDropdown
              ariaLabel={t('pickupStats.daySelectLabel')}
              value={activeDay}
              onChange={onSelectedDayChange}
              align="start"
              minMenuWidth={180}
              className="min-w-[152px]"
              triggerClassName="!h-8 !rounded-[8px] !border-border-strong !bg-bg-elevated !px-2.5 !text-xs !font-semibold !text-text-primary tabular-nums"
              triggerLeading={<Calendar className="h-3.5 w-3.5 shrink-0 text-text-muted" />}
              options={availableDays.map((day) => {
                const count = stats?.days?.[day]?.summary?.total_items ?? 0;
                const tag = day === todayKey ? ` (${t('pickupStats.today')})` : '';
                return {
                  value: day,
                  label: `${day}${tag}${count > 0 ? ` · ${count}` : ''}`,
                };
              })}
            />
          )}
        </div>
        {stats?.updated_at && (
          <span className="text-xs text-text-muted tabular-nums">
            {t('pickupStats.updatedAt', { time: formatDateTime(stats.updated_at) })}
          </span>
        )}
      </div>

      {/* KPI cards */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4 shrink-0">
        <div className="mp-card p-3 sm:p-4 flex flex-col gap-1.5">
          <span className="text-xs font-medium text-text-muted">
            {scopeMode === 'day' ? t('pickupStats.kpiDayTotal') : t('pickupStats.kpiAllTotal')}
          </span>
          <div className="text-xl sm:text-2xl font-bold leading-7 tabular-nums text-text-primary flex items-baseline gap-1">
            <span>{scopeTotalItems.toLocaleString('zh-CN')}</span>
            <span className="text-[13px] font-medium text-text-secondary">
              {t('pickupStats.unitItems')}
            </span>
          </div>
          <div className="text-xs text-text-muted tabular-nums">
            {t('pickupStats.kpiSourceSplit', {
              pickup: scopeBySource.pickup,
              catch: scopeBySource.catch,
              bug: scopeBySource.bug,
            })}
          </div>
        </div>

        <div className="mp-card p-3 sm:p-4 flex flex-col gap-1.5">
          <span className="text-xs font-medium text-text-muted">{t('pickupStats.kpiUnique')}</span>
          <div className="text-xl sm:text-2xl font-bold leading-7 tabular-nums text-text-primary flex items-baseline gap-1">
            <span>{scopeUniqueItems.toLocaleString('zh-CN')}</span>
            <span className="text-[13px] font-medium text-text-secondary">
              {t('pickupStats.unitKinds')}
            </span>
          </div>
          <div className="text-xs text-text-muted tabular-nums">
            {t('pickupStats.kpiAllUnique', { count: stats?.totals?.unique_items ?? 0 })}
          </div>
        </div>

        <div className="mp-card p-3 sm:p-4 flex flex-col gap-1.5">
          <span className="text-xs font-medium text-text-muted">{t('pickupStats.kpiPickupAndCatch')}</span>
          <div className="text-xl sm:text-2xl font-bold leading-7 tabular-nums text-text-primary flex items-baseline gap-1">
            <span>{(scopeBySource.pickup + scopeBySource.catch).toLocaleString('zh-CN')}</span>
            <span className="text-[13px] font-medium text-text-secondary">
              {t('pickupStats.unitItems')}
            </span>
          </div>
          <div className="text-xs text-text-muted tabular-nums">
            {t('pickupStats.kpiBugAndOther', {
              bug: scopeBySource.bug,
              other: scopeBySource.other,
            })}
          </div>
        </div>

        <div className="mp-card p-3 sm:p-4 flex flex-col gap-1.5">
          <span className="text-xs font-medium text-text-muted">{t('pickupStats.kpiActiveDays')}</span>
          <div className="text-xl sm:text-2xl font-bold leading-7 tabular-nums text-text-primary flex items-baseline gap-1">
            <span>{(stats?.totals?.active_days ?? 0).toLocaleString('zh-CN')}</span>
            <span className="text-[13px] font-medium text-text-secondary">
              {t('pickupStats.unitDays')}
            </span>
          </div>
          <div className="text-xs text-text-muted tabular-nums">
            {t('pickupStats.kpiLifetimeTotal', { count: stats?.totals?.total_items ?? 0 })}
          </div>
        </div>
      </div>

      {!loading && !hasAny ? (
        <section className="flex-1 min-h-56 rounded-[8px] border border-dashed border-border-strong bg-bg-elevated flex flex-col items-center justify-center text-center gap-3 p-8">
          <h2 className="text-base font-bold text-text-primary">{t('pickupStats.emptyTitle')}</h2>
          <p className="text-[13px] leading-5 text-text-muted max-w-[440px]">
            {t('pickupStats.emptyDesc')}
          </p>
          {canOpenAssist && onNavigateAssist && (
            <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
              <button
                type="button"
                onClick={onNavigateAssist}
                className="mp-btn mp-btn-sm mp-btn-primary"
              >
                {t('pickupStats.openAssist')}
              </button>
            </div>
          )}
        </section>
      ) : (
        <>
          {/* Aggregated items table */}
          <section className="mp-card flex flex-col shrink-0">
            <div className="mp-card-head flex-wrap">
              <h2 className="mp-card-title">{t('pickupStats.tableTitle')}</h2>
              <div className="flex flex-wrap items-center gap-2 min-w-0 w-full sm:w-auto">
                <div className="relative w-full sm:w-44">
                  <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-text-muted" />
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder={t('pickupStats.searchPlaceholder')}
                    className="w-full h-8 rounded-[8px] border border-border-strong bg-bg-elevated pl-8 pr-2.5 text-xs text-text-primary outline-none focus:border-accent"
                  />
                </div>
                <Segmented
                  label={t('pickupStats.sourceFilterLabel')}
                  value={sourceFilter}
                  onChange={setSourceFilter}
                  options={[
                    ['all', t('pickupStats.source.all')],
                    ['pickup', t('pickupStats.source.pickup')],
                    ['catch', t('pickupStats.source.catch')],
                    ['bug', t('pickupStats.source.bug')],
                    ['other', t('pickupStats.source.other')],
                  ]}
                />
                <Segmented
                  label={t('pickupStats.sortLabel')}
                  value={sortBy}
                  onChange={setSortBy}
                  options={[
                    ['count', t('pickupStats.sortCount')],
                    ['recent', t('pickupStats.sortRecent')],
                  ]}
                />
              </div>
            </div>

            {loading && !data ? (
              <div className="py-10 text-center text-sm text-text-muted">
                {t('pickupStats.loading')}
              </div>
            ) : rows.length === 0 ? (
              <div className="p-8 text-center text-xs text-text-muted">
                {query || sourceFilter !== 'all'
                  ? t('pickupStats.emptyFiltered')
                  : t('pickupStats.emptyDay')}
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="mp-table table-fixed w-full min-w-[560px]">
                  <colgroup>
                    <col className="w-[32%]" />
                    <col className="w-[26%]" />
                    <col className="w-[20%]" />
                    <col className="w-[22%]" />
                  </colgroup>
                  <thead>
                    <tr>
                      <th className="!pl-4">{t('pickupStats.colName')}</th>
                      <th>{t('pickupStats.colSource')}</th>
                      <th className="r">{t('pickupStats.colCount')}</th>
                      <th className="r !pr-4">{t('pickupStats.colLastTime')}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((row) => {
                      const sharePct =
                        filteredTotal > 0
                          ? Math.round((row.count / filteredTotal) * 1000) / 10
                          : 0;
                      const activeSources = PICKUP_SOURCES.filter(
                        (src) => (row.sources[src] ?? 0) > 0,
                      );
                      return (
                        <tr key={row.name}>
                          <td className="!pl-4 font-medium text-text-primary">
                            {row.name}
                          </td>
                          <td>
                            <div className="flex flex-wrap items-center gap-1">
                              {activeSources.map((src) => (
                                <span
                                  key={src}
                                  className={clsx('mp-pill', SOURCE_PILL_CLASS[src])}
                                >
                                  {sourceLabel(src)}
                                  {activeSources.length > 1
                                    ? ` ${row.sources[src]}`
                                    : ''}
                                </span>
                              ))}
                            </div>
                          </td>
                          <td className="r tabular-nums">
                            <span className="font-semibold text-text-primary">
                              {row.count.toLocaleString('zh-CN')}
                            </span>
                            <span className="inline-block w-12 text-xs text-text-muted ml-2">
                              {sharePct}%
                            </span>
                          </td>
                          <td className="r !pr-4 font-mono text-xs text-text-muted tabular-nums">
                            {formatDateTime(row.lastAcquiredAt)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {/* Recent acquisition records */}
          {recentEvents.length > 0 && (
            <section className="mp-card flex flex-col shrink-0">
              <div className="mp-card-head">
                <h2 className="mp-card-title">{t('pickupStats.recentTitle')}</h2>
                <span className="text-xs text-text-muted tabular-nums">
                  {t('pickupStats.recentCount', { count: recentEvents.length })}
                </span>
              </div>
              <div className="divide-y divide-border">
                {recentEvents.map((ev, idx) => (
                  <div
                    key={`${ev.time}-${ev.name}-${idx}`}
                    className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 text-xs"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <span className={clsx('mp-pill', SOURCE_PILL_CLASS[ev.source])}>
                        {sourceLabel(ev.source)}
                      </span>
                      <span className="font-medium text-text-primary truncate">{ev.name}</span>
                      <span className="font-semibold text-text-secondary tabular-nums">
                        x{ev.qty}
                      </span>
                    </div>
                    <span className="font-mono text-text-muted tabular-nums">
                      {formatDateTime(ev.time)}
                    </span>
                  </div>
                ))}
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
