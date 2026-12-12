import { describe, expect, it } from 'vitest';
import {
  buildPickupStatsApiPath,
  buildPickupStatsExportFilename,
  filterAndSortPickupItems,
  hasPickupRecords,
  type PickupItemRecord,
  type PickupStatsLedger,
} from '../src/components/PickupStatsPanel';

function makeLedger(totalItems: number, dayKeys: string[] = []): PickupStatsLedger {
  const days: PickupStatsLedger['days'] = {};
  for (const key of dayKeys) {
    days[key] = {
      summary: { total_items: totalItems, unique_items: totalItems > 0 ? 1 : 0, by_source: {} },
      items: {},
      events: [],
    };
  }
  return {
    schema_version: 1,
    scope: 'pickup_stats',
    account_key: 'default',
    updated_at: null,
    totals: {
      first_recorded_at: null,
      active_days: dayKeys.length,
      total_items: totalItems,
      unique_items: totalItems > 0 ? 1 : 0,
      by_source: { pickup: totalItems, catch: 0, bug: 0, other: 0 },
      items: {},
    },
    days,
  };
}

describe('PickupStatsPanel helpers', () => {
  const sampleItems: Record<string, PickupItemRecord> = {
    木头: {
      count: 12,
      last_acquired_at: '2026-04-20T09:10:00+08:00',
      sources: { pickup: 10, other: 2 },
    },
    步甲虫: {
      count: 3,
      last_acquired_at: '2026-04-20T11:30:00+08:00',
      sources: { bug: 3 },
    },
    星光贝壳: {
      count: 5,
      last_acquired_at: '2026-04-20T10:15:00+08:00',
      sources: { catch: 4, pickup: 1 },
    },
  };

  it('filters by search query and sorts by count or recent', () => {
    const byCount = filterAndSortPickupItems(sampleItems, { sortBy: 'count' });
    expect(byCount.map((r) => r.name)).toEqual(['木头', '星光贝壳', '步甲虫']);

    const byRecent = filterAndSortPickupItems(sampleItems, { sortBy: 'recent' });
    expect(byRecent.map((r) => r.name)).toEqual(['步甲虫', '星光贝壳', '木头']);

    const searched = filterAndSortPickupItems(sampleItems, { query: '贝壳' });
    expect(searched).toHaveLength(1);
    expect(searched[0].name).toBe('星光贝壳');
    expect(searched[0].count).toBe(5);
  });

  it('filters by source and uses source-specific counts', () => {
    const pickupOnly = filterAndSortPickupItems(sampleItems, { sourceFilter: 'pickup' });
    expect(pickupOnly.map((r) => [r.name, r.count])).toEqual([
      ['木头', 10],
      ['星光贝壳', 1],
    ]);

    const bugOnly = filterAndSortPickupItems(sampleItems, { sourceFilter: 'bug' });
    expect(bugOnly.map((r) => [r.name, r.count])).toEqual([['步甲虫', 3]]);
  });

  it('detects empty vs populated ledger states', () => {
    expect(hasPickupRecords(null)).toBe(false);
    expect(hasPickupRecords(undefined)).toBe(false);
    expect(hasPickupRecords(makeLedger(0, []))).toBe(false);
    expect(hasPickupRecords(makeLedger(4, ['2026-04-20']))).toBe(true);
  });

  it('builds pickup stats API paths and export filenames with account isolation', () => {
    expect(buildPickupStatsApiPath('/pickup-stats')).toBe('/pickup-stats');
    expect(buildPickupStatsApiPath('/pickup-stats', 'CN:10001')).toBe(
      '/pickup-stats?accountKey=CN%3A10001',
    );
    expect(buildPickupStatsApiPath('/pickup-stats/clear', 'default')).toBe(
      '/pickup-stats/clear?accountKey=default',
    );

    expect(buildPickupStatsExportFilename('default', '2026-04-20')).toBe(
      'maapetit-pickup-stats-2026-04-20.json',
    );
    expect(buildPickupStatsExportFilename('CN:10001', '2026-04-20')).toBe(
      'maapetit-pickup-stats-CN-10001-2026-04-20.json',
    );
  });
});
