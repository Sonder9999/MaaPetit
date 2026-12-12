import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  petitServerDayKey,
  petitServerWeekKey,
  serverTimeUntilWeeklyReset,
} from '@/stores/accountStateStore';
import {
  DEFAULT_SETTLED_SCOPE,
  SETTLED_NEIGHBORS_STORAGE_KEY,
  loadSettledNeighborIds,
  resolveSettledScope,
  saveSettledNeighborIds,
  useSettledNeighborsStore,
} from '@/stores/settledNeighborsStore';
import {
  DAILY_TODO_STORAGE_KEY,
  buildSettledNeighborTodoRows,
  createInitialTodoState,
  loadDailyTodoState,
  reconcileTodoState,
  useDailyTodoStore,
} from '@/services/dailyTodoService';
import { readKnownProgress } from '@/utils/handbook';
import { filterNeighbors, neighborById } from '@/utils/handbookNeighbors';

function createMemoryStorage() {
  const store = new Map<string, string>();
  return {
    getItem: vi.fn((key: string) => store.get(key) ?? null),
    setItem: vi.fn((key: string, value: string) => {
      store.set(key, value);
    }),
    removeItem: vi.fn((key: string) => {
      store.delete(key);
    }),
    clear: vi.fn(() => {
      store.clear();
    }),
  };
}

/** 构造服务器时间（UTC+8）对应的时间戳。 */
function serverTime(isoWithoutOffset: string): number {
  return Date.parse(`${isoWithoutOffset}+08:00`);
}

describe('settled neighbors & daily todo integration', () => {
  beforeEach(() => {
    vi.stubGlobal('localStorage', createMemoryStorage());
    useSettledNeighborsStore.getState().reload(DEFAULT_SETTLED_SCOPE);
    useDailyTodoStore.getState().reload(serverTime('2026-04-06T08:00:00'));
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('switches daily key strictly at 06:00 UTC+8 and resets only daily state across the boundary', () => {
    const beforeReset = serverTime('2026-04-08T05:59:59');
    const atReset = serverTime('2026-04-08T06:00:00');

    expect(petitServerDayKey(beforeReset)).toBe('2026-04-07');
    expect(petitServerDayKey(atReset)).toBe('2026-04-08');

    const beforeState = {
      ...createInitialTodoState(beforeReset),
      completedDailyIds: ['daily-crops'],
      completedWeeklyIds: ['weekly-gifts'],
      neighborProgress: {
        manna: { talked: true, gifted: true },
      },
    };

    const reconciled = reconcileTodoState(beforeState, atReset);
    expect(reconciled.dailyPeriodKey).toBe('2026-04-08');
    expect(reconciled.weeklyPeriodKey).toBe(beforeState.weeklyPeriodKey);
    expect(reconciled.completedDailyIds).toEqual([]);
    expect(reconciled.neighborProgress).toEqual({});
    expect(reconciled.completedWeeklyIds).toEqual(['weekly-gifts']);
  });

  it('switches weekly key at Monday 06:00 UTC+8 rather than Sunday 23:59 or Monday 05:59', () => {
    const sundayNight = serverTime('2026-04-12T23:59:59');
    const mondayBeforeReset = serverTime('2026-04-13T05:59:59');
    const mondayAtReset = serverTime('2026-04-13T06:00:00');

    expect(petitServerWeekKey(sundayNight)).toBe('2026-04-06');
    expect(petitServerWeekKey(mondayBeforeReset)).toBe('2026-04-06');
    expect(petitServerWeekKey(mondayAtReset)).toBe('2026-04-13');
    expect(serverTimeUntilWeeklyReset(mondayBeforeReset)).toBe(1000);

    const sundayState = {
      ...createInitialTodoState(sundayNight),
      completedDailyIds: ['daily-crops'],
      completedWeeklyIds: ['weekly-gifts'],
      neighborProgress: { yunguo: { talked: true, gifted: false } },
    };

    expect(reconcileTodoState(sundayState, mondayBeforeReset)).toBe(sundayState);

    const mondayState = reconcileTodoState(sundayState, mondayAtReset);
    expect(mondayState.weeklyPeriodKey).toBe('2026-04-13');
    expect(mondayState.dailyPeriodKey).toBe('2026-04-13');
    expect(mondayState.completedDailyIds).toEqual([]);
    expect(mondayState.completedWeeklyIds).toEqual([]);
    expect(mondayState.neighborProgress).toEqual({});
  });

  it('toggles settled neighbor state and filters neighbors across all/settled/owned/missing modes', () => {
    const store = useSettledNeighborsStore.getState();
    expect(store.toggleSettled('manna')).toBe(true);
    expect(store.toggleSettled('yunguo')).toBe(true);
    expect(useSettledNeighborsStore.getState().settledIds).toEqual(['manna', 'yunguo']);

    const met = new Set(['manna', 'yunguo', 'isaki']);
    const settled = new Set(useSettledNeighborsStore.getState().settledIds);

    expect(filterNeighbors('', 'settled', met, settled).map((n) => n.id)).toEqual(['manna', 'yunguo']);
    expect(filterNeighbors('云果', 'settled', met, settled).map((n) => n.id)).toEqual(['yunguo']);
    expect(filterNeighbors('', 'owned', met, settled).map((n) => n.id)).toEqual(['manna', 'isaki', 'yunguo']);
    expect(filterNeighbors('', 'missing', met, settled).some((n) => n.id === 'manna')).toBe(false);

    expect(useSettledNeighborsStore.getState().toggleSettled('manna')).toBe(false);
    expect(useSettledNeighborsStore.getState().settledIds).toEqual(['yunguo']);
  });

  it('isolates settled neighbors per account scope and ignores unknown neighbor ids', () => {
    expect(resolveSettledScope({ account_key: 'acc-alpha', uid: '1001' })).toBe('acc-alpha');
    expect(resolveSettledScope({ uid: '1002' })).toBe('1002');
    expect(resolveSettledScope(null)).toBe(DEFAULT_SETTLED_SCOPE);

    saveSettledNeighborIds('acc-alpha', ['manna', 'unknown-id', 'manna']);
    saveSettledNeighborIds('acc-beta', ['heyu']);

    expect(loadSettledNeighborIds('acc-alpha')).toEqual(['manna']);
    expect(loadSettledNeighborIds('acc-beta')).toEqual(['heyu']);

    useSettledNeighborsStore.getState().setScope('acc-alpha');
    expect(useSettledNeighborsStore.getState().settledIds).toEqual(['manna']);
    useSettledNeighborsStore.getState().setScope('acc-beta');
    expect(useSettledNeighborsStore.getState().settledIds).toEqual(['heyu']);
  });

  it('keeps other neighbors daily talk/gift checkmarks intact when adding or removing settled neighbors', () => {
    const now = serverTime('2026-04-06T10:00:00');
    const settledStore = useSettledNeighborsStore.getState();
    settledStore.setManySettled(['manna', 'yunguo'], true);

    const todoStore = useDailyTodoStore.getState();
    todoStore.toggleNeighborTalked('manna', now);
    todoStore.toggleNeighborGifted('manna', now);
    todoStore.toggleNeighborTalked('yunguo', now);

    // 新增已入住友邻 heyu，同时取消 yunguo 入住
    useSettledNeighborsStore.getState().setSettled('heyu', true);
    useSettledNeighborsStore.getState().setSettled('yunguo', false);

    const rows = buildSettledNeighborTodoRows(
      useSettledNeighborsStore.getState().settledIds,
      useDailyTodoStore.getState().neighborProgress,
    );

    expect(rows.map((r) => r.neighbor.id)).toEqual(['manna', 'heyu']);
    expect(rows[0]).toMatchObject({ talked: true, gifted: true, done: true });
    expect(rows[1]).toMatchObject({ talked: false, gifted: false, done: false });
  });

  it('loads legacy storage that only contains owned met neighbors without breaking or losing data', () => {
    localStorage.setItem('maapetit-neighbor-met-v1', JSON.stringify(['manna', 'medowlyn']));

    const validIds = new Set(neighborById.keys());
    const met = readKnownProgress('maapetit-neighbor-met-v1', validIds);
    const settled = loadSettledNeighborIds(DEFAULT_SETTLED_SCOPE);

    expect([...met]).toEqual(['manna', 'medowlyn']);
    expect(settled).toEqual([]);
    expect(localStorage.getItem(SETTLED_NEIGHBORS_STORAGE_KEY)).toBeNull();
    expect(JSON.parse(localStorage.getItem('maapetit-neighbor-met-v1') ?? '[]')).toEqual([
      'manna',
      'medowlyn',
    ]);
  });

  it('supports CRUD operations on custom daily and weekly todo items and persists across reloads', () => {
    const now = serverTime('2026-04-06T11:00:00');
    const created = useDailyTodoStore.getState().addTodoItem(
      { title: '收集漂流瓶', period: 'daily', notes: '海边巡逻' },
      now,
    );
    expect(created).not.toBeNull();

    const itemId = created!.id;
    useDailyTodoStore.getState().toggleTodoItem(itemId, now);
    expect(useDailyTodoStore.getState().completedDailyIds).toContain(itemId);

    useDailyTodoStore.getState().updateTodoItem(
      itemId,
      { title: '每周海滩巡检', period: 'weekly', notes: '更新备注' },
      now,
    );
    expect(useDailyTodoStore.getState().completedDailyIds).not.toContain(itemId);
    useDailyTodoStore.getState().toggleTodoItem(itemId, now);
    expect(useDailyTodoStore.getState().completedWeeklyIds).toContain(itemId);

    const reloaded = loadDailyTodoState(now, DAILY_TODO_STORAGE_KEY);
    expect(reloaded.items.find((item) => item.id === itemId)).toMatchObject({
      title: '每周海滩巡检',
      period: 'weekly',
      notes: '更新备注',
    });
    expect(reloaded.completedWeeklyIds).toContain(itemId);

    useDailyTodoStore.getState().deleteTodoItem(itemId, now);
    expect(useDailyTodoStore.getState().items.some((item) => item.id === itemId)).toBe(false);
    expect(useDailyTodoStore.getState().completedWeeklyIds).not.toContain(itemId);
  });
});
