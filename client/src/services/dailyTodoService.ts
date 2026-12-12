import { create } from 'zustand';
import { petitServerDayKey, petitServerWeekKey } from '@/stores/accountStateStore';
import { neighborById, neighbors, type Neighbor } from '@/utils/handbookNeighbors';

export const DAILY_TODO_STORAGE_KEY = 'maapetit-daily-todo-v1';

export type TodoPeriod = 'daily' | 'weekly';

export interface DailyTodoItem {
  id: string;
  title: string;
  period: TodoPeriod;
  notes: string;
  builtIn?: boolean;
}

export interface NeighborDailyProgress {
  talked: boolean;
  gifted: boolean;
  updatedAt?: string;
}

export interface DailyTodoState {
  version: 1;
  items: DailyTodoItem[];
  dailyPeriodKey: string;
  weeklyPeriodKey: string;
  completedDailyIds: string[];
  completedWeeklyIds: string[];
  neighborProgress: Record<string, NeighborDailyProgress>;
}

export interface SettledNeighborTodoRow {
  neighbor: Neighbor;
  talked: boolean;
  gifted: boolean;
  done: boolean;
}

const DEFAULT_TODO_ITEMS: readonly DailyTodoItem[] = [
  { id: 'daily-crops', title: '收菜与浇水', period: 'daily', notes: '', builtIn: true },
  { id: 'daily-flowers', title: '花田浇水与杂交检查', period: 'daily', notes: '', builtIn: true },
  { id: 'daily-cooking', title: '制作料理', period: 'daily', notes: '', builtIn: true },
  { id: 'daily-shop', title: '电视购物与商店巡检', period: 'daily', notes: '', builtIn: true },
  { id: 'daily-starsea', title: '星海探索与采集', period: 'daily', notes: '', builtIn: true },
  { id: 'weekly-gifts', title: '领取每周免费赠礼', period: 'weekly', notes: '', builtIn: true },
  { id: 'weekly-shop', title: '每周限购与兑换整理', period: 'weekly', notes: '', builtIn: true },
];

export function createDefaultTodoItems(): DailyTodoItem[] {
  return DEFAULT_TODO_ITEMS.map((item) => ({ ...item }));
}

export function createInitialTodoState(now = Date.now()): DailyTodoState {
  return {
    version: 1,
    items: createDefaultTodoItems(),
    dailyPeriodKey: petitServerDayKey(now),
    weeklyPeriodKey: petitServerWeekKey(now),
    completedDailyIds: [],
    completedWeeklyIds: [],
    neighborProgress: {},
  };
}

/**
 * 按星布谷地服务器时间（每日 06:00、每周一 06:00 UTC+8）校验并重置过期完成状态。
 * 每日重置会清空每日勾选与友邻每日互动进度，但保留每周待办完成状态。
 */
export function reconcileTodoState(state: DailyTodoState, now = Date.now()): DailyTodoState {
  const currentDayKey = petitServerDayKey(now);
  const currentWeekKey = petitServerWeekKey(now);
  const dailyChanged = state.dailyPeriodKey !== currentDayKey;
  const weeklyChanged = state.weeklyPeriodKey !== currentWeekKey;

  if (!dailyChanged && !weeklyChanged) {
    return state;
  }

  return {
    ...state,
    dailyPeriodKey: currentDayKey,
    weeklyPeriodKey: currentWeekKey,
    completedDailyIds: dailyChanged ? [] : state.completedDailyIds,
    neighborProgress: dailyChanged ? {} : state.neighborProgress,
    completedWeeklyIds: weeklyChanged ? [] : state.completedWeeklyIds,
  };
}

/**
 * 将已入住友邻列表与当日互动记录合并为展示行。
 * 增删某位已入住友邻时，只影响展示集合，不丢失其余友邻已记录的对话/送礼勾选状态。
 */
export function buildSettledNeighborTodoRows(
  settledIds: readonly string[],
  neighborProgress: Readonly<Record<string, NeighborDailyProgress>>,
): SettledNeighborTodoRow[] {
  const settledSet = new Set(settledIds);
  const ordered = neighbors.filter((neighbor) => settledSet.has(neighbor.id));
  return ordered.map((neighbor) => {
    const progress = neighborProgress[neighbor.id];
    const talked = Boolean(progress?.talked);
    const gifted = Boolean(progress?.gifted);
    return {
      neighbor,
      talked,
      gifted,
      done: talked && gifted,
    };
  });
}

function sanitizeTodoItems(raw: unknown): DailyTodoItem[] {
  if (!Array.isArray(raw)) return createDefaultTodoItems();
  const seen = new Set<string>();
  const result: DailyTodoItem[] = [];
  for (const entry of raw) {
    if (!entry || typeof entry !== 'object') continue;
    const candidate = entry as Partial<DailyTodoItem>;
    const title = typeof candidate.title === 'string' ? candidate.title.trim() : '';
    const id = typeof candidate.id === 'string' ? candidate.id.trim() : '';
    if (!title || !id || seen.has(id)) continue;
    seen.add(id);
    result.push({
      id,
      title,
      period: candidate.period === 'weekly' ? 'weekly' : 'daily',
      notes: typeof candidate.notes === 'string' ? candidate.notes.trim() : '',
      builtIn: Boolean(candidate.builtIn),
    });
  }
  return result;
}

function sanitizeStringList(raw: unknown, allowed?: ReadonlySet<string>): string[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<string>();
  for (const entry of raw) {
    if (typeof entry !== 'string') continue;
    if (allowed && !allowed.has(entry)) continue;
    seen.add(entry);
  }
  return [...seen];
}

function sanitizeNeighborProgress(raw: unknown): Record<string, NeighborDailyProgress> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {};
  const result: Record<string, NeighborDailyProgress> = {};
  for (const [id, entry] of Object.entries(raw as Record<string, unknown>)) {
    if (!neighborById.has(id) || !entry || typeof entry !== 'object') continue;
    const progress = entry as Partial<NeighborDailyProgress>;
    const talked = Boolean(progress.talked);
    const gifted = Boolean(progress.gifted);
    if (!talked && !gifted) continue;
    result[id] = {
      talked,
      gifted,
      updatedAt: typeof progress.updatedAt === 'string' ? progress.updatedAt : undefined,
    };
  }
  return result;
}

export function loadDailyTodoState(
  now = Date.now(),
  storageKey = DAILY_TODO_STORAGE_KEY,
): DailyTodoState {
  const fallback = createInitialTodoState(now);
  try {
    const raw = localStorage.getItem(storageKey);
    if (!raw) return fallback;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return fallback;
    }
    const doc = parsed as Partial<DailyTodoState>;
    const items = sanitizeTodoItems(doc.items);
    const itemIds = new Set(items.map((item) => item.id));
    const state: DailyTodoState = {
      version: 1,
      items,
      dailyPeriodKey:
        typeof doc.dailyPeriodKey === 'string' && doc.dailyPeriodKey.trim()
          ? doc.dailyPeriodKey.trim()
          : fallback.dailyPeriodKey,
      weeklyPeriodKey:
        typeof doc.weeklyPeriodKey === 'string' && doc.weeklyPeriodKey.trim()
          ? doc.weeklyPeriodKey.trim()
          : fallback.weeklyPeriodKey,
      completedDailyIds: sanitizeStringList(doc.completedDailyIds, itemIds),
      completedWeeklyIds: sanitizeStringList(doc.completedWeeklyIds, itemIds),
      neighborProgress: sanitizeNeighborProgress(doc.neighborProgress),
    };
    return reconcileTodoState(state, now);
  } catch {
    return fallback;
  }
}

export function saveDailyTodoState(
  state: DailyTodoState,
  storageKey = DAILY_TODO_STORAGE_KEY,
): boolean {
  try {
    localStorage.setItem(storageKey, JSON.stringify(state));
    return true;
  } catch {
    return false;
  }
}

function generateCustomTodoId(): string {
  return `custom-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}

export interface DailyTodoStoreState extends DailyTodoState {
  saveFailed: boolean;
  syncReset: (now?: number) => void;
  toggleTodoItem: (itemId: string, now?: number) => void;
  addTodoItem: (input: { title: string; period: TodoPeriod; notes?: string }, now?: number) => DailyTodoItem | null;
  updateTodoItem: (
    itemId: string,
    patch: { title: string; period: TodoPeriod; notes?: string },
    now?: number,
  ) => void;
  deleteTodoItem: (itemId: string, now?: number) => void;
  resetDefaultItems: (now?: number) => void;
  toggleNeighborTalked: (neighborId: string, now?: number) => void;
  toggleNeighborGifted: (neighborId: string, now?: number) => void;
  setAllSettledNeighborsDone: (neighborIds: readonly string[], done: boolean, now?: number) => void;
  reload: (now?: number) => void;
}

function extractData(state: DailyTodoState): DailyTodoState {
  return {
    version: 1,
    items: state.items,
    dailyPeriodKey: state.dailyPeriodKey,
    weeklyPeriodKey: state.weeklyPeriodKey,
    completedDailyIds: state.completedDailyIds,
    completedWeeklyIds: state.completedWeeklyIds,
    neighborProgress: state.neighborProgress,
  };
}

export const useDailyTodoStore = create<DailyTodoStoreState>((set, get) => {
  const commit = (next: DailyTodoState) => {
    const ok = saveDailyTodoState(next);
    set({ ...next, saveFailed: !ok });
  };

  return {
    ...loadDailyTodoState(),
    saveFailed: false,

    syncReset: (now = Date.now()) => {
      const current = extractData(get());
      const reconciled = reconcileTodoState(current, now);
      if (reconciled !== current) {
        commit(reconciled);
      }
    },

    toggleTodoItem: (itemId, now = Date.now()) => {
      const base = reconcileTodoState(extractData(get()), now);
      const item = base.items.find((entry) => entry.id === itemId);
      if (!item) return;

      if (item.period === 'weekly') {
        const done = base.completedWeeklyIds.includes(itemId);
        commit({
          ...base,
          completedWeeklyIds: done
            ? base.completedWeeklyIds.filter((id) => id !== itemId)
            : [...base.completedWeeklyIds, itemId],
        });
      } else {
        const done = base.completedDailyIds.includes(itemId);
        commit({
          ...base,
          completedDailyIds: done
            ? base.completedDailyIds.filter((id) => id !== itemId)
            : [...base.completedDailyIds, itemId],
        });
      }
    },

    addTodoItem: (input, now = Date.now()) => {
      const title = input.title.trim();
      if (!title) return null;
      const base = reconcileTodoState(extractData(get()), now);
      const item: DailyTodoItem = {
        id: generateCustomTodoId(),
        title,
        period: input.period,
        notes: (input.notes ?? '').trim(),
      };
      commit({
        ...base,
        items: [...base.items, item],
      });
      return item;
    },

    updateTodoItem: (itemId, patch, now = Date.now()) => {
      const title = patch.title.trim();
      if (!title) return;
      const base = reconcileTodoState(extractData(get()), now);
      const target = base.items.find((entry) => entry.id === itemId);
      if (!target) return;

      const periodChanged = target.period !== patch.period;
      const items = base.items.map((entry) =>
        entry.id === itemId
          ? {
              ...entry,
              title,
              period: patch.period,
              notes: (patch.notes ?? '').trim(),
            }
          : entry,
      );

      commit({
        ...base,
        items,
        completedDailyIds: periodChanged
          ? base.completedDailyIds.filter((id) => id !== itemId)
          : base.completedDailyIds,
        completedWeeklyIds: periodChanged
          ? base.completedWeeklyIds.filter((id) => id !== itemId)
          : base.completedWeeklyIds,
      });
    },

    deleteTodoItem: (itemId, now = Date.now()) => {
      const base = reconcileTodoState(extractData(get()), now);
      commit({
        ...base,
        items: base.items.filter((entry) => entry.id !== itemId),
        completedDailyIds: base.completedDailyIds.filter((id) => id !== itemId),
        completedWeeklyIds: base.completedWeeklyIds.filter((id) => id !== itemId),
      });
    },

    resetDefaultItems: (now = Date.now()) => {
      const base = reconcileTodoState(extractData(get()), now);
      const defaults = createDefaultTodoItems();
      const validIds = new Set(defaults.map((item) => item.id));
      commit({
        ...base,
        items: defaults,
        completedDailyIds: base.completedDailyIds.filter((id) => validIds.has(id)),
        completedWeeklyIds: base.completedWeeklyIds.filter((id) => validIds.has(id)),
      });
    },

    toggleNeighborTalked: (neighborId, now = Date.now()) => {
      if (!neighborById.has(neighborId)) return;
      const base = reconcileTodoState(extractData(get()), now);
      const prev = base.neighborProgress[neighborId];
      const nextTalked = !prev?.talked;
      const nextGifted = Boolean(prev?.gifted);
      const nextMap = { ...base.neighborProgress };
      if (!nextTalked && !nextGifted) {
        delete nextMap[neighborId];
      } else {
        nextMap[neighborId] = {
          talked: nextTalked,
          gifted: nextGifted,
          updatedAt: new Date(now).toISOString(),
        };
      }
      commit({ ...base, neighborProgress: nextMap });
    },

    toggleNeighborGifted: (neighborId, now = Date.now()) => {
      if (!neighborById.has(neighborId)) return;
      const base = reconcileTodoState(extractData(get()), now);
      const prev = base.neighborProgress[neighborId];
      const nextTalked = Boolean(prev?.talked);
      const nextGifted = !prev?.gifted;
      const nextMap = { ...base.neighborProgress };
      if (!nextTalked && !nextGifted) {
        delete nextMap[neighborId];
      } else {
        nextMap[neighborId] = {
          talked: nextTalked,
          gifted: nextGifted,
          updatedAt: new Date(now).toISOString(),
        };
      }
      commit({ ...base, neighborProgress: nextMap });
    },

    setAllSettledNeighborsDone: (neighborIds, done, now = Date.now()) => {
      const base = reconcileTodoState(extractData(get()), now);
      const nextMap = { ...base.neighborProgress };
      const timestamp = new Date(now).toISOString();
      for (const id of neighborIds) {
        if (!neighborById.has(id)) continue;
        if (done) {
          nextMap[id] = { talked: true, gifted: true, updatedAt: timestamp };
        } else {
          delete nextMap[id];
        }
      }
      commit({ ...base, neighborProgress: nextMap });
    },

    reload: (now = Date.now()) => {
      set({ ...loadDailyTodoState(now), saveFailed: false });
    },
  };
});
