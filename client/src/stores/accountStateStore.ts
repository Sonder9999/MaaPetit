import { create } from 'zustand';
import { invoke } from '@tauri-apps/api/core';
import { isTauri } from '@/utils/paths';
import { apiGet } from '@/utils/backendApi';
import i18n from '@/i18n';
import type { OptionValue } from '@/types/interface';

export interface CollectionKey { name: string; slot: string; color: string }
export interface WardrobeSnapshot {
  complete: boolean;
  updated_at: string;
  scanned_count: number;
  completed_parts: number;
  total_parts?: number;
  ambiguous_count: number;
  unconfirmed_count?: number;
  reason?: string | null;
  parts: Record<string, { name: string; scanned_count: number; ambiguous_count: number; complete: boolean }>;
}
export interface BlessingSnapshot {
  catalog_version: string | number;
  record?: { updated_at?: string; source?: string };
  scan?: { identity_complete?: boolean; reason?: string; workflow?: string };
  items?: (CollectionKey & { level: number; rarity: number; count: number })[];
  locks?: { complete?: boolean; groups?: (CollectionKey & { level: number; locked_count: number })[] };
  pursuit?: {
    existing_colors_checked?: boolean;
    protection_valid?: boolean;
    pending_operation?: unknown;
    parts?: { name: string; slot: string; locked_colors: string[]; missing_colors: string[] }[];
    resources?: {
      bling?: number | null; particles?: number | null; capacity?: [number, number] | null;
      duplicates?: number; embryos?: number; spare_embryos?: number; bling_per_run?: number | null;
    } | null;
  };
  protection?: { complete?: boolean; keepers?: CollectionKey[] };
}
export interface AccountView {
  wardrobe?: { inventory?: WardrobeSnapshot; last_scan?: WardrobeSnapshot };
  account_key?: string | null;
  uid?: string | null;
  observations?: {
    eureka_rolls?: { total: number; colors: Record<string, number> };
    anonymous_statistics?: { reporter?: string };
    collection_history?: Record<string, { owned: number }>;
    giant_meteor?: {
      game_day: string;
      outcome: 'found' | 'not_found' | 'unconfirmed';
      checked_at: string;
    };
  };
  tasks: Record<string, {
    period: string;
    items: Record<string, { outcome: string; confirmed_at: string; summary?: string }>;
    stars?: number; total?: number; observed_at?: string;
    awards?: { claimed_stars: number; confirmed_at: string };
  }>;
  blessing: BlessingSnapshot | null;
  catalog: {
    version: string | number;
    sets: { name: string; rarity: number; source: string; colors: string[]; collection_target?: boolean }[];
    probability?: { iridescent: number; samples: number; successes: number; scenarios: number[] };
  };
  rotation: {
    anchor: string; reset_hour: number; target_score: number;
    tasks: Record<string, { label: string; score?: number; adapted: boolean }>;
    cycles: { label: string; tasks: string[] }[];
  } | null;
}

const requiredItems: Record<string, string[]> = {
  weekly_free_gifts: ['虹迹赠礼', '芳馨赠礼', '星实置业之礼'],
  monthly_crystal_exchange: ['启示水晶', '共鸣水晶'],
  crown: ['challenge'],
};
const PETIT_SERVER_OFFSET_MS = 8 * 60 * 60 * 1000;
const HOUR_MS = 60 * 60 * 1000;
export const PETIT_DAILY_RESET_HOUR = 6;
export const PETIT_CROP_PRICE_HOURS = [12, 20] as const;

export function gameDay(now = Date.now()): Date {
  // 《星布谷地》 daily server reset is 06:00 local server time (UTC+8).
  return new Date(now + PETIT_SERVER_OFFSET_MS - PETIT_DAILY_RESET_HOUR * HOUR_MS);
}

export function petitServerDayKey(now = Date.now()): string {
  return gameDay(now).toISOString().slice(0, 10);
}

/** 《星布谷地》每周重置为周一 06:00（UTC+8），返回当周周一的 YYYY-MM-DD。 */
export function petitServerWeekKey(now = Date.now()): string {
  const day = gameDay(now);
  day.setUTCDate(day.getUTCDate() - ((day.getUTCDay() + 6) % 7));
  return day.toISOString().slice(0, 10);
}

/** 用 UTC 方法操作已平移到游戏服务器时区的时钟。 */
function serverTimeUntilHour(now: number, hour: number): number {
  const serverNow = now + PETIT_SERVER_OFFSET_MS;
  const next = new Date(serverNow);
  next.setUTCHours(hour, 0, 0, 0);
  if (next.getTime() <= serverNow) next.setUTCDate(next.getUTCDate() + 1);
  return next.getTime() - serverNow;
}

/** 计算距下一个服务器周一 06:00（UTC+8）的毫秒数。 */
export function serverTimeUntilWeeklyReset(now = Date.now()): number {
  const serverNow = now + PETIT_SERVER_OFFSET_MS;
  const next = new Date(serverNow);
  next.setUTCHours(PETIT_DAILY_RESET_HOUR, 0, 0, 0);
  const daysSinceMonday = (next.getUTCDay() + 6) % 7;
  let daysUntilMonday = (7 - daysSinceMonday) % 7;
  if (daysUntilMonday === 0 && next.getTime() <= serverNow) {
    daysUntilMonday = 7;
  }
  next.setUTCDate(next.getUTCDate() + daysUntilMonday);
  return next.getTime() - serverNow;
}

export function formatCountdownMs(ms: number): string {
  const totalMinutes = Math.max(0, Math.ceil(ms / 60000));
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  return hours > 0
    ? i18n.t('quickAssist.countdownHM', { hours, minutes: String(minutes).padStart(2, '0') })
    : i18n.t('quickAssist.countdownM', { minutes });
}

export function nextDailyResetCountdown(now = Date.now()): string {
  return formatCountdownMs(serverTimeUntilHour(now, PETIT_DAILY_RESET_HOUR));
}

export function nextWeeklyResetCountdown(now = Date.now()): string {
  const ms = serverTimeUntilWeeklyReset(now);
  const totalHours = Math.floor(Math.max(0, ms) / HOUR_MS);
  if (totalHours >= 24) {
    const days = Math.floor(totalHours / 24);
    const hours = totalHours % 24;
    return i18n.t('dailyTodo.countdownDH', { days, hours });
  }
  return formatCountdownMs(ms);
}

export function cropMarketWindowInfo(now = Date.now()): { label: string; nextLabel: string; countdown: string } {
  const hour = new Date(now + PETIT_SERVER_OFFSET_MS).getUTCHours();
  const [midday, evening] = PETIT_CROP_PRICE_HOURS;
  if (hour >= evening || hour < PETIT_DAILY_RESET_HOUR) {
    return {
      label: i18n.t('quickAssist.marketEvening'),
      nextLabel: i18n.t('quickAssist.marketNextMorning'),
      countdown: nextDailyResetCountdown(now),
    };
  }
  if (hour >= midday) {
    return {
      label: i18n.t('quickAssist.marketMidday'),
      nextLabel: i18n.t('quickAssist.marketNextEvening'),
      countdown: formatCountdownMs(serverTimeUntilHour(now, evening)),
    };
  }
  return {
    label: i18n.t('quickAssist.marketMorning'),
    nextLabel: i18n.t('quickAssist.marketNextMidday'),
    countdown: formatCountdownMs(serverTimeUntilHour(now, midday)),
  };
}

export function petitDailyProgress(
  data: AccountView | null,
  now = Date.now(),
): Record<string, { outcome: string; confirmed_at: string; summary?: string }> {
  const record = data?.tasks?.petit_daily;
  if (!record || record.period !== petitServerDayKey(now) || !record.items) {
    return {};
  }
  return record.items;
}
export function periodKey(task: string, now = Date.now()): string {
  if (task === 'weekly_free_gifts') {
    return petitServerWeekKey(now);
  }
  const day = gameDay(now);
  const month = day.toISOString().slice(0, 7);
  return task === 'crown' ? `${month}-${day.getUTCDate() < 16 ? '01' : '16'}` : month;
}
export function crownTargetStars(values: Record<string, OptionValue>): number {
  const option = values.CrownTargetStars;
  const raw = option?.type === 'input' ? option.values.stars : undefined;
  return raw && /^(?:[1-9]|1[0-9]|2[0-4])$/.test(raw) ? Number(raw) : 12;
}
export function crownProgress(data: AccountView | null): { stars: number; total: number } | null {
  const record = data?.tasks?.crown;
  if (record?.period !== periodKey('crown') || typeof record.stars !== 'number' ||
      !Number.isInteger(record.stars) || record.total !== 24 ||
      record.stars < 0 || record.stars > record.total ||
      !record.observed_at || !Number.isFinite(Date.parse(record.observed_at))) return null;
  return { stars: record.stars, total: record.total };
}
export function crownAwardsClaimed(data: AccountView | null): boolean {
  const progress = crownProgress(data);
  const awards = data?.tasks?.crown?.awards;
  return Boolean(progress && awards && Number.isInteger(awards.claimed_stars) &&
    awards.claimed_stars >= progress.stars && awards.claimed_stars <= progress.total &&
    Number.isFinite(Date.parse(awards.confirmed_at)));
}
export function periodCompleted(data: AccountView | null, task: string, targetStars = 12): boolean {
  if (task === 'crown') {
    const progress = crownProgress(data);
    return progress !== null && progress.stars >= targetStars && crownAwardsClaimed(data);
  }
  const required = requiredItems[task];
  const record = data?.tasks?.[task];
  const outcomes: Record<string, string[]> = {
    weekly_free_gifts: ["claimed", "sold_out"],
    monthly_crystal_exchange: ["exchanged", "already_exchanged", "sold_out"],
  };
  return Boolean(required && record?.period === periodKey(task) && required.every((key) =>
    record.items?.[key] && outcomes[task].includes(record.items[key].outcome) &&
    Number.isFinite(Date.parse(record.items[key].confirmed_at))));
}
export function periodTaskLabel(task: string, completed: boolean, selected: boolean): string | null {
  if (!requiredItems[task]) return null;
  const period = task === 'crown' ? '本期' : task === 'weekly_free_gifts' ? '本周' : '本月';
  return completed ? `${period}已完成` : selected ? `${period}将运行` : `${period}未勾选`;
}

let pending: Promise<AccountView> | null = null;
export const useAccountStateStore = create<{
  data: AccountView | null; error: string | null; loading: boolean;
  refresh: () => Promise<AccountView>;
}>((set) => ({
  data: null, error: null, loading: false,
  refresh: () => {
    if (pending) return pending;
    set({ loading: true });
    pending = (isTauri() ? invoke<AccountView>('get_account_state') : apiGet<AccountView>('/account-state'))
      .then((data) => { set({ data, error: null }); return data; })
      .catch((error: unknown) => { set({ error: String(error), data: null }); throw error; })
      .finally(() => { pending = null; set({ loading: false }); });
    return pending;
  },
}));
