/** 「扫描背包」：读游戏背包里的家具和服饰，把件数存进当前账号的背包，家具图鉴和服饰图鉴里显示 */
import { create } from 'zustand';
import { invoke } from '@tauri-apps/api/core';
import i18n from '@/i18n';
import { loadLivingCatalogs } from '@/utils/albumProgress';
import { apiGet } from '@/utils/backendApi';
import { BAG_SECTIONS, bagShelves, countBag, type BagResults, type BagShelves } from '@/utils/bagLiving';
import type { LivingCatalogId } from '@/utils/livingCatalog';
import { loggers } from '@/utils/logger';
import { isTauri } from '@/utils/paths';
import { randomUUID } from '@/utils/randomUUID';
import {
  ALL_BAG_TABS,
  fetchBackpack,
  saveBackpackScan,
  type BackpackView,
  type BagTabId,
  type FullBagResults,
} from './backpackService';
import { watchJournal } from './hostClient';

const INSTANCE_ID = 'maapetit-bag-scan';

interface BagReport {
  status?: 'running' | 'succeeded' | 'failed' | 'stopped';
  lines?: unknown;
  /** 扫描的是哪个账号的背包，扫描开始时就定下 */
  account?: string | null;
  results?: (BagResults & FullBagResults) | null;
}

interface BagState {
  busy: boolean;
  stopping: boolean;
  sections: LivingCatalogId[];
  tabs: BagTabId[];
  lines: string[];
  shelves: BagShelves;
  fullResults: FullBagResults;
  /** 存过的件数读不出来 */
  loadFailed: boolean;
}

export const useBag = create<BagState>(() => ({
  busy: false,
  stopping: false,
  sections: ['furniture'],
  tabs: ['furniture'],
  lines: [],
  shelves: {},
  fullResults: {},
  loadFailed: false,
}));

let cancellation: AbortController | null = null;
let unwatch: (() => void) | null = null;
/** 读和存按发出的先后编号，只用最后发出的那次的结果 */
let requests = 0;

function show(request: number, { sections }: BackpackView): void {
  if (request === requests) useBag.setState({ shelves: bagShelves(sections), loadFailed: false });
}

/** 读出当前账号存过的件数；之后别处存了新的会自动重读 */
export async function loadBagShelves(): Promise<void> {
  unwatch ??= watchJournal('cuisine-record-changed', () => void loadBagShelves());
  const request = ++requests;
  try {
    show(request, await fetchBackpack());
  } catch (error) {
    loggers.app.warn('读取背包记录失败:', error);
    if (request === requests) useBag.setState({ loadFailed: true });
  }
}

function notifyToast(kind: 'success' | 'error', message: string): void {
  void import('sonner').then(({ toast }) => toast[kind](message));
}

const linesOf = (report: BagReport | null): string[] =>
  Array.isArray(report?.lines) ? report.lines.filter((line): line is string => typeof line === 'string') : [];

function readBagReport(session: string): Promise<BagReport | null> {
  return isTauri()
    ? invoke<BagReport | null>('read_bag_scan', { session })
    : apiGet<BagReport | null>(`/bag-scan?session=${encodeURIComponent(session)}`);
}

/** 打开窗口时只选当前页面的那一类 */
export function presetBagSection(section: LivingCatalogId): void {
  if (!cancellation) useBag.setState({ sections: [section], tabs: [section] });
}

export function toggleBagSection(section: LivingCatalogId): void {
  const { sections } = useBag.getState();
  if (cancellation || (sections.includes(section) && sections.length === 1)) return;
  const next = BAG_SECTIONS.filter((key) => (key === section ? !sections.includes(key) : sections.includes(key)));
  useBag.setState({ sections: next, tabs: next });
}

/** 选择全 6 页背包扫描的目标页签 */
export function presetBagTabs(tabs: readonly BagTabId[]): void {
  if (cancellation || tabs.length === 0) return;
  const ordered = ALL_BAG_TABS.filter((key) => tabs.includes(key));
  if (ordered.length === 0) return;
  const living = ordered.filter((key): key is LivingCatalogId => (BAG_SECTIONS as readonly string[]).includes(key));
  useBag.setState({ tabs: ordered, sections: living.length ? living : useBag.getState().sections });
}

export function toggleBagTab(tab: BagTabId): void {
  const { tabs } = useBag.getState();
  if (cancellation || (tabs.includes(tab) && tabs.length === 1)) return;
  const ordered = ALL_BAG_TABS.filter((key) => (key === tab ? !tabs.includes(key) : tabs.includes(key)));
  const living = ordered.filter((key): key is LivingCatalogId => (BAG_SECTIONS as readonly string[]).includes(key));
  useBag.setState({ tabs: ordered, sections: living.length ? living : useBag.getState().sections });
}

export function stopBagScan(): void {
  if (!cancellation) return;
  useBag.setState({ stopping: true });
  cancellation.abort();
}

/** 加一行进度；和上一行相同时不重复 */
function addLine(line: string): void {
  useBag.setState(({ lines }) => ({ lines: lines[lines.length - 1] === line ? lines : [...lines, line] }));
}

/** 把报告里读完的几类存进扫描时登录的账号；一类也没有时什么都不做 */
async function keepResults(report: BagReport | null): Promise<void> {
  if (!report?.results || !Object.keys(report.results).length) return;
  useBag.setState({ fullResults: report.results });
  const hasLiving = BAG_SECTIONS.some((key) => report.results?.[key] !== undefined);
  if (!hasLiving) return;
  await loadLivingCatalogs(BAG_SECTIONS);
  const scans = countBag(report.results);
  if (!scans || !report.account) throw new Error(i18n.t('bag.invalid'));
  try {
    const request = ++requests;
    const view = await saveBackpackScan(report.account, scans);
    if (view.active_key === null || view.active_key === view.selected_key) show(request, view);
    else {
      // 扫描后换了账号：页面显示的是现在的账号，不能换成刚存下的这份
      addLine(i18n.t('bag.otherAccount'));
      void loadBagShelves();
    }
  } catch (error) {
    loggers.app.warn('保存背包记录失败:', error);
    throw new Error(i18n.t('bag.saveFailed'));
  }
}

export async function startBagScan(): Promise<void> {
  if (cancellation) return;
  const { tabs, sections } = useBag.getState();
  const targetTabs = tabs.length ? tabs : sections;
  const session = randomUUID().replace(/-/g, '');
  const controller = new AbortController();
  cancellation = controller;
  const { signal } = controller;
  if (typeof document !== 'undefined') document.addEventListener('mxu-stop-tasks', stopBagScan);
  useBag.setState({ busy: true, stopping: false, lines: [i18n.t('bag.connecting')] });

  let reading = false;
  let finished = false;
  const poll = async () => {
    if (reading || finished || signal.aborted) return;
    reading = true;
    try {
      const lines = linesOf(await readBagReport(session));
      if (lines.length && !finished && !signal.aborted) useBag.setState({ lines });
    } catch {
      /* 下一次轮询或结束时再读 */
    } finally {
      reading = false;
    }
  };

  try {
    const { runWorkbenchTask } = await import('./workbenchTask');
    await runWorkbenchTask({
      instanceId: INSTANCE_ID,
      taskName: 'bag_scan',
      label: i18n.t('bag.task'),
      entry: 'MaaPetit_BagScanNext',
      params: { session, tabs: targetTabs },
      signal,
      allowWeb: true,
      pollIntervalMs: 750,
      poll,
      failureDetail: async () => {
        finished = true;
        const report = await readBagReport(session).catch(() => null);
        const lines = linesOf(report);
        if (lines.length) useBag.setState({ lines });
        // 后一类失败时，前一类已经整页读完，照样存下
        if (!signal.aborted) await keepResults(report);
        return (report?.status === 'failed' && lines[lines.length - 1]) || i18n.t('bag.failed');
      },
      onSuccess: async () => {
        finished = true;
        const report = await readBagReport(session);
        if (signal.aborted) throw new Error(i18n.t('bag.stopped'));
        const lines = linesOf(report);
        if (lines.length) useBag.setState({ lines });
        // 一类也没有读到时没有东西可存，不能说成已保存
        if (report?.status !== 'succeeded' || !Object.keys(report.results ?? {}).length) throw new Error(i18n.t('bag.failed'));
        await keepResults(report);
        const message = i18n.t('bag.saved');
        addLine(message);
        notifyToast('success', message);
      },
      onError: (message, aborted) => {
        finished = true;
        addLine(aborted ? i18n.t('bag.stopped') : message);
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    addLine(message);
    notifyToast('error', message);
  } finally {
    finished = true;
    if (typeof document !== 'undefined') document.removeEventListener('mxu-stop-tasks', stopBagScan);
    cancellation = null;
    useBag.setState({ busy: false, stopping: false });
  }
}
