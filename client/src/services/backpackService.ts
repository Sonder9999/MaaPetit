/**
 * 按账号的背包：「扫描背包」数出来的家具和服饰。
 *
 * 存储在应用数据目录 `config/backpack/CN/<uid>.json`，还没有识别到游戏账号时用 `config/backpack/default.json`，
 * 桌面端和局域网 Web 读写同一份。同一个文件里的食材库存通过 `cuisineRecordService` 读写。
 */
import type { LivingCatalogId } from '@/utils/livingCatalog';
import { command, query } from './hostClient';

/** 图鉴 id → 件数；null 是在背包里但没看清数量 */
export type BackpackItems = Record<string, number | null>;

/** 背包全部 6 个分类页签 */
export type BagTabId =
  | 'furniture'
  | 'clothing'
  | 'consumables'
  | 'planting'
  | 'creatures'
  | 'other';

export const ALL_BAG_TABS: readonly BagTabId[] = [
  'furniture',
  'clothing',
  'consumables',
  'planting',
  'creatures',
  'other',
];

/** 5 档品质（1=白、2=绿青、3=紫、4=金、5=幻彩） */
export type ItemQualityTier = 1 | 2 | 3 | 4 | 5;

/** 生物星级（0=无星、1~3=一至三星、4=三星闪光） */
export type CreatureStarRating = 0 | 1 | 2 | 3 | 4;

/** 扫描报告中的单格物品条目 */
export interface BagScannedItem {
  name: string;
  count: number | null;
  quality?: ItemQualityTier | null;
  star?: CreatureStarRating;
}

/** 扫描报告中的单个分类页签结果 */
export interface BagTabScanResult {
  cells: number;
  unknown: number;
  items: BagScannedItem[];
}

/** 全 6 页背包扫描原始结果 */
export type FullBagResults = Partial<Record<BagTabId, BagTabScanResult>>;

/** 一类物品的一次扫描 */
export interface BackpackScan {
  items: BackpackItems;
  /** 没认准的格数 */
  unknown: number;
}
export type BackpackScans = Partial<Record<LivingCatalogId, BackpackScan>>;

export interface BackpackSection extends BackpackScan {
  source: 'scan';
  updated_at: string;
  /** 这次没看到、因为有格子没认准而沿用的旧件数；没有这个字段表示没有 */
  carried?: BackpackItems;
  /** carried 里最早的件数是什么时候读到的 */
  carried_at?: string;
}
export type BackpackSections = Partial<Record<LivingCatalogId, BackpackSection>>;

export interface BackpackView {
  selected_key: string;
  active_key: string | null;
  sections: BackpackSections;
}

/** 当前游戏账号的背包 */
export function fetchBackpack(): Promise<BackpackView> {
  return query<BackpackView>('get_backpack', '/backpack');
}

/** 存下扫到的几类，另外的保持不变。`accountKey` 是扫描时登录的账号，不是现在客户端打开的账号 */
export function saveBackpackScan(accountKey: string, sections: BackpackScans): Promise<BackpackView> {
  return command<BackpackView>('save_backpack_scan', '/backpack/scan', { accountKey, sections });
}
