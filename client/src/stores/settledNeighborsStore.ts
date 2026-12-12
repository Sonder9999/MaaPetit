import { create } from 'zustand';
import { neighborById } from '@/utils/handbookNeighbors';

export const SETTLED_NEIGHBORS_STORAGE_KEY = 'maapetit-neighbor-settled-v1';
export const DEFAULT_SETTLED_SCOPE = 'default';

const knownNeighborIds: ReadonlySet<string> = new Set(neighborById.keys());

interface PersistedSettledNeighborsV1 {
  version: 1;
  scopes: Record<string, string[]>;
}

export function resolveSettledScope(account?: { account_key?: string | null; uid?: string | null } | null): string {
  const key = account?.account_key?.trim() || account?.uid?.trim();
  return key || DEFAULT_SETTLED_SCOPE;
}

function sanitizeIds(raw: unknown, validIds: ReadonlySet<string> = knownNeighborIds): string[] {
  if (!Array.isArray(raw)) return [];
  const unique = new Set<string>();
  for (const entry of raw) {
    if (typeof entry === 'string' && validIds.has(entry)) {
      unique.add(entry);
    }
  }
  return [...unique];
}

function readStorageDocument(
  storageKey = SETTLED_NEIGHBORS_STORAGE_KEY,
  validIds: ReadonlySet<string> = knownNeighborIds,
): PersistedSettledNeighborsV1 {
  try {
    const raw = localStorage.getItem(storageKey);
    if (!raw) {
      return { version: 1, scopes: {} };
    }
    const parsed: unknown = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return {
        version: 1,
        scopes: { [DEFAULT_SETTLED_SCOPE]: sanitizeIds(parsed, validIds) },
      };
    }
    if (parsed && typeof parsed === 'object' && 'scopes' in parsed) {
      const scopesObj = (parsed as { scopes?: unknown }).scopes;
      if (scopesObj && typeof scopesObj === 'object' && !Array.isArray(scopesObj)) {
        const scopes: Record<string, string[]> = {};
        for (const [scope, ids] of Object.entries(scopesObj as Record<string, unknown>)) {
          const cleanScope = scope.trim();
          if (!cleanScope) continue;
          scopes[cleanScope] = sanitizeIds(ids, validIds);
        }
        return { version: 1, scopes };
      }
    }
  } catch {
    // 忽略损坏或不可用的本地存储，保持内存态可用。
  }
  return { version: 1, scopes: {} };
}

export function loadSettledNeighborIds(
  scopeKey = DEFAULT_SETTLED_SCOPE,
  validIds: ReadonlySet<string> = knownNeighborIds,
  storageKey = SETTLED_NEIGHBORS_STORAGE_KEY,
): string[] {
  const doc = readStorageDocument(storageKey, validIds);
  return doc.scopes[scopeKey] ?? [];
}

export function saveSettledNeighborIds(
  scopeKey: string,
  ids: readonly string[],
  validIds: ReadonlySet<string> = knownNeighborIds,
  storageKey = SETTLED_NEIGHBORS_STORAGE_KEY,
): boolean {
  try {
    const doc = readStorageDocument(storageKey, validIds);
    doc.scopes[scopeKey] = sanitizeIds(ids, validIds);
    localStorage.setItem(storageKey, JSON.stringify(doc));
    return true;
  } catch {
    return false;
  }
}

export interface SettledNeighborsState {
  scopeKey: string;
  settledIds: string[];
  saveFailed: boolean;
  setScope: (scopeKey: string) => void;
  toggleSettled: (neighborId: string) => boolean;
  setSettled: (neighborId: string, settled: boolean) => void;
  setManySettled: (neighborIds: readonly string[], settled: boolean) => void;
  reload: (scopeKey?: string) => void;
}

export const useSettledNeighborsStore = create<SettledNeighborsState>((set, get) => ({
  scopeKey: DEFAULT_SETTLED_SCOPE,
  settledIds: loadSettledNeighborIds(DEFAULT_SETTLED_SCOPE),
  saveFailed: false,

  setScope: (nextScope) => {
    const scopeKey = nextScope.trim() || DEFAULT_SETTLED_SCOPE;
    if (scopeKey === get().scopeKey) return;
    set({
      scopeKey,
      settledIds: loadSettledNeighborIds(scopeKey),
      saveFailed: false,
    });
  },

  toggleSettled: (neighborId) => {
    if (!knownNeighborIds.has(neighborId)) return false;
    const { scopeKey, settledIds } = get();
    const exists = settledIds.includes(neighborId);
    const next = exists
      ? settledIds.filter((id) => id !== neighborId)
      : [...settledIds, neighborId];
    const ok = saveSettledNeighborIds(scopeKey, next);
    set({ settledIds: next, saveFailed: !ok });
    return !exists;
  },

  setSettled: (neighborId, settled) => {
    if (!knownNeighborIds.has(neighborId)) return;
    const { scopeKey, settledIds } = get();
    const exists = settledIds.includes(neighborId);
    if (exists === settled) return;
    const next = settled
      ? [...settledIds, neighborId]
      : settledIds.filter((id) => id !== neighborId);
    const ok = saveSettledNeighborIds(scopeKey, next);
    set({ settledIds: next, saveFailed: !ok });
  },

  setManySettled: (neighborIds, settled) => {
    const { scopeKey, settledIds } = get();
    const nextSet = new Set(settledIds);
    for (const id of neighborIds) {
      if (!knownNeighborIds.has(id)) continue;
      if (settled) nextSet.add(id);
      else nextSet.delete(id);
    }
    const next = [...nextSet];
    const ok = saveSettledNeighborIds(scopeKey, next);
    set({ settledIds: next, saveFailed: !ok });
  },

  reload: (scopeKey) => {
    const targetScope = scopeKey?.trim() || get().scopeKey;
    set({
      scopeKey: targetScope,
      settledIds: loadSettledNeighborIds(targetScope),
      saveFailed: false,
    });
  },
}));
