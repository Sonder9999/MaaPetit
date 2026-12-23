import { useEffect, useRef } from 'react';
import { useAppStore } from '@/stores/appStore';
import { invoke } from '@tauri-apps/api/core';
import i18n, { uiLanguage } from '@/i18n';
import { isTauri } from '@/utils/windowUtils';
import type { AppBindings } from './useAppBindings';

export function useMinimapSync(bindings: AppBindings) {
  const { language } = bindings;
  // 同步悬浮小地图几何/外观/autoShow/语言到 Rust 权威态（解决独立 WebView2 存储隔离与重启几何丢失）
  const minimapSettings = useAppStore((state) => state.minimapSettings);
  const resolvedMinimapLang = uiLanguage(i18n.resolvedLanguage || i18n.language || language);
  const minimapLangSyncedRef = useRef<string | undefined>(undefined);
  const minimapFromChildRef = useRef(false);
  useEffect(() => {
    if (!isTauri()) return;
    const langChanged = minimapLangSyncedRef.current !== resolvedMinimapLang;
    minimapLangSyncedRef.current = resolvedMinimapLang;
    const broadcast = !minimapFromChildRef.current || langChanged;
    minimapFromChildRef.current = false;
    void invoke('sync_minimap_settings', {
      settings: {
        autoShow: Boolean(minimapSettings.autoShow),
        x: minimapSettings.x ?? null,
        y: minimapSettings.y ?? null,
        width: minimapSettings.width,
        height: minimapSettings.height,
        opacity: minimapSettings.opacity,
        viewMode: minimapSettings.viewMode,
        zoom: minimapSettings.zoom,
        language: resolvedMinimapLang,
        windowMode: minimapSettings.windowMode ?? 'overlay',
        allowCapture: minimapSettings.allowCapture ?? false,
        baseLayer: minimapSettings.baseLayer ?? 'fused',
        autoZoomFollow: minimapSettings.autoZoomFollow ?? true,
      },
      broadcast,
    }).catch(() => {});
  }, [
    minimapSettings.autoShow,
    minimapSettings.x,
    minimapSettings.y,
    minimapSettings.width,
    minimapSettings.height,
    minimapSettings.opacity,
    minimapSettings.viewMode,
    minimapSettings.zoom,
    minimapSettings.windowMode,
    minimapSettings.allowCapture,
    minimapSettings.baseLayer,
    minimapSettings.autoZoomFollow,
    resolvedMinimapLang,
  ]);

  useEffect(() => {
    if (!isTauri()) return;
    let alive = true;
    let unlistenPrefs: (() => void) | null = null;
    let unlistenNav: (() => void) | null = null;
    void import('@tauri-apps/api/event').then(async ({ listen }) => {
      const fn = await listen<Record<string, unknown>>('minimap:prefs-changed', (event) => {
        if (!alive || !event.payload || typeof event.payload !== 'object') return;
        const cur = useAppStore.getState().minimapSettings;
        const diff: Record<string, unknown> = {};
        for (const key of ['x', 'y', 'width', 'height', 'opacity', 'viewMode', 'zoom', 'windowMode', 'allowCapture', 'baseLayer', 'autoZoomFollow'] as const) {
          const val = event.payload[key];
          if (val === undefined) continue;
          if (cur[key] !== val) diff[key] = val;
        }
        if (Object.keys(diff).length > 0) {
          minimapFromChildRef.current = true;
          useAppStore.getState().updateMinimapSettings(diff);
        }
      });
      if (alive) unlistenPrefs = fn;
      else fn();

      const fnNav = await listen<Record<string, unknown>>('minimap:navigate-requested', () => {
        if (!alive) return;
        void import('@/services/minimapNavService').then(({ startMinimapNavigation }) => {
          void startMinimapNavigation();
        });
      });
      if (alive) unlistenNav = fnNav;
      else fnNav();
    });
    return () => {
      alive = false;
      if (unlistenPrefs) unlistenPrefs();
      if (unlistenNav) unlistenNav();
    };
  }, []);
}
