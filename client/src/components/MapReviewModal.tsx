/** Temporary local PR Review panel (dev/review-release only; excluded from upstream PRs). */
import { useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { FlaskConical, X, Loader2, Map as MapIcon, Compass, Database, Layers, ScanLine } from 'lucide-react';
import clsx from 'clsx';
import { isTauri } from '@/utils/paths';
import { Tooltip } from './ui/Tooltip';

interface ReviewProbeResult {
  ok: boolean;
  mode: string;
  summary: string;
  metrics: Record<string, unknown>;
  imageDataUrl?: string;
  secondaryImageDataUrl?: string;
  outputPath?: string;
}

const PROBE_ACTIONS = [
  { id: 'map_scan', label: 'PR1 地图扫描', desc: 'Sobel 梯度特征与扫图质量检查', icon: ScanLine },
  { id: 'map_localization', label: 'PR2 M图定位', desc: '海岸/码头固定地标锚点检验', icon: Compass },
  { id: 'cache_read', label: 'PR3 缓存读取', desc: '208x192 扩建岛屿 + UBLK 地形预览', icon: Database },
  { id: 'cache_scan_fusion', label: 'PR3 缓存x扫图融合', desc: '双模式世界配准与双视图叠图', icon: Layers },
] as const;

export function MapReviewToolbarButton() {
  const [open, setOpen] = useState(false);
  const [busyMode, setBusyMode] = useState<string | null>(null);
  const [result, setResult] = useState<ReviewProbeResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [minimapStatus, setMinimapStatus] = useState<string | null>(null);

  if (!isTauri()) return null;

  const runProbe = async (mode: string) => {
    setBusyMode(mode);
    setError(null);
    try {
      const res = await invoke<ReviewProbeResult>('run_map_review_probe', { mode });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMode(null);
    }
  };

  const toggleMinimapReview = async () => {
    setError(null);
    try {
      const visible = await invoke<boolean>('get_minimap_visible').catch(() => false);
      if (visible) {
        await invoke('close_minimap_window');
        setMinimapStatus('已关闭小地图悬浮窗');
      } else {
        await invoke('open_minimap_window', { x: null, y: null, width: 320, height: 320, editMode: false });
        setMinimapStatus('已打开三层小地图悬浮窗（PR4）');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <>
      <Tooltip content="PR Review 面板（仅本地验收，不入 PR）">
        <button
          type="button"
          onClick={() => setOpen(true)}
          aria-label="PR Review 面板"
          className={clsx(
            'size-8 max-w-full rounded-md inline-flex items-center justify-center transition-colors focus-visible:outline-2 focus-visible:outline-accent',
            open
              ? 'text-accent bg-[var(--mp-accent-soft)]'
              : 'text-text-secondary hover:bg-bg-hover hover:text-text-primary',
          )}
        >
          <FlaskConical className="size-[17px]" aria-hidden="true" />
        </button>
      </Tooltip>

      {open && (
        <div
          className="fixed inset-0 z-[90] flex items-center justify-center bg-black/55 p-4"
          onClick={() => setOpen(false)}
        >
          <div
            className="w-full max-w-4xl max-h-[88vh] flex flex-col rounded-xl border border-border-default bg-bg-surface text-text-primary shadow-2xl overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-4 py-3 border-b border-border-default bg-bg-chrome">
              <div className="flex items-center gap-2">
                <FlaskConical className="size-4 text-accent" />
                <span className="font-semibold text-sm">MaaPetit 地图模块 PR Review 面板</span>
                <span className="px-2 py-0.5 text-[11px] rounded-full bg-amber-500/15 text-amber-500 font-medium">
                  仅本地验收 · 合并 PR 时不含此面板
                </span>
              </div>
              <button
                type="button"
                onClick={() => setOpen(false)}
                className="p-1 rounded-md text-text-muted hover:text-text-primary hover:bg-bg-hover"
                aria-label="关闭"
              >
                <X className="size-4" />
              </button>
            </div>

            <div className="p-4 flex flex-wrap gap-2 border-b border-border-default">
              {PROBE_ACTIONS.map((item) => {
                const Icon = item.icon;
                const loading = busyMode === item.id;
                const active = result?.mode === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    disabled={busyMode !== null}
                    onClick={() => void runProbe(item.id)}
                    title={item.desc}
                    className={clsx(
                      'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors',
                      active
                        ? 'border-accent bg-[var(--mp-accent-soft)] text-accent'
                        : 'border-border-default bg-bg-elevated hover:bg-bg-hover text-text-primary',
                      busyMode !== null && 'opacity-60 cursor-wait',
                    )}
                  >
                    {loading ? <Loader2 className="size-3.5 animate-spin" /> : <Icon className="size-3.5" />}
                    <span>{item.label}</span>
                  </button>
                );
              })}
              <button
                type="button"
                onClick={() => void toggleMinimapReview()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-border-default bg-bg-elevated hover:bg-bg-hover text-text-primary"
              >
                <MapIcon className="size-3.5" />
                <span>PR4 切换小地图悬浮窗</span>
              </button>
            </div>

            <div className="p-4 overflow-y-auto flex-1 space-y-3 text-xs">
              {minimapStatus && (
                <div className="px-3 py-2 rounded-lg bg-bg-elevated border border-border-default text-text-secondary">
                  {minimapStatus}
                </div>
              )}
              {error && (
                <div className="px-3 py-2 rounded-lg bg-red-500/10 border border-red-500/30 text-red-400">
                  {error}
                </div>
              )}
              {!result && !error && (
                <div className="py-10 text-center text-text-muted">
                  点击上方任意 Review 按钮，将直接调用本机只读游戏缓存与最新扫图产出可视化结果与指标，供逐项验收。
                </div>
              )}
              {result && (
                <>
                  <div
                    className={clsx(
                      'px-3 py-2 rounded-lg border font-medium',
                      result.ok
                        ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400'
                        : 'bg-red-500/10 border-red-500/30 text-red-400',
                    )}
                  >
                    {result.summary}
                  </div>

                  {result.outputPath && (
                    <div className="text-[11px] text-text-muted break-all">
                      导出文件：{result.outputPath}
                    </div>
                  )}

                  {(result.imageDataUrl || result.secondaryImageDataUrl) && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      {result.imageDataUrl && (
                        <div className="rounded-lg border border-border-default bg-black/20 p-2">
                          <div className="text-[11px] text-text-muted mb-1">主视图预览</div>
                          <img
                            src={result.imageDataUrl}
                            alt="Review primary preview"
                            className="w-full max-h-[360px] object-contain rounded"
                          />
                        </div>
                      )}
                      {result.secondaryImageDataUrl && (
                        <div className="rounded-lg border border-border-default bg-black/20 p-2">
                          <div className="text-[11px] text-text-muted mb-1">对比视图（梯度 / 缓存底图）</div>
                          <img
                            src={result.secondaryImageDataUrl}
                            alt="Review secondary preview"
                            className="w-full max-h-[360px] object-contain rounded"
                          />
                        </div>
                      )}
                    </div>
                  )}

                  <details open className="rounded-lg border border-border-default bg-bg-elevated p-3">
                    <summary className="cursor-pointer font-medium text-text-secondary">
                      产出指标 JSON
                    </summary>
                    <pre className="mt-2 text-[11px] leading-relaxed overflow-x-auto text-text-primary">
                      {JSON.stringify(result.metrics, null, 2)}
                    </pre>
                  </details>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
