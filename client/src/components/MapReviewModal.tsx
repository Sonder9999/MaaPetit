/** Temporary local PR Review panel (dev/review-release only; excluded from upstream PRs). */
import { useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import {
  FlaskConical,
  X,
  Loader2,
  Map as MapIcon,
  Compass,
  Database,
  Layers,
  ScanLine,
  Navigation,
  Square,
  Play,
} from 'lucide-react';
import clsx from 'clsx';
import { isTauri } from '@/utils/paths';
import { runWorkbenchTask } from '@/services/workbenchTask';
import { startMinimapNavigation, stopMinimapNavigation } from '@/services/minimapNavService';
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

interface CachedIslandSummary {
  island_id: string;
  planet_name: string;
  pano_w: number;
  pano_h: number;
}

const PROBE_ACTIONS = [
  { id: 'cache_read', label: '查看 PR3 缓存读取', desc: '208x192 扩建岛屿 + UBLK 地形预览', icon: Database },
  { id: 'cache_scan_fusion', label: '查看 PR3 缓存x扫图融合', desc: '双模式世界配准与双视图叠图', icon: Layers },
  { id: 'map_scan', label: '查看 PR1 扫图梯度', desc: 'Sobel 梯度特征与最新扫图质量', icon: ScanLine },
  { id: 'map_localization', label: '查看 PR2 地标锚点', desc: '海岸/码头固定地标锚点预览', icon: Compass },
] as const;

export function MapReviewToolbarButton() {
  const [open, setOpen] = useState(false);
  const [busyMode, setBusyMode] = useState<string | null>(null);
  const [liveTask, setLiveTask] = useState<string | null>(null);
  const [liveStatus, setLiveStatus] = useState<string | null>(null);
  const [result, setResult] = useState<ReviewProbeResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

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

  const stopLiveTask = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    stopMinimapNavigation();
    setLiveTask(null);
    setLiveStatus('已发送停止指令。');
  };

  const runLiveGameTask = async (
    taskId: string,
    taskName: string,
    label: string,
    entry: string,
    params: Record<string, unknown>,
    afterProbeMode?: string,
  ) => {
    if (liveTask) return;
    setError(null);
    setLiveTask(taskId);
    setLiveStatus(`正在连接游戏并执行「${label}」...（可直接切回游戏观察，随时点停止）`);
    const abort = new AbortController();
    abortRef.current = abort;
    try {
      await runWorkbenchTask({
        instanceId: `maapetit-review-${taskId}`,
        taskName,
        label,
        entry,
        params,
        signal: abort.signal,
        onStarted: () => {
          setLiveStatus(`「${label}」已启动，正在操作游戏...`);
        },
        onSuccess: async () => {
          setLiveStatus(`「${label}」执行完成！`);
          if (afterProbeMode) {
            await runProbe(afterProbeMode);
          }
        },
        onError: (msg, aborted) => {
          if (aborted) {
            setLiveStatus(`「${label}」已手动停止。`);
          } else {
            setError(`「${label}」失败：${msg}`);
            setLiveStatus(null);
          }
        },
      });
    } catch (err) {
      if (!abort.signal.aborted) {
        setError(err instanceof Error ? err.message : String(err));
        setLiveStatus(null);
      }
    } finally {
      abortRef.current = null;
      setLiveTask(null);
    }
  };

  const runRandomNavTest = async () => {
    if (liveTask) return;
    setError(null);
    setLiveTask('nav_random');
    try {
      const islands = await invoke<CachedIslandSummary[]>('list_cached_islands').catch(() => []);
      const targetIsland = islands[0];
      if (!targetIsland) {
        setLiveTask(null);
        setError('当前还没有已扫描的岛屿地图缓存。请先点击「PR1 实机地图扫描」扫完一次岛图，再点实机寻路！');
        return;
      }
      // Pick a safe inland test point near the central 35%-65% region of the panorama
      const rx = Math.round(targetIsland.pano_w * (0.35 + Math.random() * 0.3));
      const ry = Math.round(targetIsland.pano_h * (0.35 + Math.random() * 0.3));

      await invoke('open_minimap_window', {
        x: null,
        y: null,
        width: 340,
        height: 340,
        editMode: false,
      }).catch(() => {});

      await invoke('request_minimap_navigate', {
        islandId: targetIsland.island_id,
        x: rx,
        y: ry,
      });

      setLiveStatus(
        `PR5 实机寻路已启动：目标岛屿 ${targetIsland.planet_name || targetIsland.island_id}，随机目标点 (${rx}, ${ry})。已同步打开小地图悬浮窗（也可以直接在小地图里点任意位置改目标）。`,
      );
      await startMinimapNavigation();
      setLiveStatus(`PR5 实机寻路任务已结束（目标 (${rx}, ${ry})）。`);
    } catch (err) {
      setError(`实机寻路启动失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLiveTask(null);
    }
  };

  const toggleMinimapReview = async () => {
    setError(null);
    try {
      const visible = await invoke<boolean>('get_minimap_visible').catch(() => false);
      if (visible) {
        await invoke('close_minimap_window');
        setLiveStatus('已关闭小地图悬浮窗。');
      } else {
        await invoke('open_minimap_window', { x: null, y: null, width: 340, height: 340, editMode: false });
        setLiveStatus('已打开三层小地图悬浮窗（PR4），可直接左键点击小地图任意点进行 PR5 定点寻路。');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <>
      <Tooltip content="PR Review 实机测试与结果审查面板（仅本地验收，不入 PR）">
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
                <span className="font-semibold text-sm">MaaPetit 地图 / 寻路 PR 实机 Review 面板</span>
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

            <div className="p-4 space-y-3 border-b border-border-default">
              <div>
                <div className="text-[11px] font-semibold text-text-muted mb-1.5">
                  实机操作游戏（直接连接游戏窗口执行）
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    type="button"
                    disabled={liveTask !== null}
                    onClick={() =>
                      void runLiveGameTask(
                        'island_map_init',
                        'island_map_init',
                        'PR1 实机地图扫描',
                        'MaaPetit_IslandMapInit',
                        { map_source: 'flat', export_diagnostic: true },
                        'cache_scan_fusion',
                      )
                    }
                    className={clsx(
                      'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors',
                      'border-accent/50 bg-[var(--mp-accent-soft)] text-accent hover:opacity-90',
                      liveTask !== null && 'opacity-50 cursor-not-allowed',
                    )}
                  >
                    {liveTask === 'island_map_init' ? <Loader2 className="size-3.5 animate-spin" /> : <Play className="size-3.5" />}
                    <span>PR1 实机地图扫描（按 M 拼接）</span>
                  </button>

                  <button
                    type="button"
                    disabled={liveTask !== null}
                    onClick={() =>
                      void runLiveGameTask(
                        'map_player_locate',
                        'map_player_locate',
                        'PR2 实机 M 图定位',
                        'MaaPetit_MapPlayerLocate',
                        { close_on_finish: false },
                        'map_localization',
                      )
                    }
                    className={clsx(
                      'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors',
                      'border-accent/50 bg-[var(--mp-accent-soft)] text-accent hover:opacity-90',
                      liveTask !== null && 'opacity-50 cursor-not-allowed',
                    )}
                  >
                    {liveTask === 'map_player_locate' ? <Loader2 className="size-3.5 animate-spin" /> : <Compass className="size-3.5" />}
                    <span>PR2 实机 M 图定位</span>
                  </button>

                  <button
                    type="button"
                    disabled={liveTask !== null}
                    onClick={() => void runRandomNavTest()}
                    className={clsx(
                      'inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors',
                      'border-emerald-500/50 bg-emerald-500/15 text-emerald-400 hover:opacity-90',
                      liveTask !== null && 'opacity-50 cursor-not-allowed',
                    )}
                  >
                    {liveTask === 'nav_random' ? <Loader2 className="size-3.5 animate-spin" /> : <Navigation className="size-3.5" />}
                    <span>PR5 实机随机点寻路</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => void toggleMinimapReview()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-border-default bg-bg-elevated hover:bg-bg-hover text-text-primary"
                  >
                    <MapIcon className="size-3.5" />
                    <span>PR4 切换小地图悬浮窗</span>
                  </button>

                  {liveTask !== null && (
                    <button
                      type="button"
                      onClick={stopLiveTask}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-red-500/50 bg-red-500/15 text-red-400 hover:bg-red-500/25"
                    >
                      <Square className="size-3.5" />
                      <span>停止当前实机任务</span>
                    </button>
                  )}
                </div>
              </div>

              <div>
                <div className="text-[11px] font-semibold text-text-muted mb-1.5">
                  产出结果 Review（读取最新缓存 / 扫图并预览图像与指标）
                </div>
                <div className="flex flex-wrap gap-2">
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
                </div>
              </div>
            </div>

            <div className="p-4 overflow-y-auto flex-1 space-y-3 text-xs">
              {liveStatus && (
                <div className="px-3 py-2 rounded-lg bg-bg-elevated border border-accent/30 text-text-primary">
                  {liveStatus}
                </div>
              )}
              {error && (
                <div className="px-3 py-2 rounded-lg bg-red-500/10 border border-red-500/30 text-red-400">
                  {error}
                </div>
              )}
              {!result && !error && !liveStatus && (
                <div className="py-10 text-center text-text-muted">
                  点击上方「实机操作游戏」按钮可直接驱动游戏执行扫图、定位与随机点寻路；点击下方「产出结果 Review」可随时查看缓存地形、融合叠图与指标。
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
