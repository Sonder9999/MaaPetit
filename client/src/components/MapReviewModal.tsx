/** Temporary local PR Review panel (dev/review-release only; excluded from upstream PRs). */
import { useRef, useState } from 'react';
import { createPortal } from 'react-dom';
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
  { id: 'cache_scan_fusion', label: '查看 PR3 缓存×扫图融合', desc: '双模式世界配准与双视图叠图', icon: Layers },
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
    setLiveStatus(`正在连接游戏并执行「${label}」...`);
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
        `PR5 实机寻路已启动：目标岛屿 ${targetIsland.planet_name || targetIsland.island_id}，随机目标点 (${rx}, ${ry})。已同步打开小地图悬浮窗。`,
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

  const modalContent = open
    ? createPortal(
        <div
          style={{
            position: 'fixed',
            inset: 0,
            zIndex: 9999,
            backgroundColor: 'rgba(10, 13, 20, 0.72)',
            backdropFilter: 'blur(4px)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '20px',
          }}
          onClick={() => setOpen(false)}
        >
          <div
            style={{
              width: '100%',
              maxWidth: '960px',
              maxHeight: '88vh',
              backgroundColor: '#161923',
              color: '#e6eaf2',
              border: '1px solid rgba(255, 255, 255, 0.12)',
              borderRadius: '14px',
              boxShadow: '0 24px 60px rgba(0, 0, 0, 0.55)',
              display: 'flex',
              flexDirection: 'column',
              overflow: 'hidden',
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                padding: '14px 18px',
                backgroundColor: '#1e2230',
                borderBottom: '1px solid rgba(255, 255, 255, 0.08)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                <FlaskConical className="size-4 text-sky-400" />
                <span style={{ fontWeight: 600, fontSize: '14px', color: '#f8fafc' }}>
                  MaaPetit 地图 / 寻路 PR 实机 Review 面板
                </span>
                <span
                  style={{
                    padding: '2px 8px',
                    fontSize: '11px',
                    borderRadius: '999px',
                    backgroundColor: 'rgba(245, 158, 11, 0.16)',
                    color: '#fbbf24',
                    fontWeight: 500,
                  }}
                >
                  仅本地验收 · 合并 PR 时不含此面板
                </span>
              </div>
              <button
                type="button"
                onClick={() => setOpen(false)}
                style={{
                  padding: '5px',
                  borderRadius: '6px',
                  color: '#94a3b8',
                  background: 'transparent',
                  border: 'none',
                  cursor: 'pointer',
                }}
                aria-label="关闭"
              >
                <X className="size-4" />
              </button>
            </div>

            <div
              style={{
                padding: '14px 18px',
                backgroundColor: '#191d29',
                borderBottom: '1px solid rgba(255, 255, 255, 0.08)',
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
              }}
            >
              <div>
                <div style={{ fontSize: '11px', fontWeight: 600, color: '#94a3b8', marginBottom: '8px' }}>
                  实机操作游戏（直接连接游戏窗口执行）
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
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
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-50"
                    style={{
                      backgroundColor: '#2563eb',
                      color: '#ffffff',
                      border: '1px solid #3b82f6',
                    }}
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
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-50"
                    style={{
                      backgroundColor: '#0284c7',
                      color: '#ffffff',
                      border: '1px solid #38bdf8',
                    }}
                  >
                    {liveTask === 'map_player_locate' ? <Loader2 className="size-3.5 animate-spin" /> : <Compass className="size-3.5" />}
                    <span>PR2 实机 M 图定位</span>
                  </button>

                  <button
                    type="button"
                    disabled={liveTask !== null}
                    onClick={() => void runRandomNavTest()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-50"
                    style={{
                      backgroundColor: '#059669',
                      color: '#ffffff',
                      border: '1px solid #10b981',
                    }}
                  >
                    {liveTask === 'nav_random' ? <Loader2 className="size-3.5 animate-spin" /> : <Navigation className="size-3.5" />}
                    <span>PR5 实机随机点寻路</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => void toggleMinimapReview()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                    style={{
                      backgroundColor: '#272c3f',
                      color: '#e2e8f0',
                      border: '1px solid rgba(255, 255, 255, 0.14)',
                    }}
                  >
                    <MapIcon className="size-3.5" />
                    <span>PR4 切换小地图悬浮窗</span>
                  </button>

                  {liveTask !== null && (
                    <button
                      type="button"
                      onClick={stopLiveTask}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                      style={{
                        backgroundColor: '#dc2626',
                        color: '#ffffff',
                        border: '1px solid #ef4444',
                      }}
                    >
                      <Square className="size-3.5" />
                      <span>停止当前实机任务</span>
                    </button>
                  )}
                </div>
              </div>

              <div>
                <div style={{ fontSize: '11px', fontWeight: 600, color: '#94a3b8', marginBottom: '8px' }}>
                  产出结果 Review（读取最新缓存 / 扫图并预览图像与指标）
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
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
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-50"
                        style={{
                          backgroundColor: active ? 'rgba(56, 189, 248, 0.18)' : '#232838',
                          color: active ? '#7dd3fc' : '#e2e8f0',
                          border: active
                            ? '1px solid rgba(56, 189, 248, 0.55)'
                            : '1px solid rgba(255, 255, 255, 0.12)',
                        }}
                      >
                        {loading ? <Loader2 className="size-3.5 animate-spin" /> : <Icon className="size-3.5" />}
                        <span>{item.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            <div
              style={{
                padding: '16px 18px',
                overflowY: 'auto',
                flex: 1,
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
                fontSize: '12px',
                backgroundColor: '#141722',
              }}
            >
              {liveStatus && (
                <div
                  style={{
                    padding: '10px 12px',
                    borderRadius: '8px',
                    backgroundColor: 'rgba(56, 189, 248, 0.12)',
                    border: '1px solid rgba(56, 189, 248, 0.35)',
                    color: '#bae6fd',
                  }}
                >
                  {liveStatus}
                </div>
              )}
              {error && (
                <div
                  style={{
                    padding: '10px 12px',
                    borderRadius: '8px',
                    backgroundColor: 'rgba(239, 68, 68, 0.14)',
                    border: '1px solid rgba(239, 68, 68, 0.4)',
                    color: '#fca5a5',
                  }}
                >
                  {error}
                </div>
              )}
              {!result && !error && !liveStatus && (
                <div style={{ padding: '40px 0', textAlign: 'center', color: '#94a3b8' }}>
                  点击上方「实机操作游戏」按钮可直接驱动游戏执行扫图、定位与随机点寻路；点击下方「产出结果 Review」可随时查看缓存地形、融合叠图与指标。
                </div>
              )}
              {result && (
                <>
                  <div
                    style={{
                      padding: '10px 12px',
                      borderRadius: '8px',
                      fontWeight: 500,
                      backgroundColor: result.ok ? 'rgba(16, 185, 129, 0.14)' : 'rgba(239, 68, 68, 0.14)',
                      border: result.ok ? '1px solid rgba(16, 185, 129, 0.4)' : '1px solid rgba(239, 68, 68, 0.4)',
                      color: result.ok ? '#6ee7b7' : '#fca5a5',
                    }}
                  >
                    {result.summary}
                  </div>

                  {result.outputPath && (
                    <div style={{ fontSize: '11px', color: '#94a3b8', wordBreak: 'break-all' }}>
                      导出文件：{result.outputPath}
                    </div>
                  )}

                  {(result.imageDataUrl || result.secondaryImageDataUrl) && (
                    <div
                      style={{
                        display: 'grid',
                        gridTemplateColumns: result.secondaryImageDataUrl ? '1fr 1fr' : '1fr',
                        gap: '12px',
                      }}
                    >
                      {result.imageDataUrl && (
                        <div
                          style={{
                            borderRadius: '10px',
                            border: '1px solid rgba(255, 255, 255, 0.1)',
                            backgroundColor: '#0c0e14',
                            padding: '10px',
                          }}
                        >
                          <div style={{ fontSize: '11px', color: '#94a3b8', marginBottom: '6px' }}>主视图预览</div>
                          <img
                            src={result.imageDataUrl}
                            alt="Review primary preview"
                            style={{ width: '100%', maxHeight: '380px', objectFit: 'contain', borderRadius: '6px' }}
                          />
                        </div>
                      )}
                      {result.secondaryImageDataUrl && (
                        <div
                          style={{
                            borderRadius: '10px',
                            border: '1px solid rgba(255, 255, 255, 0.1)',
                            backgroundColor: '#0c0e14',
                            padding: '10px',
                          }}
                        >
                          <div style={{ fontSize: '11px', color: '#94a3b8', marginBottom: '6px' }}>
                            对比视图（梯度 / 缓存底图）
                          </div>
                          <img
                            src={result.secondaryImageDataUrl}
                            alt="Review secondary preview"
                            style={{ width: '100%', maxHeight: '380px', objectFit: 'contain', borderRadius: '6px' }}
                          />
                        </div>
                      )}
                    </div>
                  )}

                  <details
                    open
                    style={{
                      borderRadius: '10px',
                      border: '1px solid rgba(255, 255, 255, 0.1)',
                      backgroundColor: '#1b1f2d',
                      padding: '10px 12px',
                    }}
                  >
                    <summary style={{ cursor: 'pointer', fontWeight: 500, color: '#cbd5e1' }}>
                      产出指标 JSON
                    </summary>
                    <pre
                      style={{
                        marginTop: '8px',
                        fontSize: '11px',
                        lineHeight: 1.5,
                        overflowX: 'auto',
                        color: '#e2e8f0',
                      }}
                    >
                      {JSON.stringify(result.metrics, null, 2)}
                    </pre>
                  </details>
                </>
              )}
            </div>
          </div>
        </div>,
        document.body,
      )
    : null;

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
      {modalContent}
    </>
  );
}
