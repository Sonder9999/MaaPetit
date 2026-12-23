/** 透明穿透游戏画面内实时视觉叠加层窗口（接收统一 UDP 推送帧，绘制 YOLO 框、航点与背包格点）。 */
import React, { useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { subscribeDevicePixelRatioChange } from '@/utils/overlaySizing';
import { isVisionFrameExpired, renderVisionCanvas } from './visionCanvas';
import {
  DEFAULT_VISION_OVERLAY_OPTIONS,
  type VisionOverlayFrame,
  type VisionOverlayOptions,
} from './visionTypes';

export const VisionOverlay: React.FC = () => {
  const [frame, setFrame] = useState<VisionOverlayFrame | null>(null);
  const [options, setOptions] = useState<VisionOverlayOptions>(DEFAULT_VISION_OVERLAY_OPTIONS);
  const [expired, setExpired] = useState(true);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const frameRef = useRef<VisionOverlayFrame | null>(null);
  const optionsRef = useRef<VisionOverlayOptions>(DEFAULT_VISION_OVERLAY_OPTIONS);
  const requestDrawRef = useRef<(() => void) | null>(null);

  frameRef.current = frame;
  optionsRef.current = options;

  useEffect(() => {
    let alive = true;
    const unlisteners: Array<() => void> = [];

    const register = async (pending: Promise<() => void>) => {
      const unsub = await pending;
      if (alive) unlisteners.push(unsub);
      else unsub();
    };

    const bootstrap = async () => {
      try {
        const [initialOptions, initialFrame] = await Promise.all([
          invoke<VisionOverlayOptions>('get_vision_overlay_options'),
          invoke<VisionOverlayFrame | null>('get_vision_overlay_snapshot'),
        ]);
        if (!alive) return;
        if (initialOptions) setOptions({ ...DEFAULT_VISION_OVERLAY_OPTIONS, ...initialOptions });
        if (initialFrame) {
          setFrame(initialFrame);
          setExpired(isVisionFrameExpired(initialFrame, Date.now()));
        }
      } catch {
        // 允许在无活动会话时静默等待首帧。
      }
      if (!alive) return;

      await Promise.all([
        register(
          listen<VisionOverlayFrame>('vision-overlay-frame', (ev) => {
            if (!alive || !ev.payload) return;
            setFrame(ev.payload);
            setExpired(isVisionFrameExpired(ev.payload, Date.now()));
            requestDrawRef.current?.();
          }),
        ),
        register(
          listen<VisionOverlayOptions>('vision-overlay-options', (ev) => {
            if (!alive || !ev.payload) return;
            setOptions({ ...DEFAULT_VISION_OVERLAY_OPTIONS, ...ev.payload });
            requestDrawRef.current?.();
          }),
        ),
      ]);
    };

    void bootstrap();
    return () => {
      alive = false;
      for (const unsub of unlisteners) unsub();
    };
  }, []);

  useEffect(() => {
    let rafId: number | null = null;
    const cancel = () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      rafId = null;
    };
    const requestDraw = () => {
      if (document.hidden) return cancel();
      if (rafId === null) rafId = window.requestAnimationFrame(draw);
    };
    const draw = (ts: number) => {
      rafId = null;
      const canvas = canvasRef.current;
      const box = containerRef.current;
      const currentFrame = frameRef.current;
      const currentOptions = optionsRef.current;
      const nowMs = Date.now();
      const frameExpired = isVisionFrameExpired(currentFrame, nowMs);
      setExpired((prev) => (prev !== frameExpired ? frameExpired : prev));

      if (canvas && box) {
        const cssW = Math.max(1, box.clientWidth);
        const cssH = Math.max(1, box.clientHeight);
        const dpr = Math.max(1, window.devicePixelRatio || 1);
        const pw = Math.round(cssW * dpr);
        const ph = Math.round(cssH * dpr);
        if (canvas.width !== pw || canvas.height !== ph) {
          canvas.width = pw;
          canvas.height = ph;
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          renderVisionCanvas({
            ctx,
            cssW,
            cssH,
            dpr,
            frame: currentFrame,
            options: currentOptions,
            nowMs,
            pulsePhase: ts * 0.006,
          });
        }
      }

      if (currentOptions.enabled && !frameExpired) {
        requestDraw();
      }
    };

    requestDrawRef.current = requestDraw;
    requestDraw();

    return () => {
      requestDrawRef.current = null;
      cancel();
    };
  }, [frame, options]);

  useEffect(() => {
    const box = containerRef.current;
    const canvas = canvasRef.current;
    if (!box || !canvas) return;
    const redraw = () => requestDrawRef.current?.();
    const observer = new ResizeObserver(redraw);
    observer.observe(box);
    const unsubscribeDpr = subscribeDevicePixelRatioChange(
      () => window.devicePixelRatio,
      typeof window.matchMedia === 'function' ? (query) => window.matchMedia(query) : undefined,
      redraw,
    );
    window.addEventListener('resize', redraw);
    document.addEventListener('visibilitychange', redraw);
    return () => {
      observer.disconnect();
      unsubscribeDpr();
      window.removeEventListener('resize', redraw);
      document.removeEventListener('visibilitychange', redraw);
    };
  }, []);

  const showHudPill =
    options.enabled &&
    !expired &&
    Boolean(frame && (frame.headline || frame.status || frame.backpack_summary));

  return (
    <div
      ref={containerRef}
      className="relative w-screen h-screen overflow-hidden pointer-events-none select-none bg-transparent"
    >
      <canvas ref={canvasRef} className="w-full h-full block" />
      {showHudPill && frame && (
        <div
          className="absolute top-3 left-3 max-w-sm px-2.5 py-1.5 rounded-lg bg-slate-950/80 border border-slate-700/70 text-slate-100 text-xs leading-snug shadow-sm"
          style={{ opacity: Math.max(0.25, Math.min(1, options.opacity)) }}
        >
          {frame.headline && (
            <div className="font-semibold text-sky-300 truncate">{frame.headline}</div>
          )}
          {frame.status && (
            <div className="text-slate-200/95 truncate">{frame.status}</div>
          )}
          {options.showBackpackSlots && frame.backpack_summary && (
            <div className="text-emerald-300/95 font-mono text-xs truncate mt-0.5">
              {frame.backpack_summary}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default VisionOverlay;
