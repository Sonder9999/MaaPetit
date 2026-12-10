import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  updateInstance: vi.fn(),
  setInstanceTaskStatus: vi.fn(),
  setInstanceCurrentTaskId: vi.fn(),
  clearScheduleExecution: vi.fn(),
  apiGet: vi.fn(),
  isTauri: vi.fn(() => false),
  projectInterface: { agent: { child_exec: 'python', child_args: [] } } as Record<string, unknown> | null,
}));

vi.mock('@/stores/appStore', () => ({
  useAppStore: {
    getState: () => ({
      projectInterface: mocks.projectInterface,
      updateInstance: mocks.updateInstance,
      setInstanceTaskStatus: mocks.setInstanceTaskStatus,
      setInstanceCurrentTaskId: mocks.setInstanceCurrentTaskId,
      clearScheduleExecution: mocks.clearScheduleExecution,
    }),
  },
}));

vi.mock('@/utils/paths', () => ({
  isTauri: mocks.isTauri,
}));

vi.mock('@/utils/backendApi', () => ({
  apiGet: mocks.apiGet,
  apiPost: vi.fn(),
  apiPut: vi.fn(),
  apiDelete: vi.fn(),
  getApiBase: vi.fn(() => 'http://127.0.0.1:12701/api'),
}));

vi.mock('@/utils/logger', () => {
  const noop = { info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() };
  return {
    createLogger: () => noop,
    loggers: { task: noop, maa: noop, app: noop, config: noop },
  };
});

import { maaService } from '../src/services/maaService';
import {
  clearManualStopRequested,
  consumeManualStopRequested,
  stopInstanceTasks,
} from '@/services/taskStopService';

describe('taskStopService & maaService.isRunning (Issue #207)', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.clearAllMocks();
    clearManualStopRequested('inst-1');
    mocks.projectInterface = { agent: { child_exec: 'python', child_args: [] } };
    mocks.isTauri.mockReturnValue(false);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it('propagates network/HTTP errors in WebUI maaService.isRunning instead of returning false', async () => {
    mocks.apiGet.mockRejectedValueOnce(new Error('HTTP 500'));
    await expect(maaService.isRunning('inst-1')).rejects.toThrow('HTTP 500');

    mocks.apiGet.mockResolvedValueOnce({ instances: { 'inst-1': { is_running: true } } });
    await expect(maaService.isRunning('inst-1')).resolves.toBe(true);

    mocks.apiGet.mockResolvedValueOnce({ instances: { 'inst-1': { is_running: false } } });
    await expect(maaService.isRunning('inst-1')).resolves.toBe(false);
  });

  it('tolerates transient isRunning errors during waitForTaskStop and cleans up on stop', async () => {
    vi.spyOn(maaService, 'stopTask').mockResolvedValueOnce(undefined);
    vi.spyOn(maaService, 'isRunning')
      .mockRejectedValueOnce(new Error('network blip'))
      .mockResolvedValueOnce(true)
      .mockResolvedValueOnce(false);
    vi.spyOn(maaService, 'stopAgent').mockResolvedValueOnce(undefined);

    const promise = stopInstanceTasks('inst-1');
    await vi.advanceTimersByTimeAsync(500);
    await expect(promise).resolves.toBe(true);

    expect(mocks.updateInstance).toHaveBeenCalledWith('inst-1', { isRunning: false });
    expect(consumeManualStopRequested('inst-1')).toBe(true);
  });

  it('throttles stopTask reposts even when repost throws', async () => {
    const callTimes: number[] = [];
    const stopSpy = vi.spyOn(maaService, 'stopTask').mockImplementation(async () => {
      callTimes.push(Date.now());
      if (callTimes.length > 1) {
        throw new Error('backend busy');
      }
    });
    vi.spyOn(maaService, 'isRunning').mockResolvedValue(true);

    const promise = stopInstanceTasks('inst-1');
    await vi.advanceTimersByTimeAsync(2500);
    // 1 initial (t=0) + 3 reposts (t=800, 1600, 2400) within 2500ms
    expect(stopSpy).toHaveBeenCalledTimes(4);
    for (let i = 1; i < callTimes.length; i++) {
      expect(callTimes[i] - callTimes[i - 1]).toBeGreaterThanOrEqual(800);
    }

    await vi.advanceTimersByTimeAsync(9500);
    await expect(promise).resolves.toBe(false);
    expect(consumeManualStopRequested('inst-1')).toBe(false);
  });

  it('disconnects dead/stalled agent on stop timeout so Tasker unblocks and completes stop cleanly', async () => {
    let agentDisconnected = false;
    vi.spyOn(maaService, 'stopTask').mockResolvedValue(undefined);
    vi.spyOn(maaService, 'isRunning').mockImplementation(async () => !agentDisconnected);
    const stopAgentSpy = vi.spyOn(maaService, 'stopAgent').mockImplementation(async () => {
      agentDisconnected = true;
    });

    const promise = stopInstanceTasks('inst-1');
    await vi.advanceTimersByTimeAsync(8500);
    await expect(promise).resolves.toBe(true);

    expect(stopAgentSpy).toHaveBeenCalledTimes(1);
    expect(mocks.updateInstance).toHaveBeenCalledWith('inst-1', { isRunning: false });
    expect(consumeManualStopRequested('inst-1')).toBe(true);
  });

  it('keeps fail-closed semantics and clears manualStopRequests when initial stopTask and isRunning both fail', async () => {
    vi.spyOn(maaService, 'stopTask').mockRejectedValueOnce(new Error('HTTP 500'));
    vi.spyOn(maaService, 'isRunning').mockRejectedValueOnce(new Error('network down'));

    await expect(stopInstanceTasks('inst-1')).rejects.toThrow('HTTP 500');
    expect(consumeManualStopRequested('inst-1')).toBe(false);
    expect(mocks.updateInstance).not.toHaveBeenCalled();
  });

  it('still cleans up frontend state when stopAgent throws', async () => {
    vi.spyOn(maaService, 'stopTask').mockResolvedValueOnce(undefined);
    vi.spyOn(maaService, 'isRunning').mockResolvedValueOnce(false);
    vi.spyOn(maaService, 'stopAgent').mockRejectedValueOnce(new Error('agent already exited'));

    await expect(stopInstanceTasks('inst-1')).resolves.toBe(true);
    expect(mocks.updateInstance).toHaveBeenCalledWith('inst-1', { isRunning: false });
    expect(mocks.setInstanceTaskStatus).toHaveBeenCalledWith('inst-1', null);
    expect(consumeManualStopRequested('inst-1')).toBe(true);
  });
});
