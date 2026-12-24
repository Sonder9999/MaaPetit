import { IntegrityBanner } from '@/components/shell/IntegrityNotice';
import { lazy, Suspense } from 'react';
import { ShellProvider } from '@/components/shell/ShellContext';
import { DesktopAppShell } from '@/components/shell/DesktopAppShell';
import { DesktopMainWorkspace } from '@/components/shell/DesktopMainWorkspace';
import { resolveI18nText } from '@/services';
import { getInterfaceLangKey } from '@/i18n';
import { resolveThemeMode } from '@/themes';
import { Toaster } from 'sonner';
import { LoadingScreen } from '@/components/app';
import { FishingOverlaySyncBridge } from '@/hooks/useFishingOverlaySync';
import { DebugOverlaySyncBridge } from '@/components/DebugOverlaySyncBridge';
import { RadiantCatchAurora } from '@/components/RadiantCatchAurora';
import { SETUP_VERSION, useAppBindings } from '@/hooks/app/useAppBindings';
import { useRuntimeMonitors } from '@/hooks/app/useRuntimeMonitors';
import { useMaaLogListeners } from '@/hooks/app/useMaaLogListeners';
import { useQqCommands } from '@/hooks/app/useQqCommands';
import { useBackgroundBlobUrl } from '@/hooks/app/useBackgroundBlobUrl';
import { useSettingsTransition } from '@/hooks/app/useSettingsTransition';
import { useStartupNotices } from '@/hooks/app/useStartupNotices';
import { useAutoInstallOnIdle } from '@/hooks/app/useAutoInstallOnIdle';
import { useWindowChromeSync } from '@/hooks/app/useWindowChromeSync';
import { useAppStartup } from '@/hooks/app/useAppStartup';
import { useBackendSync } from '@/hooks/app/useBackendSync';
import { useWindowPreferences } from '@/hooks/app/useWindowPreferences';
import { useAppHotkeys } from '@/hooks/app/useAppHotkeys';
import { useMinimapSync } from '@/hooks/app/useMinimapSync';
import { useVisionOverlaySync } from '@/hooks/useVisionOverlaySync';
import { useTrayCommands } from '@/hooks/app/useTrayCommands';
import { useAppStore } from '@/stores/appStore';

const LazySettingsPage = lazy(async () => {
  const module = await import('@/components/SettingsPage');
  return { default: module.SettingsPage };
});

const LazyTaskStatsPage = lazy(async () => {
  const module = await import('@/components/TaskStatsPage');
  return { default: module.TaskStatsPage };
});
const LazyAggregatorPage = lazy(async () => ({ default: (await import('@/components/AggregatorPage')).AggregatorRoute }));

const LazyAutoWelcomeDialog = lazy(async () => {
  const module = await import('@/components/WelcomeDialog');
  return { default: module.AutoWelcomeDialog };
});

const LazyInstallConfirmModal = lazy(async () => {
  const module = await import('@/components/InstallConfirmModal');
  return { default: module.InstallConfirmModal };
});

const LazyVCRedistModal = lazy(async () => {
  const module = await import('@/components/VCRedistModal');
  return { default: module.VCRedistModal };
});

const LazyFirstRunSetup = lazy(async () => {
  const module = await import('@/components/FirstRunSetup');
  return { default: module.FirstRunSetup };
});

const LazyOnboardingOverlay = lazy(async () => {
  const module = await import('@/components/OnboardingOverlay');
  return { default: module.OnboardingOverlay };
});

const LazyBadPathModal = lazy(async () => {
  const module = await import('@/components/BadPathModal');
  return { default: module.BadPathModal };
});

const LazyVersionWarningModal = lazy(async () => {
  const module = await import('./components/app/VersionWarningModal');
  return { default: module.VersionWarningModal };
});

function App() {
  const bindings = useAppBindings();
  const {
    theme,
    currentPage,
    setCurrentPage,
    projectInterface,
    interfaceTranslations,
    language,
    showInstallConfirmModal,
    installStatus,
    showAddTaskPanel,
    setShowAddTaskPanel,
    onboardingCompleted,
    setupVersion,
    loadingState,
  } = bindings;
  useRuntimeMonitors(bindings);
  useMaaLogListeners();
  useQqCommands();
  const { backgroundImageDataUrl, onBackgroundError } = useBackgroundBlobUrl(bindings);
  const { isSettingsExiting, closeSettingsWithAnimation } = useSettingsTransition(bindings);
  const notices = useStartupNotices(bindings);
  const setUpdateStartupReady = useAutoInstallOnIdle(bindings);
  useWindowChromeSync(bindings);
  const {
    loadInterface, errorMessage, versionWarning, setVersionWarning,
    showVCRedistModal, setShowVCRedistModal, showBadPathModal, badPathType,
  } = useAppStartup(bindings, notices, setUpdateStartupReady);
  useBackendSync(bindings);
  useWindowPreferences(bindings);
  useAppHotkeys(bindings);
  useMinimapSync(bindings);
  const visionOverlaySettings = useAppStore((s) => s.visionOverlaySettings);
  useVisionOverlaySync(visionOverlaySettings);
  useTrayCommands();

  const toaster = (
    <Toaster
      theme={resolveThemeMode(theme)}
      position="bottom-center"
      toastOptions={{
        className: '!bg-bg-secondary !text-text-primary !border-border',
      }}
    />
  );

  // 计算显示标题（根据 ProjectInterface V2 协议）
  const getDisplayTitle = () => {
    if (!projectInterface) return { title: 'MXU', subtitle: 'MaaFramework 下一代通用 GUI' };

    const langKey = getInterfaceLangKey(language);
    const translations = interfaceTranslations[langKey];

    // 优先使用 title 字段（支持国际化），否则使用 name + version
    // 注意：协议规定 title 默认为 name + version，不是 label + version
    let title: string;
    if (projectInterface.title) {
      title = resolveI18nText(projectInterface.title, translations);
    } else {
      const version = projectInterface.version;
      title = version ? `${projectInterface.name} ${version}` : projectInterface.name;
    }

    // 副标题：使用 description（支持国际化）或默认
    const subtitle = projectInterface.description
      ? resolveI18nText(projectInterface.description, translations)
      : 'MaaFramework 下一代通用 GUI';

    return { title, subtitle };
  };

  // 加载中或错误状态（设置/统计页仍允许直达，与原分支行为等价）
  if (
    (loadingState !== 'success' || !projectInterface) &&
    currentPage !== 'settings' &&
    currentPage !== 'statistics'
  ) {
    const { title: displayTitle, subtitle: displaySubtitle } = getDisplayTitle();

    return (
      <LoadingScreen
        loadingState={loadingState}
        errorMessage={errorMessage}
        showBadPathModal={showBadPathModal}
        badPathType={badPathType}
        displayTitle={displayTitle}
        displaySubtitle={displaySubtitle}
        onRetry={loadInterface}
      />
    );
  }

  // 统一使用新版桌面壳层，不再切回旧版 UI。
  // 窗口下限由 tauri.conf.json 的 minWidth/minHeight(850×525) 与 windowUtils 的
  // MIN_WINDOW_WIDTH/HEIGHT(800×500) 约束；壳层内部没有横向滚动兜底。
  // 侧边栏展开态在宽窗与窄窗恒为 180px（maapetit.css 的 959px / 1179px 断点只收窄
  // 队列宽度与页边距），因此跨断点缩放时展开态宽度不会跳变，导航名称也不会被截断。
  const SUPPRESS_REVIEW_MODALS = true;
  const globalModals = (
    <>
      {!SUPPRESS_REVIEW_MODALS && projectInterface?.welcome && setupVersion >= SETUP_VERSION && (
        <Suspense
          fallback={<div className="fixed inset-0 z-50 pointer-events-none" aria-hidden />}
        >
          <LazyAutoWelcomeDialog />
        </Suspense>
      )}

      {!SUPPRESS_REVIEW_MODALS && projectInterface && setupVersion < SETUP_VERSION && (
        <Suspense fallback={<div className="fixed inset-0 z-50 pointer-events-none" aria-hidden />}>
          <LazyFirstRunSetup />
        </Suspense>
      )}

      {!SUPPRESS_REVIEW_MODALS && projectInterface && setupVersion >= SETUP_VERSION && !onboardingCompleted && (
        <Suspense fallback={null}>
          <LazyOnboardingOverlay />
        </Suspense>
      )}

      {!SUPPRESS_REVIEW_MODALS && (showInstallConfirmModal || installStatus === 'installing') && (
        <Suspense fallback={null}>
          <LazyInstallConfirmModal />
        </Suspense>
      )}

      {!SUPPRESS_REVIEW_MODALS && showVCRedistModal && (
        <Suspense fallback={null}>
          <LazyVCRedistModal
            show={showVCRedistModal}
            onClose={() => setShowVCRedistModal(false)}
          />
        </Suspense>
      )}

      {!SUPPRESS_REVIEW_MODALS && showBadPathModal && (
        <Suspense fallback={null}>
          <LazyBadPathModal show={showBadPathModal} type={badPathType} />
        </Suspense>
      )}

      <RadiantCatchAurora />
      <FishingOverlaySyncBridge ready={loadingState === 'success'} />
      <DebugOverlaySyncBridge ready={loadingState === 'success'} />
    </>
  );

  const canShowIntegrityBanner =
    !showBadPathModal &&
    !showVCRedistModal &&
    setupVersion >= SETUP_VERSION &&
    onboardingCompleted &&
    !showInstallConfirmModal &&
    installStatus !== 'installing';

  const desktopTopBanner = (
    <>
      {!SUPPRESS_REVIEW_MODALS && versionWarning && (
        <Suspense fallback={null}>
          <LazyVersionWarningModal
            current={versionWarning.current}
            minimum={versionWarning.minimum}
            onClose={() => setVersionWarning(null)}
          />
        </Suspense>
      )}
      {!SUPPRESS_REVIEW_MODALS && canShowIntegrityBanner && <IntegrityBanner />}
    </>
  );

  return (
    <ShellProvider
      showAddTaskPanel={showAddTaskPanel}
      setShowAddTaskPanel={setShowAddTaskPanel}
    >
      <DesktopAppShell
        backgroundImageDataUrl={backgroundImageDataUrl}
        onBackgroundError={onBackgroundError}
        topBanner={desktopTopBanner}
        globalModals={globalModals}
        mainWorkspace={<DesktopMainWorkspace />}
        aggregatorView={<LazyAggregatorPage />}
        statisticsView={
          <div key="statistics-page" className="flex-1 min-h-0 flex flex-col">
            <LazyTaskStatsPage onClose={() => setCurrentPage('main')} />
          </div>
        }
        settingsView={
          <div
            key="settings-page"
            className={`flex-1 min-h-0 flex flex-col ${isSettingsExiting ? 'page-slide-right-exit' : ''}`}
          >
            <LazySettingsPage onClose={closeSettingsWithAnimation} />
          </div>
        }
        toaster={toaster}
      />
    </ShellProvider>
  );
}

export default App;
