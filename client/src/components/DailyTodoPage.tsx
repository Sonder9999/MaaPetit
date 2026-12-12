import { useEffect, useMemo, useState, type FormEvent } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import {
  CalendarClock,
  Check,
  Pencil,
  Plus,
  RotateCcw,
  Trash2,
  X,
} from 'lucide-react';
import {
  nextDailyResetCountdown,
  nextWeeklyResetCountdown,
} from '@/stores/accountStateStore';
import {
  buildSettledNeighborTodoRows,
  useDailyTodoStore,
  type DailyTodoItem,
  type TodoPeriod,
} from '@/services/dailyTodoService';
import { useSettledNeighborsStore } from '@/stores/settledNeighborsStore';
import { MobileNavTrigger } from '@/components/shell/MobileNavTrigger';
import { HandbookChoice, HandbookProgressPill } from '@/components/handbook/HandbookUI';
import { SettledNeighborsDailyCard } from '@/components/daily/SettledNeighborsDailyCard';

export interface DailyTodoPageProps {
  onOpenNeighborHandbook?: (neighborId?: string | null) => void;
  onJumpToRecipe?: (recipeId: string) => void;
}

export function DailyTodoPage({
  onOpenNeighborHandbook,
  onJumpToRecipe,
}: DailyTodoPageProps) {
  const { t } = useTranslation();

  const items = useDailyTodoStore((s) => s.items);
  const completedDailyIds = useDailyTodoStore((s) => s.completedDailyIds);
  const completedWeeklyIds = useDailyTodoStore((s) => s.completedWeeklyIds);
  const neighborProgress = useDailyTodoStore((s) => s.neighborProgress);
  const saveFailed = useDailyTodoStore((s) => s.saveFailed);
  const syncReset = useDailyTodoStore((s) => s.syncReset);
  const toggleTodoItem = useDailyTodoStore((s) => s.toggleTodoItem);
  const addTodoItem = useDailyTodoStore((s) => s.addTodoItem);
  const updateTodoItem = useDailyTodoStore((s) => s.updateTodoItem);
  const deleteTodoItem = useDailyTodoStore((s) => s.deleteTodoItem);
  const resetDefaultItems = useDailyTodoStore((s) => s.resetDefaultItems);

  const settledIds = useSettledNeighborsStore((s) => s.settledIds);

  const [now, setNow] = useState(() => Date.now());
  const [editingId, setEditingId] = useState<string | null>(null);
  const [titleInput, setTitleInput] = useState('');
  const [notesInput, setNotesInput] = useState('');
  const [periodInput, setPeriodInput] = useState<TodoPeriod>('daily');

  useEffect(() => {
    syncReset(Date.now());
    const timer = window.setInterval(() => {
      const current = Date.now();
      setNow(current);
      syncReset(current);
    }, 30_000);
    return () => window.clearInterval(timer);
  }, [syncReset]);

  const dailyItems = useMemo(
    () => items.filter((item) => item.period === 'daily'),
    [items],
  );
  const weeklyItems = useMemo(
    () => items.filter((item) => item.period === 'weekly'),
    [items],
  );

  const completedDailySet = useMemo(() => new Set(completedDailyIds), [completedDailyIds]);
  const completedWeeklySet = useMemo(() => new Set(completedWeeklyIds), [completedWeeklyIds]);

  const settledRows = useMemo(
    () => buildSettledNeighborTodoRows(settledIds, neighborProgress),
    [settledIds, neighborProgress],
  );

  const dailyDoneCount = useMemo(
    () => dailyItems.filter((item) => completedDailySet.has(item.id)).length,
    [dailyItems, completedDailySet],
  );
  const weeklyDoneCount = useMemo(
    () => weeklyItems.filter((item) => completedWeeklySet.has(item.id)).length,
    [weeklyItems, completedWeeklySet],
  );
  const neighborDoneCount = useMemo(
    () => settledRows.filter((row) => row.done).length,
    [settledRows],
  );

  const totalCount = dailyItems.length + weeklyItems.length + settledRows.length;
  const totalDone = dailyDoneCount + weeklyDoneCount + neighborDoneCount;

  const dailyCountdown = nextDailyResetCountdown(now);
  const weeklyCountdown = nextWeeklyResetCountdown(now);

  const clearForm = () => {
    setEditingId(null);
    setTitleInput('');
    setNotesInput('');
    setPeriodInput('daily');
  };

  const handleStartEdit = (item: DailyTodoItem) => {
    setEditingId(item.id);
    setTitleInput(item.title);
    setNotesInput(item.notes);
    setPeriodInput(item.period);
  };

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = titleInput.trim();
    if (!trimmed) return;

    if (editingId) {
      updateTodoItem(editingId, {
        title: trimmed,
        period: periodInput,
        notes: notesInput.trim(),
      });
    } else {
      addTodoItem({
        title: trimmed,
        period: periodInput,
        notes: notesInput.trim(),
      });
    }
    clearForm();
  };

  const renderTodoGroup = (
    groupTitle: string,
    resetHint: string,
    groupItems: readonly DailyTodoItem[],
    completedSet: ReadonlySet<string>,
    doneCount: number,
  ) => (
    <section className="mp-card flex flex-col">
      <div className="mp-card-head flex-wrap">
        <div className="flex items-center gap-2 min-w-0">
          <h2 className="mp-card-title truncate">{groupTitle}</h2>
          <span
            className={clsx(
              'mp-pill',
              groupItems.length === 0
                ? 'mp-pill-neutral'
                : doneCount === groupItems.length
                  ? 'mp-pill-ok'
                  : 'mp-pill-accent',
            )}
          >
            {doneCount} / {groupItems.length}
          </span>
        </div>
        <span className="text-xs text-text-muted tabular-nums shrink-0">{resetHint}</span>
      </div>

      {groupItems.length === 0 ? (
        <div className="px-4 py-6 text-center text-sm text-text-secondary">
          {t('dailyTodo.emptyGroup')}
        </div>
      ) : (
        <ul className="divide-y divide-border">
          {groupItems.map((item) => {
            const checked = completedSet.has(item.id);
            const isEditingThis = editingId === item.id;
            return (
              <li
                key={item.id}
                className={clsx(
                  'px-4 py-2.5 flex items-center justify-between gap-3 transition-colors',
                  isEditingThis && 'bg-[var(--mp-accent-soft)]',
                )}
              >
                <button
                  type="button"
                  role="checkbox"
                  aria-checked={checked}
                  onClick={() => toggleTodoItem(item.id)}
                  className="flex items-start gap-2.5 min-w-0 flex-1 text-left focus-visible:outline-2 focus-visible:outline-accent rounded-[6px]"
                >
                  <span
                    className={clsx(
                      'mt-0.5 w-4 h-4 rounded-[4px] border inline-flex items-center justify-center shrink-0 transition-colors',
                      checked
                        ? 'border-accent bg-accent text-white'
                        : 'border-border-strong bg-bg-canvas',
                    )}
                    aria-hidden="true"
                  >
                    {checked && <Check className="w-3 h-3" strokeWidth={2.75} />}
                  </span>
                  <span className="min-w-0 flex-1 flex flex-col gap-0.5">
                    <span
                      className={clsx(
                        'text-sm leading-5 break-words',
                        checked
                          ? 'text-text-muted line-through'
                          : 'text-text-primary font-medium',
                      )}
                    >
                      {item.title}
                    </span>
                    {item.notes && (
                      <span className="text-xs text-text-secondary leading-4 break-words">
                        {item.notes}
                      </span>
                    )}
                  </span>
                </button>

                <div className="flex items-center gap-1 shrink-0">
                  <button
                    type="button"
                    onClick={() => handleStartEdit(item)}
                    aria-label={`${t('dailyTodo.editItem')} · ${item.title}`}
                    title={t('dailyTodo.editItem')}
                    className="mp-icon-btn !w-7 !h-7"
                  >
                    <Pencil className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (editingId === item.id) clearForm();
                      deleteTodoItem(item.id);
                    }}
                    aria-label={`${t('dailyTodo.deleteItem')} · ${item.title}`}
                    title={t('dailyTodo.deleteItem')}
                    className="mp-icon-btn !w-7 !h-7 hover:!text-error"
                  >
                    <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );

  return (
    <div className="flex-1 min-h-0 flex flex-col bg-bg-canvas text-text-primary overflow-hidden">
      <header className="mp-page-header">
        <div className="mp-page-header-left">
          <MobileNavTrigger />
          <h1 className="mp-page-title">{t('dailyTodo.title')}</h1>
          <div className="hidden sm:flex items-center gap-2 text-xs text-text-secondary tabular-nums min-w-0">
            <CalendarClock className="w-3.5 h-3.5 text-text-muted shrink-0" aria-hidden="true" />
            <span className="truncate">
              {t('dailyTodo.dailyResetIn', { time: dailyCountdown })}
            </span>
            <span aria-hidden="true">·</span>
            <span className="truncate">
              {t('dailyTodo.weeklyResetIn', { time: weeklyCountdown })}
            </span>
          </div>
        </div>
        <div className="mp-page-header-right">
          <HandbookProgressPill
            label={t('dailyTodo.overallProgress')}
            current={totalDone}
            total={totalCount}
            tone="ok"
          />
        </div>
      </header>

      {saveFailed && (
        <p
          role="alert"
          className="shrink-0 border-b border-warning/30 bg-warning/10 px-3 md:px-6 py-2 text-xs text-text-primary"
        >
          {t('common.workbenchSaveFailed')}
        </p>
      )}

      <div className="flex-1 min-h-0 overflow-y-auto px-3 py-3 md:px-6 md:py-5">
        <div className="mx-auto max-w-5xl space-y-4">
          <div className="sm:hidden flex flex-wrap items-center gap-2 text-xs text-text-secondary tabular-nums">
            <CalendarClock className="w-3.5 h-3.5 text-text-muted shrink-0" aria-hidden="true" />
            <span>{t('dailyTodo.dailyResetIn', { time: dailyCountdown })}</span>
            <span aria-hidden="true">·</span>
            <span>{t('dailyTodo.weeklyResetIn', { time: weeklyCountdown })}</span>
          </div>

          <SettledNeighborsDailyCard
            onOpenNeighborHandbook={onOpenNeighborHandbook}
            onJumpToRecipe={onJumpToRecipe}
          />

          <section className="mp-card">
            <div className="mp-card-head flex-wrap">
              <h2 className="mp-card-title">
                {t(editingId ? 'dailyTodo.editFormTitle' : 'dailyTodo.addFormTitle')}
              </h2>
              <button
                type="button"
                onClick={() => {
                  clearForm();
                  resetDefaultItems();
                }}
                className="mp-btn mp-btn-sm mp-btn-ghost"
              >
                <RotateCcw className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{t('dailyTodo.resetDefaults')}</span>
              </button>
            </div>
            <form onSubmit={handleSubmit} className="p-4 flex flex-wrap items-center gap-2.5">
              <input
                type="text"
                value={titleInput}
                onChange={(event) => setTitleInput(event.target.value)}
                placeholder={t('dailyTodo.titlePlaceholder')}
                aria-label={t('dailyTodo.titlePlaceholder')}
                className="h-8 flex-1 min-w-[180px] rounded-[8px] border border-border bg-bg-canvas px-2.5 text-[13px] text-text-primary placeholder:text-text-secondary focus:border-accent focus:outline-none"
              />
              <input
                type="text"
                value={notesInput}
                onChange={(event) => setNotesInput(event.target.value)}
                placeholder={t('dailyTodo.notesPlaceholder')}
                aria-label={t('dailyTodo.notesPlaceholder')}
                className="h-8 flex-1 min-w-[160px] rounded-[8px] border border-border bg-bg-canvas px-2.5 text-[13px] text-text-primary placeholder:text-text-secondary focus:border-accent focus:outline-none"
              />
              <HandbookChoice
                value={periodInput}
                label={t('dailyTodo.periodLabel')}
                onChange={setPeriodInput}
                options={[
                  { id: 'daily', label: t('dailyTodo.periodDaily') },
                  { id: 'weekly', label: t('dailyTodo.periodWeekly') },
                ]}
              />
              <button
                type="submit"
                disabled={!titleInput.trim()}
                className="mp-btn mp-btn-sm mp-btn-primary"
              >
                <Plus className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{t(editingId ? 'dailyTodo.saveItem' : 'dailyTodo.addItem')}</span>
              </button>
              {editingId && (
                <button
                  type="button"
                  onClick={clearForm}
                  className="mp-btn mp-btn-sm"
                >
                  <X className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span>{t('dailyTodo.cancelEdit')}</span>
                </button>
              )}
            </form>
          </section>

          <div className="grid gap-4 lg:grid-cols-2 items-start">
            {renderTodoGroup(
              t('dailyTodo.dailySectionTitle'),
              t('dailyTodo.dailyResetRule'),
              dailyItems,
              completedDailySet,
              dailyDoneCount,
            )}
            {renderTodoGroup(
              t('dailyTodo.weeklySectionTitle'),
              t('dailyTodo.weeklyResetRule'),
              weeklyItems,
              completedWeeklySet,
              weeklyDoneCount,
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
