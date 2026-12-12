import { useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Gift,
  Home,
  MessageCircle,
  Users,
} from 'lucide-react';
import { useAccountStateStore } from '@/stores/accountStateStore';
import { resolveSettledScope, useSettledNeighborsStore } from '@/stores/settledNeighborsStore';
import {
  buildSettledNeighborTodoRows,
  useDailyTodoStore,
} from '@/services/dailyTodoService';
import { daysUntilBirthday, handbookName } from '@/utils/handbook';
import { cuisineByName } from '@/utils/handbookCooking';
import { HandbookItemIcon } from '@/components/handbook/HandbookItemIcon';
import { HandbookLink } from '@/components/handbook/HandbookUI';
import { RecipePeekCard } from '@/components/handbook/RecipePeekCard';

export interface SettledNeighborsDailyCardProps {
  /** 跳转到友邻手册（可选传入友邻 ID 直接打开详情） */
  onOpenNeighborHandbook?: (neighborId?: string | null) => void;
  /** 从食谱浮层进一步跳转烹饪工作台 */
  onJumpToRecipe?: (recipeId: string) => void;
  className?: string;
}

export function SettledNeighborsDailyCard({
  onOpenNeighborHandbook,
  onJumpToRecipe,
  className,
}: SettledNeighborsDailyCardProps) {
  const { t, i18n } = useTranslation();
  const language = i18n.resolvedLanguage ?? i18n.language;

  const accountData = useAccountStateStore((s) => s.data);
  const settledIds = useSettledNeighborsStore((s) => s.settledIds);
  const setScope = useSettledNeighborsStore((s) => s.setScope);

  const neighborProgress = useDailyTodoStore((s) => s.neighborProgress);
  const toggleNeighborTalked = useDailyTodoStore((s) => s.toggleNeighborTalked);
  const toggleNeighborGifted = useDailyTodoStore((s) => s.toggleNeighborGifted);
  const setAllSettledNeighborsDone = useDailyTodoStore((s) => s.setAllSettledNeighborsDone);

  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [peekRecipeId, setPeekRecipeId] = useState<string | null>(null);

  useEffect(() => {
    setScope(resolveSettledScope(accountData));
  }, [accountData, setScope]);

  const rows = useMemo(
    () => buildSettledNeighborTodoRows(settledIds, neighborProgress),
    [settledIds, neighborProgress],
  );

  const doneCount = useMemo(() => rows.filter((row) => row.done).length, [rows]);
  const allDone = rows.length > 0 && doneCount === rows.length;

  const toggleExpand = (neighborId: string) => {
    setExpandedIds((prev) => ({ ...prev, [neighborId]: !prev[neighborId] }));
  };

  return (
    <>
      <section className={clsx('mp-card', className)} aria-label={t('dailyTodo.neighborsTitle')}>
        <div className="mp-card-head flex-wrap">
          <div className="flex items-center gap-2 min-w-0">
            <Home className="w-4 h-4 text-accent shrink-0" aria-hidden="true" />
            <h2 className="mp-card-title truncate">{t('dailyTodo.neighborsTitle')}</h2>
            <span
              className={clsx(
                'mp-pill',
                rows.length === 0
                  ? 'mp-pill-neutral'
                  : allDone
                    ? 'mp-pill-ok'
                    : 'mp-pill-accent',
              )}
            >
              {doneCount} / {rows.length}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {rows.length > 0 && (
              <button
                type="button"
                className="mp-btn mp-btn-sm"
                onClick={() =>
                  setAllSettledNeighborsDone(
                    rows.map((row) => row.neighbor.id),
                    !allDone,
                  )
                }
              >
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{t(allDone ? 'dailyTodo.resetNeighborsToday' : 'dailyTodo.completeAllNeighbors')}</span>
              </button>
            )}
            {onOpenNeighborHandbook && (
              <button
                type="button"
                className="mp-btn mp-btn-sm"
                onClick={() => onOpenNeighborHandbook(null)}
              >
                <Users className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{t('dailyTodo.manageSettled')}</span>
              </button>
            )}
          </div>
        </div>

        {rows.length === 0 ? (
          <div className="px-4 py-8 flex flex-col items-center justify-center text-center gap-3">
            <p className="text-sm text-text-secondary max-w-md">
              {t('dailyTodo.neighborsEmpty')}
            </p>
            {onOpenNeighborHandbook && (
              <button
                type="button"
                className="mp-btn mp-btn-sm mp-btn-primary"
                onClick={() => onOpenNeighborHandbook(null)}
              >
                <Home className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>{t('dailyTodo.goToNeighborHandbook')}</span>
              </button>
            )}
          </div>
        ) : (
          <div className="divide-y divide-border">
            {rows.map(({ neighbor, talked, gifted, done }) => {
              const displayName = handbookName(neighbor.names, language);
              const expanded = Boolean(expandedIds[neighbor.id]);
              const birthdayDays = daysUntilBirthday(neighbor.birthday.month, neighbor.birthday.day);
              const loveGifts = neighbor.gifts.love ?? [];
              const likeGifts = neighbor.gifts.like ?? [];

              return (
                <div key={neighbor.id} className="px-4 py-3 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-3 min-w-0 flex-1">
                      <button
                        type="button"
                        onClick={() => toggleExpand(neighbor.id)}
                        className="flex items-center gap-2.5 min-w-0 text-left group focus-visible:outline-2 focus-visible:outline-accent rounded-[6px]"
                      >
                        <span className="shrink-0">
                          <HandbookItemIcon name={neighbor.names['zh-CN']} size={36} rounded />
                        </span>
                        <span className="min-w-0 flex flex-col">
                          <span className="flex items-center gap-1.5 min-w-0">
                            <span
                              className={clsx(
                                'text-sm font-semibold truncate group-hover:text-accent transition-colors',
                                done ? 'text-text-secondary line-through' : 'text-text-primary',
                              )}
                            >
                              {displayName}
                            </span>
                            {done && (
                              <span className="mp-pill mp-pill-ok">
                                {t('dailyTodo.doneBadge')}
                              </span>
                            )}
                            {birthdayDays === 0 && (
                              <span className="mp-pill mp-pill-warn">
                                {t('handbook.today')}
                              </span>
                            )}
                          </span>
                          <span className="text-xs text-text-secondary truncate">
                            {neighbor.nickname} · {handbookName(neighbor.recipe.names, language)}
                          </span>
                        </span>
                      </button>
                    </div>

                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        aria-pressed={talked}
                        onClick={() => toggleNeighborTalked(neighbor.id)}
                        className={clsx(
                          'mp-btn mp-btn-sm',
                          talked &&
                            '!border-accent !bg-[var(--mp-accent-soft)] !text-accent font-semibold',
                        )}
                      >
                        <MessageCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                        <span>{t('dailyTodo.talkAction')}</span>
                      </button>

                      <button
                        type="button"
                        aria-pressed={gifted}
                        onClick={() => toggleNeighborGifted(neighbor.id)}
                        className={clsx(
                          'mp-btn mp-btn-sm',
                          gifted &&
                            '!border-accent !bg-[var(--mp-accent-soft)] !text-accent font-semibold',
                        )}
                      >
                        <Gift className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                        <span>{t('dailyTodo.giftAction')}</span>
                      </button>

                      <button
                        type="button"
                        aria-expanded={expanded}
                        onClick={() => toggleExpand(neighbor.id)}
                        className="mp-btn mp-btn-sm mp-btn-ghost"
                        title={t('dailyTodo.giftQuickLookup')}
                      >
                        <span>{t('dailyTodo.giftQuickLookup')}</span>
                        {expanded ? (
                          <ChevronUp className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                        ) : (
                          <ChevronDown className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                        )}
                      </button>
                    </div>
                  </div>

                  {expanded && (
                    <div className="rounded-[8px] border border-border bg-bg-canvas p-3 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-text-secondary">
                          {t('handbook.gifts')}
                        </span>
                        {onOpenNeighborHandbook && (
                          <button
                            type="button"
                            onClick={() => onOpenNeighborHandbook(neighbor.id)}
                            className="text-xs font-medium text-accent hover:underline"
                          >
                            {t('dailyTodo.viewNeighborDetail')}
                          </button>
                        )}
                      </div>

                      {loveGifts.length > 0 && (
                        <div className="space-y-1.5">
                          <div className="text-xs font-semibold text-text-primary">
                            {t('handbook.love')}
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {loveGifts.map((gift) => {
                              const giftRecipe =
                                gift.kind === 'item' ? cuisineByName.get(gift.name) : undefined;
                              return (
                                <HandbookLink
                                  key={`love-${gift.name}`}
                                  icon={gift.kind === 'item' ? gift.name : undefined}
                                  onClick={
                                    giftRecipe ? () => setPeekRecipeId(giftRecipe.id) : undefined
                                  }
                                >
                                  {gift.kind === 'tag' ? `#${gift.name.replace(/^#/, '')}` : gift.name}
                                  {giftRecipe ? ` · ${t('handbook.viewRecipe')} ›` : ''}
                                </HandbookLink>
                              );
                            })}
                          </div>
                        </div>
                      )}

                      {likeGifts.length > 0 && (
                        <div className="space-y-1.5">
                          <div className="text-xs font-semibold text-text-primary">
                            {t('handbook.like')}
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {likeGifts.map((gift) => {
                              const giftRecipe =
                                gift.kind === 'item' ? cuisineByName.get(gift.name) : undefined;
                              if (gift.kind === 'tag') {
                                return (
                                  <span
                                    key={`like-tag-${gift.name}`}
                                    className="mp-pill mp-pill-neutral"
                                  >
                                    #{gift.name.replace(/^#/, '')}
                                    {gift.itemCount ? ` (${gift.itemCount})` : ''}
                                  </span>
                                );
                              }
                              return (
                                <HandbookLink
                                  key={`like-${gift.name}`}
                                  icon={gift.name}
                                  onClick={
                                    giftRecipe ? () => setPeekRecipeId(giftRecipe.id) : undefined
                                  }
                                >
                                  {gift.name}
                                  {giftRecipe ? ` · ${t('handbook.viewRecipe')} ›` : ''}
                                </HandbookLink>
                              );
                            })}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      <RecipePeekCard
        recipeId={peekRecipeId}
        onClose={() => setPeekRecipeId(null)}
        onOpenWorkbench={
          onJumpToRecipe
            ? (recipeId) => {
                setPeekRecipeId(null);
                onJumpToRecipe(recipeId);
              }
            : undefined
        }
      />
    </>
  );
}
