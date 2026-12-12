import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { Home } from 'lucide-react';
import { useHandbookProgress } from '@/hooks/useHandbookProgress';
import { useAccountStateStore } from '@/stores/accountStateStore';
import { resolveSettledScope, useSettledNeighborsStore } from '@/stores/settledNeighborsStore';
import { daysUntilBirthday, handbookName } from '@/utils/handbook';
import { cuisineByName } from '@/utils/handbookCooking';
import {
  filterNeighbors,
  neighborById,
  neighbors,
  type NeighborFilterMode,
} from '@/utils/handbookNeighbors';
import { isletById } from '@/utils/handbookStarsea';
import { DialogFrame } from './ui/DialogFrame';
import { HandbookItemIcon } from './handbook/HandbookItemIcon';
import { RecipePeekCard } from './handbook/RecipePeekCard';
import {
  HandbookChoice,
  HandbookHero,
  HandbookLayoutToggle,
  HandbookLink,
  HandbookMark,
  HandbookModal,
  HandbookProgressPill,
  HandbookSearch,
  HandbookSection,
  handbookControl,
  handbookGrid,
  handbookSelected,
  type HandbookLayout,
} from './handbook/HandbookUI';

const neighborIds = new Set(neighborById.keys());

interface Props {
  open: boolean;
  onClose: () => void;
  variant?: 'modal' | 'page';
  backBanner?: ReactNode;
  initialNeighborId?: string | null;
  jumpSeq?: number;
  onJumpToRecipe?: (recipeId: string) => void;
  onJumpToStarsea?: (isletId: string) => void;
}

export function NeighborWorkbenchModal({
  open,
  onClose,
  variant = 'modal',
  backBanner,
  initialNeighborId,
  jumpSeq,
  onJumpToRecipe,
  onJumpToStarsea,
}: Props) {
  const { t, i18n } = useTranslation();
  const language = i18n.resolvedLanguage ?? i18n.language;
  const isPage = variant === 'page';
  const [id, setId] = useState(initialNeighborId);
  const [query, setQuery] = useState('');
  const [mode, setMode] = useState<NeighborFilterMode>('all');
  const [layout, setLayout] = useState<HandbookLayout>('grid');
  const [peekRecipeId, setPeekRecipeId] = useState<string | null>(null);
  const { owned, saveFailed: metSaveFailed, toggle, mark } = useHandbookProgress(
    'maapetit-neighbor-met-v1',
    neighborIds,
    open,
  );
  const accountData = useAccountStateStore((s) => s.data);
  const settledIds = useSettledNeighborsStore((s) => s.settledIds);
  const settledSaveFailed = useSettledNeighborsStore((s) => s.saveFailed);
  const setSettledScope = useSettledNeighborsStore((s) => s.setScope);
  const toggleSettled = useSettledNeighborsStore((s) => s.toggleSettled);
  const settled = useMemo(() => new Set(settledIds), [settledIds]);
  const saveFailed = metSaveFailed || settledSaveFailed;

  useEffect(() => {
    setSettledScope(resolveSettledScope(accountData));
  }, [accountData, setSettledScope]);

  const handleToggleSettled = (neighborId: string) => {
    const nextSettled = toggleSettled(neighborId);
    if (nextSettled && !owned.has(neighborId)) {
      mark([neighborId], true);
    }
  };

  const lastAppliedJumpSeqRef = useRef<number>(0);

  useEffect(() => {
    if (!open) return;
    if (isPage && jumpSeq !== undefined) {
      if (jumpSeq === 0 || jumpSeq === lastAppliedJumpSeqRef.current) return;
      lastAppliedJumpSeqRef.current = jumpSeq;
    }
    if (initialNeighborId !== undefined) {
      setId(initialNeighborId);
    }
  }, [open, isPage, jumpSeq, initialNeighborId]);

  const neighbor = id ? neighborById.get(id) : undefined;
  const visible = filterNeighbors(query, mode, owned, settled);
  const name = neighbor && handbookName(neighbor.names, language);
  const recipe = neighbor && cuisineByName.get(neighbor.recipe.names['zh-CN']);
  const friend = neighbor?.friendId ? neighborById.get(neighbor.friendId) : undefined;
  const birthday = neighbor ? daysUntilBirthday(neighbor.birthday.month, neighbor.birthday.day) : 0;

  const detailContent = neighbor && name && (
    <div key={neighbor.id} className="space-y-4">
      <HandbookHero
        name={name}
        icon={neighbor.names['zh-CN']}
        caption={`${neighbor.names.en} · ${neighbor.names['zh-TW']} · ${neighbor.nickname}`}
      >
        <p className="text-sm">
          {neighbor.hobbies
            .map((hobby) => (hobby.endsWith('高手') ? `☆ ${hobby}` : hobby))
            .join(' · ')}
        </p>
        <p className="text-sm text-text-secondary">{neighbor.playerNicknames.join(' · ')}</p>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => toggle(neighbor.id)}
            aria-pressed={owned.has(neighbor.id)}
            className={clsx(handbookControl, owned.has(neighbor.id) && handbookSelected)}
          >
            {t(owned.has(neighbor.id) ? 'handbook.met' : 'handbook.markMet')}
          </button>
          <button
            type="button"
            onClick={() => handleToggleSettled(neighbor.id)}
            aria-pressed={settled.has(neighbor.id)}
            className={clsx(
              handbookControl,
              'inline-flex items-center gap-1.5',
              settled.has(neighbor.id) && handbookSelected,
            )}
          >
            <Home className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>{t(settled.has(neighbor.id) ? 'handbook.settled' : 'handbook.markSettled')}</span>
          </button>
        </div>
      </HandbookHero>

      <HandbookSection title={t('handbook.gifts')}>
        <div className="grid gap-3 md:grid-cols-3">
          {(['love', 'like', 'dislike'] as const).map((kind) => (
            <div
              key={kind}
              className="min-w-0 space-y-2 rounded-[8px] border border-border bg-bg-canvas p-3"
            >
              <h4 className="text-sm font-semibold">{t(`handbook.${kind}`)}</h4>
              {neighbor.gifts[kind]?.map((gift) =>
                gift.kind === 'tag' ? (
                  <div
                    key={gift.name}
                    className="rounded-[6px] border border-border bg-bg-elevated p-2 text-xs"
                  >
                    <p>
                      <strong>{gift.name.replace(/^#/, '')}</strong> ·{' '}
                      {t('handbook.itemCount', { count: gift.itemCount ?? 0 })}
                    </p>
                    <div className="mt-1 flex flex-wrap gap-1">
                      {gift.preview?.map((itemName, index) => (
                        <span key={`${itemName}-${index}`} title={itemName}>
                          <HandbookItemIcon name={itemName} size={24} />
                        </span>
                      ))}
                    </div>
                  </div>
                ) : (
                  (() => {
                    // 礼物里本身就可能是可烹饪的料理（如外婆菜饭、竹香苹果冰），
                    // 命中料理库时点一下弹「轻量食谱浮层」，不销毁友邻手册上下文；
                    // 查不到的材料/装饰（苹果、竹子）保持纯展示，不制造假链接。
                    const giftRecipe = cuisineByName.get(gift.name);
                    return (
                      <HandbookLink
                        key={gift.name}
                        icon={gift.name}
                        onClick={giftRecipe ? () => setPeekRecipeId(giftRecipe.id) : undefined}
                      >
                        {gift.name}
                        {giftRecipe ? ` · ${t('handbook.viewRecipe')} ›` : ''}
                      </HandbookLink>
                    );
                  })()
                ),
              )}
            </div>
          ))}
        </div>
        <p className="text-xs text-text-secondary">{t('handbook.giftTags')}</p>
      </HandbookSection>

      <HandbookSection title={t('handbook.signatureRecipe')}>
        <HandbookLink
          icon={neighbor.recipe.names['zh-CN']}
          onClick={recipe ? () => setPeekRecipeId(recipe.id) : undefined}
        >
          {handbookName(neighbor.recipe.names, language)} · {neighbor.recipe.names.en}
          {recipe ? ` · ${t('handbook.viewRecipe')} ›` : ''}
        </HandbookLink>
      </HandbookSection>

      <HandbookSection title={t('handbook.birthdaySchedule')}>
        <div className="flex flex-wrap gap-3 text-sm">
          <span>
            {t('handbook.birthday', neighbor.birthday)} ·{' '}
            {birthday ? t('handbook.daysUntil', { count: birthday }) : t('handbook.today')}
          </span>
          {neighbor.schedule ? (
            <>
              <span>{t('handbook.out', { time: neighbor.schedule.out })}</span>
              <span>{t('handbook.home', { time: neighbor.schedule.home })}</span>
            </>
          ) : (
            <span className="text-text-secondary">{t('handbook.scheduleUnknown')}</span>
          )}
        </div>
        {neighbor.bestieOutfit && (
          <HandbookLink icon={neighbor.bestieOutfit.names['zh-CN']}>
            {handbookName(neighbor.bestieOutfit.names, language)} · {neighbor.bestieOutfit.names.en}
          </HandbookLink>
        )}
      </HandbookSection>

      <HandbookSection title={t('handbook.abilities')}>
        <ul className="grid gap-2 sm:grid-cols-2">
          {neighbor.abilities.map((ability) => (
            <li
              key={ability.name}
              className={`rounded-[8px] border p-2.5 text-sm ${ability.common ? 'border-border bg-bg-canvas' : 'border-accent/40 bg-[var(--mp-accent-soft)]'}`}
            >
              <strong>
                Lv.{ability.level} · {ability.name}
              </strong>
              <p className="mt-0.5 text-xs text-text-secondary">{ability.desc}</p>
            </li>
          ))}
        </ul>
      </HandbookSection>

      <HandbookSection title={t('handbook.bond')}>
        <ul className="divide-y divide-border rounded-[8px] border border-border bg-bg-canvas">
          {neighbor.bond.map(({ level, unlock }) => {
            const reward = neighbor.rewards.find((r) => r.level === level);
            return (
              <li
                key={level}
                className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-sm"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <span className="inline-flex w-11 shrink-0 font-semibold tabular-nums text-accent">
                    Lv.{level}
                  </span>
                  <span className="text-text-primary">{unlock}</span>
                </div>
                {reward && (
                  <span className="inline-flex items-center gap-1.5 text-xs text-text-secondary shrink-0">
                    <HandbookItemIcon name={reward.name} size={22} />
                    <span>{reward.name}</span>
                  </span>
                )}
              </li>
            );
          })}
        </ul>
        {friend && (
          <HandbookLink icon={friend.names['zh-CN']} onClick={() => setId(friend.id)}>
            {t('handbook.friend')} · {handbookName(friend.names, language)} ›
          </HandbookLink>
        )}
      </HandbookSection>

      <HandbookSection title={t('handbook.encounters')}>
        <div className="flex flex-wrap gap-2">
          {neighbor.encounterIsletIds.length ? (
            neighbor.encounterIsletIds.map((isletId) => {
              const islet = isletById.get(isletId);
              return (
                islet && (
                  <HandbookLink
                    key={isletId}
                    onClick={onJumpToStarsea && (() => onJumpToStarsea(isletId))}
                  >
                    {handbookName(islet.names, language)} ›
                  </HandbookLink>
                )
              );
            })
          ) : (
            <p className="text-sm text-text-secondary">{t('handbook.noResults')}</p>
          )}
        </div>
      </HandbookSection>
    </div>
  );

  return (
    <HandbookModal
      open={open}
      onClose={onClose}
      variant={variant}
      backBanner={backBanner}
      onBack={!isPage && neighbor ? () => setId(null) : undefined}
      title={isPage ? t('handbook.neighbors', '友邻手册') : t('handbook.neighborsTitle')}
      saveFailed={saveFailed}
      headerExtra={
        isPage ? (
          <div className="flex items-center gap-2">
            <HandbookProgressPill
              label={t('handbook.settled')}
              current={settled.size}
              total={neighbors.length}
              tone="accent"
            />
            <HandbookProgressPill
              label={t('handbook.met')}
              current={owned.size}
              total={neighbors.length}
              tone="ok"
            />
          </div>
        ) : undefined
      }
    >
      {!isPage && detailContent ? (
        detailContent
      ) : (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 flex-1 min-w-[260px]">
              <HandbookSearch
                value={query}
                onChange={setQuery}
                placeholder={isPage ? '搜索友邻姓名、昵称或特长' : undefined}
              />
              <HandbookChoice
                value={mode}
                label={t('handbook.progress')}
                onChange={setMode}
                options={[
                  { id: 'all', label: `${t('handbook.all')} ${neighbors.length}` },
                  { id: 'settled', label: `${t('handbook.settled')} ${settled.size}` },
                  { id: 'owned', label: `${t('handbook.met')} ${owned.size}` },
                  { id: 'missing', label: `${t('handbook.unmet')} ${neighbors.length - owned.size}` },
                ]}
              />
            </div>
            <div className="flex items-center gap-2 shrink-0">
              {visible.length > 0 && (
                <button
                  type="button"
                  className="mp-btn mp-btn-sm"
                  onClick={() =>
                    mark(
                      visible.map((item) => item.id),
                      visible.some((item) => !owned.has(item.id)),
                    )
                  }
                >
                  {t(
                    visible.every((item) => owned.has(item.id))
                      ? 'handbook.unmarkAll'
                      : 'handbook.markAll',
                  )}
                </button>
              )}
              <HandbookLayoutToggle value={layout} onChange={setLayout} />
            </div>
          </div>

          {visible.length ? (
            layout === 'list' ? (
              <div className="space-y-2">
                {visible.map((item) => {
                  const displayName = handbookName(item.names, language);
                  const isSettled = settled.has(item.id);
                  return (
                    <article
                      key={item.id}
                      className="relative flex items-center justify-between gap-3 rounded-[8px] border border-border bg-bg-elevated px-3.5 py-2.5 shadow-[var(--mp-card-shadow)] hover:border-border-strong transition-colors"
                    >
                      <button
                        type="button"
                        onClick={() => setId(item.id)}
                        className="flex min-w-0 flex-1 items-center gap-3 text-left focus-visible:outline-2 focus-visible:outline-accent rounded-[6px]"
                      >
                        <span className="shrink-0 grid place-items-center w-10 h-10 rounded-[8px] bg-bg-panel border border-border/60 overflow-hidden">
                          <HandbookItemIcon name={item.names['zh-CN']} size={34} rounded />
                        </span>
                        <span className="flex min-w-0 flex-1 flex-col gap-1">
                          <span className="flex flex-wrap items-center gap-1.5 min-w-0">
                            <span className="break-words text-sm font-semibold text-text-primary leading-5">
                              {displayName}
                            </span>
                            {isSettled && (
                              <span className="mp-pill mp-pill-accent">
                                <Home className="w-3 h-3 shrink-0" aria-hidden="true" />
                                <span>{t('handbook.settled')}</span>
                              </span>
                            )}
                            <span className="mp-pill mp-pill-neutral border-accent/35 text-text-primary">
                              {item.hobbies.slice(0, 2).join(' · ')}
                            </span>
                          </span>
                          <span className="break-words text-xs text-text-secondary leading-4">
                            {item.nickname} · {t('handbook.birthday', item.birthday)} ·{' '}
                            {handbookName(item.recipe.names, language)}
                          </span>
                        </span>
                      </button>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <button
                          type="button"
                          aria-pressed={isSettled}
                          aria-label={`${t(isSettled ? 'handbook.unmarkSettled' : 'handbook.markSettled')} · ${displayName}`}
                          title={t(isSettled ? 'handbook.unmarkSettled' : 'handbook.markSettled')}
                          onClick={() => handleToggleSettled(item.id)}
                          className={clsx(
                            'mp-icon-btn !w-7 !h-7',
                            isSettled && '!border-accent !bg-[var(--mp-accent-soft)] !text-accent',
                          )}
                        >
                          <Home className="w-3.5 h-3.5" aria-hidden="true" />
                        </button>
                        <HandbookMark
                          checked={owned.has(item.id)}
                          label={`${t('handbook.markMet')} · ${displayName}`}
                          onToggle={() => toggle(item.id)}
                        />
                      </div>
                    </article>
                  );
                })}
              </div>
            ) : (
              <div className={handbookGrid}>
                {visible.map((item) => {
                  const displayName = handbookName(item.names, language);
                  const recipeName = handbookName(item.recipe.names, language);
                  const isSettled = settled.has(item.id);
                  return (
                    <article key={item.id} className="mp-dex-card">
                      <div className="mp-dex-card-top !items-center">
                        <div className="mp-dex-thumb round">
                          <HandbookItemIcon name={item.names['zh-CN']} size={40} rounded />
                        </div>
                        <div className="mp-dex-card-info">
                          <div className="flex items-center gap-1.5 min-w-0">
                            <button
                              type="button"
                              onClick={() => setId(item.id)}
                              className="mp-dex-card-title text-left after:absolute after:inset-0 after:rounded-[8px]"
                            >
                              {displayName}
                            </button>
                            {isSettled && (
                              <span className="mp-pill mp-pill-accent shrink-0">
                                <Home className="w-3 h-3 shrink-0" aria-hidden="true" />
                                <span>{t('handbook.settled')}</span>
                              </span>
                            )}
                          </div>
                          <div className="mp-dex-card-meta">
                            <span>{item.nickname}</span>
                            <span>·</span>
                            <span>{t('handbook.birthday', item.birthday)}</span>
                          </div>
                          <div className="mp-dex-card-meta !flex-nowrap text-text-secondary">
                            <HandbookItemIcon name={item.recipe.names['zh-CN']} size={16} />
                            <span className="truncate">{recipeName}</span>
                          </div>
                          <div className="mp-dex-card-meta">
                            <span className="mp-pill neutral truncate max-w-full">
                              {item.hobbies.slice(0, 2).join(' · ')}
                            </span>
                          </div>
                        </div>
                        <div className="relative z-10 self-start flex flex-col items-center gap-1.5">
                          <HandbookMark
                            checked={owned.has(item.id)}
                            label={`${t('handbook.markMet')} · ${displayName}`}
                            onToggle={() => toggle(item.id)}
                          />
                          <button
                            type="button"
                            aria-pressed={isSettled}
                            aria-label={`${t(isSettled ? 'handbook.unmarkSettled' : 'handbook.markSettled')} · ${displayName}`}
                            title={t(isSettled ? 'handbook.unmarkSettled' : 'handbook.markSettled')}
                            onClick={() => handleToggleSettled(item.id)}
                            className={clsx(
                              'mp-icon-btn !w-7 !h-7',
                              isSettled && '!border-accent !bg-[var(--mp-accent-soft)] !text-accent',
                            )}
                          >
                            <Home className="w-3.5 h-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            )
          ) : (
            <p className="py-10 text-center text-sm text-text-secondary">{t('handbook.noResults')}</p>
          )}
        </div>
      )}

      {isPage && detailContent && name && (
        <DialogFrame
          open
          onClose={() => setId(null)}
          title={name}
          width={760}
          closeLabel={t('common.close')}
        >
          {detailContent}
        </DialogFrame>
      )}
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
    </HandbookModal>
  );
}
