import data from '@/data/handbook/neighbors.json';
import { matchesHandbookQuery, matchesProgress, type HandbookNames } from './handbook';

export interface NeighborGift {
  kind: string;
  name: string;
  itemCount?: number;
  preview?: string[];
}

export interface Neighbor {
  id: string;
  gameId: number;
  names: HandbookNames;
  gender: string;
  birthday: { month: number; day: number };
  schedule: { out: string; home: string } | null;
  friendId: string | null;
  recipe: { names: HandbookNames };
  nickname: string;
  playerNicknames: string[];
  hobbies: string[];
  abilities: { level: number; name: string; desc: string; common?: boolean }[];
  bestieOutfit: { names: HandbookNames } | null;
  bond: { level: number; unlock: string }[];
  rewards: { level: number; name: string }[];
  gifts: Record<'love' | 'like' | 'dislike', NeighborGift[]>;
  encounterIsletIds: string[];
}

export type NeighborFilterMode = 'all' | 'settled' | 'owned' | 'missing';

export const neighbors: readonly Neighbor[] = data;
export const neighborById = new Map(neighbors.map((neighbor) => [neighbor.id, neighbor]));

export function filterNeighbors(
  query: string,
  mode: NeighborFilterMode,
  met: ReadonlySet<string>,
  settled?: ReadonlySet<string>,
) {
  return neighbors.filter((neighbor) => {
    const progressMatched =
      mode === 'settled'
        ? Boolean(settled?.has(neighbor.id))
        : matchesProgress(mode, met.has(neighbor.id));
    return (
      progressMatched &&
      matchesHandbookQuery(query, ...Object.values(neighbor.names), neighbor.nickname, ...neighbor.hobbies)
    );
  });
}

const activityHobbies: Readonly<Record<string, string>> = {
  ore: '敲矿', insect: '捕虫', shore: '赶海', fish: '钓鱼', riverFish: '钓鱼',
  seaFish: '钓鱼', specialty: '收获', crop: '收获',
};

export function getCompanions(activity: string) {
  const prefix = activityHobbies[activity];
  if (!prefix) return [];
  return neighbors.flatMap((neighbor) => {
    const hobby = neighbor.hobbies.find((label) => label.startsWith(prefix));
    if (!hobby) return [];
    const rank = hobby.endsWith('高手') ? 2 : hobby.endsWith('爱好者') ? 1 : 0;
    return [{ neighbor, hobby, rank }];
  }).sort((a, b) => b.rank - a.rank);
}
