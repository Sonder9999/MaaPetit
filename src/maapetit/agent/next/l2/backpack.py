"""L2 for the backpack (背包): which tab is open, the grid of items, their numbers, and single
closed-loop actions.

The panel slides in from the right: the open tab's name at the top, tab icons down the right edge,
and four columns of discs that follow a shallow curve. Items have no names there. A stack shows its
number at the lower right of the disc, one item shows none, and 服装 never stacks.

A click on a cell only selects it: a bright ring goes round it, and a card left of the grid shows
its name. Nothing is worn, placed or used by that, only by the buttons further down the card, which
nothing here ever clicks.

Like the album (``l2.album``), everything is measured on the *uniform* picture. The panel hangs on
the right edge; the tab icons and the curve are centred on the height.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from maapetit.agent.img_types import Frame
from maapetit.agent.next.l1 import BasicOps, Command, Observation
from maapetit.agent.task_control import TaskStopped
from maapetit.agent.zh_text import normalize_zh_ocr

from .album import uniform_picture
from .cooking_ingredients import quantity_has_digit
from .cooking_inventory import DetectionFailed, StaleBudget, shown_count
from .item_pictures import CELL, classify_quality, read_star_rating


@dataclass(frozen=True)
class BagTab:
    key: str      # its name in the report
    title: str    # its name in the game's title
    y: int        # its icon on a 720 px high picture
    stacks: bool  # an item takes one cell and a number, not a cell for every piece
    aliases: tuple[str, ...] = ()
    has_stars: bool = False


BAG_TABS = (
    BagTab("furniture", "家具", 447, True),
    BagTab("clothing", "服装", 389, False, aliases=("服饰",)),
    BagTab("consumables", "消耗品", 216, True, aliases=("工具",)),
    BagTab("planting", "种植及材料", 273, True, aliases=("种植与材料", "材料", "作物")),
    BagTab("creatures", "生物", 330, False, has_stars=True),
    BagTab("other", "其他", 505, True, aliases=("其它", "杂物")),
)
TAB_X = 1222

HEADER_ROI = (840, 0, 270, 82)
FOOTER_ROI = (840, 625, 360, 95)
SORT_WORDS = ("默认顺序", "出售价格", "按品质", "按数量", "按获取", "排序")  # the button at the foot of every tab
HUD_ROI = (950, 0, 330, 120)
HUD_WORDS = ("星湾", "络米足迹", "背包", "街市导览")
ENTRY_ROI = (1060, 0, 220, 110)
ENTRY = "背包"
OPEN_TRIES = 4
TAB_TRIES = 4

# The grid.
COLUMNS = (919.1, 988.1, 1058.1, 1128.4)  # disc centres halfway down
CURVE, SLANT = 2.03e-4, -0.0123           # how they move with the height, from halfway down
GRID = (850, 1190)                        # left and right
GRID_TOP, GRID_FOOT = 45, 80              # from the top, from the bottom
# Where the first row rests with the list at its top, and the last one, from the bottom, with a
# longer list at its end. The list fades out at both edges: nearer to them than ``FADES`` (from the
# top, from the bottom) a disc has lost some of its height.
REST_TOP, REST_FOOT = 102, 112.4
REST_DELTA = 2.5
FADES = 71, 98
WHOLE_TOP, WHOLE_FOOT = 96, 106  # centres of discs that can be read
ROW_PITCH = 68.8
DISC_SIZE = (52, 68)
PANEL = (205, 225, 230)
PANEL_DELTA = 9
STABLE_DELTA = 1.2

# Drags end in a hold, so the list does not run on. Four of its seven or eight rows at a time.
DRAG_X = 1030
DRAG_ROWS = 4
DRAG_DOWN = (520, 520 - round(ROW_PITCH * DRAG_ROWS))
DRAG_UP = (220, 540)
WHEEL_TICKS = 2
# The card: its name and the kind of item below it. The ring round a selected cell, on the cell.
CARD_ROI = (590, 200, 270, 78)
CARD_LOOKS, CARD_TRIES = 8, 2
RING_COLOUR, RING_DELTA = (226, 254, 254), 14
RING_SHOWN = 0.6  # of it; the cursor may cover some
PARK = (700, 360)  # beside the panel, where the cursor covers no item
# One cell in two pictures, both softened (a cell moves by parts of a pixel): the middle difference
# was 6 at most, of two different cells 26 or more.
SOFTEN = 2.0
SAME_CELL = 12.0
MIN_SHARED = 5  # cells two pages must share
MIN_AGREE = 0.7
SPRING = 2       # rows a page may start above the one before

_y, _x = np.mgrid[-CELL // 2:CELL // 2, -CELL // 2:CELL // 2]
_far = _x ** 2 + _y ** 2
_DISC = _far < 26 ** 2
_RING = (_far < 28 ** 2) & (_far > 24 ** 2)
_around = np.hypot(*np.mgrid[-34:35, -34:35])
_SELECTED = (_around > 30.5) & (_around < 32.5)

# Digits as the game draws them on a stack: 9x13 px in 16 shades, 0 darkest.
GLYPHS = {
    "0": "ccccccccdcc988acceda31129dfc505505cfa13ab22bf905bc30ae805bc40ae914bb31afb317704cfd811119efdc9669dffdeeeeefffeffffffff",
    "1": "ccccddcccccca9cdcdc85239ddab52019dd9ca9319dcaddb419dc9cdb419dc9cdb419dcccdb419ddacdb529ddacdc99bddccdddddddeccccccdef",
    "2": "789bcccccaa878bcdda63215bdba767318dacbcc717dcdddb628ddcdb725cdddb625adddb50269bdd9201337cdb88888adddddddddeeccccccdef",
    "3": "accccccccccbaabddcc73225addb655307dccbcc716dbddb733addcca4139deddcb824cfc9ab813bea423216dfc85457cefddccddeffcccefffff",
    "4": "bbcdccddcbccca9cddccc922bddcca401adddb6332bddc93752bdda448529de7124204ae9655315becccc63aefdddda9cefccddddeffcccefffff",
    "5": "78abbbbaaaa88889bcc810115bcc803779ddc80489bddc812216cddb898219ecccdc508ec979711aec721106cfcb9779cefcddddefffcccefffff",
    "6": "b7788abaaa8bba9bcc8a95349ceba3368bdfc616abdefb325449dfa214404cfa229a21beb428922bfc822216dfcc9667cefbddddefffcefffffff",
    "7": "dddddcddddaaaaaacec633324bec877404cfddcd717dfdcdc32befccd915dffcdc529effcda24cfffdd617dfffdd97cefffdeedeffffeffffffff",
    "8": "cccccccccdc9768cdcc910106ceb506602bec615714cfca20107dfb624524bfb22ac518eb3067208ec711105cfdca879dffcceeeffffcefffffff",
    "9": "ccccccccdccb9abdddc93114adeb305405cea12aa22aea217600aec601201aedc97614cfdcb9418efc94216cffda669cfffddddeffffeffffffff",
}
GLYPH_SIZE = (9, 13)
DIGIT_Y, SINGLE_X, PAIR_X = 16.5, 19.5, (14.5, 21.8)  # from the disc's centre
# Of 594 digits on recordings every one fitted its own shape best; numbers read right scored 0.79
# or more (a 1 beside another 1, 0.75), artwork alone 0.70 at most: below ``NO_GLYPH`` there is none.
MIN_GLYPH, NO_GLYPH = 0.75, 0.73
CLEAR_NUMBER = 0.95  # OCR's score, on two looks, of a number that is not quite in its place
DOUBTFUL_NUMBER = 0.9, 0.7  # of one that may be artwork; the second where something looks like a digit
# The best fit of any digit that near: 0.73 or more for all but one of 498 numbers, less than 0.72
# for nearly all artwork.
NEAR, NEAR_GLYPH = 4, 0.72
SHEET_COLUMNS, SHEET_ROWS = 10, 5  # of the picture kept of cells that could not be named


def _glyph(shades: str) -> Frame:
    width, height = GLYPH_SIZE
    return np.array([int(shade, 16) for shade in shades], np.float32).reshape(height, width)


_GLYPHS = {digit: _glyph(shades) for digit, shades in GLYPHS.items()}


@dataclass(frozen=True, eq=False)
class BagRow:
    """One row of the grid as one picture shows it."""

    y: float
    cells: dict[int, Frame]  # column -> 64x64 picture with the disc in the middle
    centres: dict[int, tuple[int, int]]  # column -> its place on the uniform picture


# ── pictures ────────────────────────────────────────────────────────────
_PHASE_OFFSETS = np.array((-0.6, -0.32, 0.0, 0.32, 0.6), np.float64)
_PHASE_RADIUS = 28.5
_PHASE_MIN_SCORE = 1.6
_PHASE_STEPS = 140
_GUTTER_X = (1183, 1194)
_GUTTER_Y = (67, 98)
_ARROW_X = (916, 931)
_ARROW_LO = np.array((101, 128, 140), np.uint8)
_ARROW_HI = np.array((137, 164, 176), np.uint8)
_THUMB_HI = np.array((181, 201, 207), np.uint8)


@dataclass(frozen=True)
class ScrollbarState:
    """Scrollbar thumb and boundary state read from a uniform backpack frame."""

    has_scrollbar: bool
    thumb_top: float | None
    thumb_bottom: float | None
    at_top: bool
    at_bottom: bool

    @property
    def thumb_center(self) -> float | None:
        if self.thumb_top is None or self.thumb_bottom is None:
            return None
        return (self.thumb_top + self.thumb_bottom) / 2.0

    @property
    def thumb_height(self) -> float | None:
        if self.thumb_top is None or self.thumb_bottom is None:
            return None
        return self.thumb_bottom - self.thumb_top


def column_x(column: int, y: float, size: tuple[int, int]) -> float:
    """The centre of a column at the height ``y`` of a uniform picture of ``size`` (height, width)."""
    height, width = size
    down = y - height / 2
    return width - 1280 + COLUMNS[column] + CURVE * down * down + SLANT * down


def _phase_score(gray: Frame, start: float, size: tuple[int, int]) -> float:
    height, width = size
    ys = np.arange(start, height - GRID_FOOT, ROW_PITCH)
    if len(ys) == 0:
        return 0.0
    total = 0.0
    votes = 0
    for row_y in ys:
        for col in range(len(COLUMNS)):
            cx = column_x(col, float(row_y), size)
            xs = np.clip(np.round(cx + _PHASE_RADIUS * _PHASE_OFFSETS).astype(np.int32), 0, width - 1)
            dys = _PHASE_RADIUS * np.sqrt(1.0 - _PHASE_OFFSETS * _PHASE_OFFSETS)
            for sign in (-1.0, 1.0):
                edge = float(row_y) + sign * dys
                o1 = np.clip(np.round(edge + sign * 1.7).astype(np.int32), 0, height - 1)
                i1 = np.clip(np.round(edge - sign * 1.7).astype(np.int32), 0, height - 1)
                o2 = np.clip(np.round(edge + sign * 0.6).astype(np.int32), 0, height - 1)
                i2 = np.clip(np.round(edge - sign * 0.6).astype(np.int32), 0, height - 1)
                c1 = np.clip(gray[o1, xs].astype(np.float64) - gray[i1, xs].astype(np.float64), -20.0, 40.0)
                c2 = np.clip(gray[o2, xs].astype(np.float64) - gray[i2, xs].astype(np.float64), -20.0, 40.0)
                total += float(np.sum(c1 + 0.65 * c2))
                votes += len(xs)
    return total / votes if votes else 0.0


def detect_row_phase(picture: Frame) -> list[float]:
    """Estimate backpack row Y centres via radial edge phase across all four columns.

    Ported from BetterPetitPlanet's ``BackpackLayout.DetectRows`` into MaaPetit's uniform
    right-anchored coordinate system (compatible with 16:9, 16:10, and ultrawide screens).
    """
    height, width = picture.shape[:2]
    if height < 200 or width < 400:
        return []
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    size = (height, width)
    best_score = 0.0
    best_anchor = float(WHOLE_TOP)
    base = max(float(FADES[0]), REST_TOP - ROW_PITCH * 0.5)
    for phase in range(_PHASE_STEPS):
        start = base + ROW_PITCH * phase / _PHASE_STEPS
        score = _phase_score(gray, start, size)
        if score > best_score:
            best_score, best_anchor = score, start
    if best_score < _PHASE_MIN_SCORE:
        return []
    rows = [best_anchor + ROW_PITCH * i for i in range(12)]
    return [y for y in rows if WHOLE_TOP <= y <= height - WHOLE_FOOT]


def read_scrollbar(picture: Frame) -> ScrollbarState:
    """Read scrollbar thumb position or top/bottom arrow affordances from a uniform picture."""
    height, width = picture.shape[:2]
    right = width - 1280
    x0, x1 = max(0, right + _GUTTER_X[0]), min(width, right + _GUTTER_X[1])
    y0, y1 = _GUTTER_Y[0], max(_GUTTER_Y[0] + 1, height - _GUTTER_Y[1])
    if x1 > x0 and y1 > y0:
        gutter = picture[y0:y1, x0:x1]
        ink = cv2.inRange(gutter, np.array((0, 0, 0), np.uint8), _THUMB_HI)
        rx, ry, rw, rh = cv2.boundingRect(ink)
        gh, gw = gutter.shape[:2]
        if (
            rh >= gh * 0.025
            and rx > 0
            and rx + rw < gw
            and 2 <= rw < gw * 0.6
            and int(np.count_nonzero(ink)) > rw * rh * 0.7
        ):
            top = ry / gh
            bottom = (ry + rh) / gh
            return ScrollbarState(True, top, bottom, top <= 0.005, bottom >= 0.995)

    def has_arrow(cy: int) -> bool:
        ax0, ax1 = max(0, right + _ARROW_X[0]), min(width, right + _ARROW_X[1])
        ay0, ay1 = max(0, cy - 6), min(height, cy + 6)
        if ax1 <= ax0 or ay1 <= ay0:
            return False
        area = picture[ay0:ay1, ax0:ax1]
        mask = cv2.inRange(area, _ARROW_LO, _ARROW_HI)
        return int(np.count_nonzero(mask)) > area.shape[0] * area.shape[1] * 0.16

    return ScrollbarState(False, None, None, not has_arrow(17), not has_arrow(height - 17))


def _discs(picture: Frame) -> tuple[list[tuple[float, float]], Frame]:
    """The centres of the discs that stand apart, and the colour of the panel behind them."""
    height, width = picture.shape[:2]
    left, top = GRID[0] + width - 1280, GRID_TOP
    area = picture[top:height - GRID_FOOT, left:GRID[1] + width - 1280].astype(np.int16)
    sample = area[::7, ::7].reshape(-1, 3)
    near = sample[np.abs(sample - np.array(PANEL, np.int16)).max(axis=1) < 14]
    panel = np.median(near, axis=0) if len(near) else np.array(PANEL, np.float64)
    other = (np.abs(area - panel).max(axis=2) > PANEL_DELTA).astype(np.uint8)
    other = cv2.morphologyEx(other, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    found = []
    for outline in cv2.findContours(other, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(outline)
        if DISC_SIZE[0] <= w <= DISC_SIZE[1] and DISC_SIZE[0] <= h <= DISC_SIZE[1]:
            middle = top + y + h / 2
            if top + y + h > height - FADES[1]:  # placed by its upper edge
                middle = top + y + w / 2
            elif top + y < FADES[0]:             # by its lower one
                middle = top + y + h - w / 2
            found.append((left + x + w / 2, middle))
    return found, panel


def _row_candidates(picture: Frame, known: Sequence[tuple[float, float, int]]) -> tuple[list[float], float]:
    if not known:
        return detect_row_phase(picture), 0.0
    size = picture.shape[0], picture.shape[1]
    slip = float(np.median([x - column_x(column, y, size) for x, y, column in known]))
    heights: list[list[float]] = []
    for y in sorted(y for _, y, _ in known):
        if heights and y - heights[-1][-1] < 14:
            heights[-1].append(y)
        else:
            heights.append([y])
    rows = [float(np.mean(group)) for group in heights]
    for above, below in zip(rows[:], rows[1:]):
        missed = round((below - above) / ROW_PITCH) - 1
        rows += [above + (below - above) * step / (missed + 1) for step in range(1, missed + 1)]
    return sorted(rows), slip


def bag_rows(picture: Frame) -> list[BagRow]:
    """The rows that show whole, top to bottom.

    Discs that stand apart place the rows; when contours are sparse or occluded, radial-edge
    phase estimation (``detect_row_phase``) places the lattice instead."""
    size = picture.shape[0], picture.shape[1]
    discs, panel = _discs(picture)
    known: list[tuple[float, float, int]] = []
    for x, y in discs:
        offsets = [x - column_x(column, y, size) for column in range(len(COLUMNS))]
        column = min(range(len(offsets)), key=lambda index: abs(offsets[index]))
        if abs(offsets[column]) <= 12:
            known.append((x, y, column))
    rows, slip = _row_candidates(picture, known)
    if not rows:
        return []

    half = CELL // 2
    result = []
    for row in rows:
        if not WHOLE_TOP <= row <= size[0] - WHOLE_FOOT:
            continue
        cells, centres = {}, {}
        for column in range(len(COLUMNS)):
            own = [(x, y) for x, y, at in known if at == column and abs(y - row) < 14]
            x, y = own[0] if own else (column_x(column, row, size) + slip, row)
            cx, cy = round(x), round(y)
            cell = picture[cy - half:cy + half, cx - half:cx + half]
            if cell.shape[:2] != (CELL, CELL):
                continue
            if not own and np.mean(np.abs(cell[_RING] - panel).max(axis=1) > PANEL_DELTA) < 0.6:
                continue  # nothing but the panel: the list ends before this cell
            cells[column], centres[column] = cell.copy(), (cx, cy)
        if cells:
            result.append(BagRow(row, cells, centres))
    return result


def cell_difference(a: Frame, b: Frame) -> float:
    soft = [cv2.GaussianBlur(cell, (0, 0), SOFTEN)[_DISC].astype(np.int16) for cell in (a, b)]
    return float(np.abs(soft[0] - soft[1]).mean())


def same_place(before: Sequence[BagRow], after: Sequence[BagRow]) -> bool:
    """Whether the grid did not move between two pictures."""
    if len(before) != len(after) or any(abs(a.y - b.y) > 3 for a, b in zip(before, after)):
        return False
    agree = _agreement([row.cells for row in before], [row.cells for row in after])
    return agree is None or agree[0] >= MIN_AGREE


def _agreement(a: Sequence[dict[int, Frame]], b: Sequence[dict[int, Frame]]) -> tuple[float, float, int] | None:
    """How many of the cells two runs of rows share look the same, how different the middle one
    is, and how many they share. None when they share none."""
    differences = [cell_difference(one[column], other[column])
                   for one, other in zip(a, b) for column in one.keys() & other.keys()]
    if not differences:
        return None
    return float(np.mean(np.array(differences) <= SAME_CELL)), float(np.median(differences)), len(differences)


class BagList:
    """The rows of one tab, joined from its pages top to bottom; every cell keeps each picture of it."""

    def __init__(self) -> None:
        self._rows: list[dict[int, list[Frame]]] = []
        self._top = 0  # the row the last page started with

    def __len__(self) -> int:
        return sum(len(row) for row in self._rows)

    def add(self, page: Sequence[BagRow]) -> None:
        """Add the next page further down. The rows it shares with the ones before place it; a page
        may start a little above the last one, when the list springs back."""
        if not page:
            return
        start = self._place(page, max(0, self._top - SPRING), len(self._rows)) if self._rows else 0
        self._top = start
        for index, row in enumerate(page):
            if start + index == len(self._rows):
                self._rows.append({})
            for column, cell in row.cells.items():
                self._rows[start + index].setdefault(column, []).append(cell)

    def _place(self, page: Sequence[BagRow], first: int, end: int) -> int:
        """The row, from ``first`` up to ``end``, that ``page`` starts with."""
        latest = [{column: views[-1] for column, views in row.items()} for row in self._rows]
        cells = [row.cells for row in page]
        fits = []
        for offset in range(first, end):
            agree = _agreement(latest[offset:], cells)
            if agree is not None and agree[2] >= min(MIN_SHARED, len(self)) and agree[0] >= MIN_AGREE:
                fits.append((agree[1], offset))
        if not fits:
            raise DetectionFailed("背包两屏之间接不上，请不要操作游戏，保持窗口大小不变后重试。")
        return min(fits)[1]

    def find_above(self, page: Sequence[BagRow]) -> int:
        """The row ``page`` starts with, on the way back up the list."""
        self._top = self._place(page, max(0, self._top - len(page)), min(self._top + SPRING, len(self._rows)))
        return self._top

    def views(self, place: tuple[int, int]) -> list[Frame]:
        """Every picture taken of the cell at (row, column)."""
        row, column = place
        return self._rows[row][column]

    def cells(self) -> dict[tuple[int, int], Frame]:
        """One picture per cell by its (row, column), in the order of the list: the middle of those
        taken of it."""
        return {(index, column): np.median(np.stack(row[column]), axis=0).astype(np.uint8)
                for index, row in enumerate(self._rows) for column in sorted(row)}


# ── numbers ─────────────────────────────────────────────────────────────
def glyph_score(gray: Frame, digit: str, x: float) -> float:
    """How much the place ``x`` right of the disc's centre looks like ``digit`` (-1 to 1)."""
    glyph = _GLYPHS[digit] - _GLYPHS[digit].mean()
    best = -1.0
    steps = np.arange(-1.5, 2.0, 0.5)
    for dx in steps:
        for dy in steps:
            patch = cv2.getRectSubPix(gray, GLYPH_SIZE, (CELL // 2 + x + dx, CELL // 2 + DIGIT_Y + dy))
            patch = patch - patch.mean()
            best = max(best, float((patch * glyph).sum() / (np.linalg.norm(patch) * np.linalg.norm(glyph) + 1e-6)))
    return best


def looks_like(cell: Frame, number: str) -> bool | None:
    """Whether every digit of ``number`` shows where the game draws it, and no other fits better
    there. False when another one does show there, None when nothing is certain."""
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY).astype(np.float32)
    certain = True
    for digit, x in zip(number, (SINGLE_X,) if len(number) == 1 else PAIR_X):
        scores = {other: glyph_score(gray, other, x) for other in GLYPHS}
        best = max(scores.values())
        if best >= MIN_GLYPH and scores[digit] < best:
            return False
        certain = certain and best >= MIN_GLYPH
    return certain or None


def shows_no_digit(cell: Frame) -> bool:
    """Whether nothing where the last digit of a number would be looks like a digit."""
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return max(glyph_score(gray, digit, x) for digit in GLYPHS for x in (SINGLE_X, PAIR_X[1])) < NO_GLYPH


def digit_near(cell: Frame) -> bool:
    """Whether something up to ``NEAR`` px off the last digit's place looks like a digit. A selected
    item is drawn larger, and its number is not where ``looks_like`` and ``shows_no_digit`` look."""
    width, height = GLYPH_SIZE
    left, top = round(CELL // 2 + SINGLE_X) - width // 2 - NEAR, round(CELL // 2 + DIGIT_Y) - height // 2 - NEAR
    right = round(CELL // 2 + PAIR_X[1]) + width // 2 + 1 + NEAR
    around = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)[top:top + height + 2 * NEAR, left:right].astype(np.float32)
    return max(float(cv2.matchTemplate(around, glyph, cv2.TM_CCOEFF_NORMED).max())
               for glyph in _GLYPHS.values()) >= NEAR_GLYPH


class BagVision:
    """L2 for the backpack. Holds only an L1 ``BasicOps``."""

    def __init__(self, ops: BasicOps):
        self._ops = ops
        self._wheel = False  # the wheel moved the list when a drag did not

    # ── passthroughs for the layer above ────────────────────────────────
    @property
    def stopped(self) -> bool:
        return self._ops.stopped

    def log(self, text: str) -> None:
        self._ops.log(text)

    def check(self) -> None:
        if self._ops.stopped:
            raise TaskStopped("背包扫描已停止。")

    def account_key(self) -> str | None:
        """The account whose UID the game shows now, or None. The open backpack covers it."""
        self.check()
        return self._ops.account_key(self._ops.observe())

    # ── detections ──────────────────────────────────────────────────────
    @staticmethod
    def _aim(observation: Observation, x: float, y: float) -> tuple[int, int]:
        """A place of the panel (on 1280x720, from the right edge and halfway down), in the capture."""
        sx, sy = observation.scales
        width, height = observation.frame.shape[1], observation.frame.shape[0]
        return round(width - (1280 - x) * sx), round(height / 2 + (y - 360) * sy)

    def _text(self, observation: Observation, roi: tuple[int, int, int, int]) -> str:
        hits = self._ops.read(observation.frame, roi, min_score=0.0, anchor="hud")
        return normalize_zh_ocr("".join(hit.text for hit in hits)).replace(" ", "")

    def is_open(self, observation: Observation) -> bool:
        header = self._text(observation, HEADER_ROI)
        if any(title in header for tab in BAG_TABS for title in (tab.title, *tab.aliases)):
            return True
        foot = self._text(observation, FOOTER_ROI)
        return any(word in foot for word in SORT_WORDS)

    def on_main_screen(self, observation: Observation) -> bool:
        text = self._text(observation, HUD_ROI)
        return any(word in text for word in HUD_WORDS)

    def shows(self, observation: Observation, tab: BagTab) -> bool:
        header = self._text(observation, HEADER_ROI)
        return any(title in header for title in (tab.title, *tab.aliases))

    def rows(self, observation: Observation) -> list[BagRow]:
        return bag_rows(uniform_picture(observation.frame, observation.scales))

    def scrollbar(self, observation: Observation) -> ScrollbarState:
        return read_scrollbar(uniform_picture(observation.frame, observation.scales))

    def quality(self, cell: Frame) -> int:
        return classify_quality(cell)

    def star_rating(self, cell: Frame) -> int:
        return read_star_rating(cell)

    def at_rest(self, observation: Observation, rows: Sequence[BagRow], *, top: bool) -> bool:
        """Whether ``rows`` stand as they do with the list at its top, or at its end. A list in the
        middle can stand so by chance, and a short one never does at its end."""
        if not rows:
            return False
        picture = uniform_picture(observation.frame, observation.scales)
        sb = read_scrollbar(picture)
        if sb.has_scrollbar and (sb.at_top if top else sb.at_bottom):
            return True
        if top:
            return abs(rows[0].y - REST_TOP) <= REST_DELTA
        return abs(picture.shape[0] - rows[-1].y - REST_FOOT) <= REST_DELTA

    def count(self, cell: Frame, views: Sequence[Frame] = ()) -> int | None:
        """How many the cell says there are, or None when that is not certain. ``views``, other
        pictures of the same cell, decide when ``cell`` does not and those that say a number agree.
        Two of them must show none for a single item: the cursor may cover the number in one."""
        count = self._number(cell)
        if count is None:
            said = [number for number in map(self._number, views) if number is not None]
            if len(set(said)) == 1 and (said[0] > 1 or len(said) > 1):
                count = said[0]
        return count

    @staticmethod
    def _parse_badge(text: str) -> int | None:
        if text == "99+":
            return 99
        base = shown_count(text)
        if base is not None:
            return base
        if text.isdigit() and 100 <= int(text) <= 999:
            return int(text)
        return None

    def _number(self, cell: Frame) -> int | None:
        middle = CELL // 2
        near = digit_near(cell)
        if not near and quantity_has_digit(cell, (middle, middle)) is False:
            return 1
        wide = cv2.copyMakeBorder(cell, 8, 8, 8, 8, cv2.BORDER_REPLICATE)

        def read(roi: tuple[int, int, int, int]) -> tuple[str, float]:
            hits = self._ops.read(wide, roi, zoom=2.0, min_score=0.0)
            text = hits[0].text.strip() if hits else ""
            valid = text.isdigit() or text == "99+"
            return text, hits[0].score if valid else 0.0

        number, score = read((middle + 18, middle + 16, 23, 18))
        count = self._parse_badge(number)
        fits = looks_like(cell, number) if count is not None and len(number) <= 2 else None
        if fits is True:
            return count
        again, sure = read((middle + 16, middle + 14, 27, 22))
        if count is not None and fits is None and again == number and min(score, sure) >= CLEAR_NUMBER:
            return count
        # A digit read clearly is one, "1" as well: the game shows no number for a single item.
        if max(score, sure) >= DOUBTFUL_NUMBER[near]:
            return None
        return 1 if shows_no_digit(cell) else None

    def keep_cells(self, reason: str, cells: Sequence[Frame], details: dict[str, object]) -> None:
        """Keep a picture of ``cells``, twice as large and row by row, for a later look at them."""
        sheet = np.full((720, 1280, 3), PANEL, np.uint8)
        for index, cell in enumerate(cells[:SHEET_COLUMNS * SHEET_ROWS]):
            row, column = divmod(index, SHEET_COLUMNS)
            size = 2 * CELL
            sheet[row * size:(row + 1) * size, column * size:(column + 1) * size] = cv2.resize(
                cell, (size, size), interpolation=cv2.INTER_NEAREST)
        self._ops.diagnostic("bag_scan", reason, Observation(sheet), details)

    def is_selected(self, observation: Observation, centre: tuple[int, int]) -> bool:
        """Whether the bright ring is round the cell at ``centre`` of the uniform picture."""
        picture = uniform_picture(observation.frame, observation.scales)
        half, (x, y) = _SELECTED.shape[0] // 2, centre
        around = picture[y - half:y + half + 1, x - half:x + half + 1].astype(np.int16)
        if around.shape[:2] != _SELECTED.shape:
            return False
        return bool(np.mean(np.abs(around[_SELECTED] - RING_COLOUR).max(axis=1) < RING_DELTA) >= RING_SHOWN)

    def card(self, observation: Observation, zoom: float = 2.0) -> tuple[str, ...]:
        """What the top of the card says, from above: the item's name, then its kind. A rare
        character in a name scores low, and a name has to be a known one anyway."""
        x, y, w, h = CARD_ROI
        (left, top), (right, bottom) = self._aim(observation, x, y), self._aim(observation, x + w, y + h)
        # The picture is squeezed: L1 undoes the width of ultrawide screens itself, not the height of 16:10.
        hits = self._ops.read(observation.frame, (left, top, right - left, bottom - top), zoom=zoom,
                              width_scale=observation.scales[1], min_score=0.3)
        placed = sorted((hit.box[1], normalize_zh_ocr(hit.text).strip()) for hit in hits if hit.box is not None)
        return tuple(text for _, text in placed if text)

    # ── closed-loop actions ─────────────────────────────────────────────
    def read_card(self, centre: tuple[int, int], cell: Frame, zoom: float = 2.0) -> tuple[str, ...]:
        """Select the cell at ``centre`` of the uniform picture and read its card (``card``). One
        that is selected is only read.

        Empty when ``cell`` is not what is there now, or its card did not show. Two looks in a row
        must read the same with the ring round the cell, more of them when it is what the card
        said before."""
        looks = StaleBudget(self._ops, "点开背包里的物品")
        half = CELL // 2
        observation = self._ops.observe()
        before = () if self.is_selected(observation, centre) else self.card(observation, zoom)
        for _ in range(CARD_TRIES):
            while not self.is_selected(observation, centre):
                self.check()
                picture = uniform_picture(observation.frame, observation.scales)
                x, y = centre
                now = picture[y - half:y + half, x - half:x + half]
                if now.shape != cell.shape or cell_difference(now, cell) > SAME_CELL:
                    return ()
                sx, sy = observation.scales
                if not self._ops.click(round(x * sx), round(y * sy), post_delay=0.2, basis=observation).stale:
                    break
                observation = looks.look_again()
            same, last = 0, ()
            for _ in range(CARD_LOOKS):
                self.check()
                observation = self._ops.observe()
                texts = self.card(observation, zoom) if self.is_selected(observation, centre) else ()
                same = same + 1 if texts and texts == last else 0
                if same >= (3 if texts == before else 1):
                    return texts
                last = texts
                self._ops.wait(0.12)
        return ()

    def open(self) -> Observation:
        """Open the backpack from the main screen, or go on with an open one."""
        observation = self._ops.observe()
        for attempt in range(OPEN_TRIES):
            self.check()
            if self.is_open(observation):
                return observation
            if not self.on_main_screen(observation):
                self._ops.wait(0.4)  # a page may still be fading over
                observation = self._ops.observe()
                if self.is_open(observation):
                    return observation
                if not self.on_main_screen(observation):
                    raise DetectionFailed("没有找到背包，请在游戏里回到能走动的主界面，或先打开背包，再重试。")
            self._press_entry(observation, by_key=attempt % 2 == 0)
            for _ in range(4):
                self.check()
                observation = self._ops.observe()
                if self.is_open(observation):
                    return observation
                self._ops.wait(0.25)
        raise DetectionFailed("背包没有打开，请先在游戏里打开背包，再重试。")

    def _press_entry(self, observation: Observation, *, by_key: bool) -> None:
        """The backpack key, or its button on the main screen when the key did nothing."""
        if not by_key:
            for hit in self._ops.read(observation.frame, ENTRY_ROI, min_score=0.0, anchor="hud"):
                if hit.box is not None and ENTRY in normalize_zh_ocr(hit.text.replace(" ", "")):
                    x, y, w, h = hit.box
                    self._ops.click(x + w // 2, y + h // 2, post_delay=0.8, basis=observation)
                    return  # sent, uncertain or stale: the next look decides
        self._ops.press("backpack", post_delay=0.8)

    def open_tab(self, tab: BagTab, observation: Observation) -> Observation:
        """Open one tab of the open backpack, and wait until its grid stands still."""
        looks = StaleBudget(self._ops, f"切换到背包的「{tab.title}」")
        tries = 0
        while not self.shows(observation, tab):
            self.check()
            if tries == TAB_TRIES:
                raise DetectionFailed(f"没有找到背包的「{tab.title}」，请确认游戏使用简体中文，并保持背包打开。")
            command = self._ops.click(*self._aim(observation, TAB_X, tab.y), post_delay=0.65, basis=observation)
            if command.stale:
                observation = looks.look_again()
                continue
            tries += 1
            observation = self._ops.observe()
        return self.settle()

    def scroll(self, observation: Observation, *, upward: bool, other_way: bool = False) -> None:
        """Move the list once, by a drag or the wheel. The caller looks where it ended.

        ``other_way``: the last try moved nothing, so use the way it did not use."""
        looks = StaleBudget(self._ops, "翻动背包")
        while True:
            self.check()
            command = self._move(observation, upward=upward, wheel=self._wheel != other_way)
            if not command.stale:
                break
            observation = looks.look_again()
        if command.not_sent:
            command = self._move(self._ops.observe(), upward=upward, wheel=self._wheel == other_way)
            if command.not_sent:
                raise DetectionFailed("翻动背包失败，请确认游戏窗口在前台。")

    def _move(self, observation: Observation, *, upward: bool, wheel: bool) -> Command:
        if wheel:
            x, y = self._aim(observation, DRAG_X, 360)
            return self._ops.wheel(x, y, dy=120 if upward else -120, ticks=WHEEL_TICKS, basis=observation)
        start, end = (self._aim(observation, DRAG_X, y) for y in (DRAG_UP if upward else DRAG_DOWN))
        return self._ops.drag(start, end, duration_ms=450, end_hold_ms=260, post_delay=0.3, basis=observation)

    def prefer_other_way(self) -> None:
        """The way ``scroll`` was told to try instead moved the list: use it from now on."""
        self._wheel = not self._wheel

    def settle(self) -> Observation:
        """Move the cursor off the grid and wait until the list stands still."""
        observation = self._ops.observe()
        if self._ops.can_move:
            self._ops.move(*self._aim(observation, *PARK), basis=observation)
            observation = self._ops.observe()
        for _ in range(14):
            self.check()
            self._ops.wait(0.12)
            latest = self._ops.observe()
            if self._grid_change(observation, latest) < STABLE_DELTA:
                return latest
            observation = latest
        return observation

    def _grid_change(self, before: Observation, after: Observation) -> float:
        a, b = (uniform_picture(seen.frame, seen.scales) for seen in (before, after))
        if a.shape != b.shape:
            raise DetectionFailed("扫描期间游戏窗口尺寸发生变化，请保持窗口大小稳定后重试。")
        right = a.shape[1] - 1280
        area = slice(GRID_TOP, a.shape[0] - GRID_FOOT), slice(GRID[0] + 30 + right, GRID[1] + right)
        return float(cv2.absdiff(a[area], b[area]).mean())
