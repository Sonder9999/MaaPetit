"""Core immutable value types and math primitives for the Nav V2 navigation core."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum, IntFlag
import math


class KeyMask(IntFlag):
    """Bitmask of logical movement and interaction keys."""

    NONE = 0
    W = 1 << 0
    A = 1 << 1
    S = 1 << 2
    D = 1 << 3
    SHIFT = 1 << 4
    CTRL = 1 << 5
    SPACE = 1 << 6
    TAB = 1 << 7
    ESC = 1 << 8
    Z = 1 << 9
    M = 1 << 10
    LEFT_MOUSE = 1 << 11


DIRECTIONS_MASK: KeyMask = KeyMask.W | KeyMask.A | KeyMask.S | KeyMask.D
GAIT_MASK: KeyMask = KeyMask.SHIFT | KeyMask.CTRL
MOVEMENT_MASK: KeyMask = DIRECTIONS_MASK | GAIT_MASK


class Surface(IntEnum):
    UNKNOWN = 0
    BLOCKED = 1
    CLEAR = 2
    BUFFER = 3
    SUPPORTED_EDGE = 4


class Region(IntFlag):
    NONE = 0
    BEACH = 1 << 0
    GRASS = 1 << 1
    WATER = 1 << 2
    OCEAN = 1 << 3
    WATERFALL = 1 << 4
    CLIFF = 1 << 5
    DOCK = 1 << 6
    RIVER_BANK = 1 << 7
    ROAD = 1 << 8
    PERIMETER = 1 << 9


UNSAFE_REGIONS: Region = Region.WATER | Region.OCEAN | Region.WATERFALL | Region.CLIFF
COAST_BAND_REGIONS: Region = Region.BEACH | Region.RIVER_BANK


class EdgeKind(str, Enum):
    GROUND = "ground"
    STAIR = "stair"
    RAMP = "ramp"
    STEP = "step"


class SegmentKind(str, Enum):
    AXIS = "axis"
    DIAGONAL45 = "diagonal45"
    STAIR = "stair"
    SINGLE_STEP = "single_step"
    DOUBLE_STEP = "double_step"
    TURN = "turn"
    RESTORE = "restore"
    FACE = "face"


class MotionPhase(str, Enum):
    IDLE = "idle"
    MOVING = "moving"
    WAITING_FOR_PROMPT = "waiting_for_prompt"
    JUMPING = "jumping"
    LANDING = "landing"
    BLOCKED = "blocked"
    SLIDING = "sliding"


class MotionEventKind(str, Enum):
    DOWN = "down"
    UP = "up"
    TURN_PULSE = "turn_pulse"
    CAMERA_DX = "camera_dx"
    JUMP_SEEN = "jump_seen"
    LANDED = "landed"
    CONTACT = "contact"
    SETTLED = "settled"
    WATERLINE = "waterline"
    NORTH_RESET = "north_reset"
    RESET = "reset"


class InputMode(str, Enum):
    WORLD = "world"
    MAP = "map"
    UI = "ui"


class FixReason(IntEnum):
    START = 0
    LONG_DISTANCE = 1
    KEY_TARGET = 2
    RECOVERY = 3


class Suppression(IntFlag):
    NONE = 0
    BODY_TURN = 1 << 0
    CAMERA_TRANSACTION = 1 << 1
    TOOL = 1 << 2
    SINGLE_STEP = 1 << 3
    DOUBLE_STEP = 1 << 4
    NARROW_LANDING = 1 << 5
    RESTORE = 1 << 6


class BlockScope(str, Enum):
    SWEEP = "sweep"
    SESSION = "session"


class TravelMode(str, Enum):
    WALK = "walk"
    SPRINT = "sprint"
    SLOW = "slow"


class CollisionState(str, Enum):
    FREE = "free"
    WALL_STOP = "wall_stop"
    SLIDE = "slide"
    STUCK = "stuck"
    UNKNOWN = "unknown"


class RecoveryActionKind(str, Enum):
    CONTINUE = "continue"
    RETRY_CAPTURE_OR_STOP = "retry_capture_or_stop"
    RETREAT_AND_REHEARSE = "retreat_and_rehearse"
    REHEARSE = "rehearse"
    REQUEST_FIX_AND_REHEARSE = "request_fix_and_rehearse"
    UNSTUCK = "unstuck"
    FAIL = "fail"


def wrap180(deg: float) -> float:
    """Wrap angle in degrees to (-180, 180]."""
    val = ((float(deg) + 180.0) % 360.0) - 180.0
    return 180.0 if val == -180.0 else val


def wrap360(deg: float) -> float:
    """Wrap angle in degrees to [0, 360)."""
    return float(deg) % 360.0


def bearing_deg(dx: float, dy: float) -> float:
    """Grid bearing where North (0, -1) is 0 deg and East (+1, 0) is 90 deg."""
    return wrap360(math.degrees(math.atan2(float(dx), -float(dy))))


def unit_vec(yaw_deg: float) -> tuple[float, float]:
    """Unit (dcol, drow) vector for a north-zero clockwise yaw angle."""
    rad = math.radians(float(yaw_deg))
    return (math.sin(rad), -math.cos(rad))


def grid_distance(dx: float, dy: float) -> float:
    return math.hypot(float(dx), float(dy))


def is_non_negative(value: float) -> bool:
    return math.isfinite(value) and value >= 0.0


def keys_for_bearing(world_bearing_deg: float, camera_yaw_deg: float) -> KeyMask:
    """Convert a world bearing and current camera yaw into an 8-way WASD KeyMask."""
    rel = wrap360(world_bearing_deg - camera_yaw_deg)
    sector = int(round(rel / 45.0)) % 8
    table: tuple[KeyMask, ...] = (
        KeyMask.W,
        KeyMask.W | KeyMask.D,
        KeyMask.D,
        KeyMask.S | KeyMask.D,
        KeyMask.S,
        KeyMask.S | KeyMask.A,
        KeyMask.A,
        KeyMask.W | KeyMask.A,
    )
    return table[sector]


def key_mask_to_names(mask: KeyMask) -> tuple[str, ...]:
    """Convert KeyMask bits to logical MaaPetit key names."""
    mapping: tuple[tuple[KeyMask, str], ...] = (
        (KeyMask.W, "w"),
        (KeyMask.A, "a"),
        (KeyMask.S, "s"),
        (KeyMask.D, "d"),
        (KeyMask.SHIFT, "shift"),
        (KeyMask.CTRL, "ctrl"),
        (KeyMask.SPACE, "space"),
        (KeyMask.TAB, "tab"),
        (KeyMask.ESC, "esc"),
        (KeyMask.Z, "z"),
        (KeyMask.M, "m"),
    )
    return tuple(name for bit, name in mapping if mask & bit)


@dataclass(frozen=True, slots=True)
class CellId:
    col: int
    row: int
    layer: int = 0


@dataclass(frozen=True, slots=True)
class GridPoint:
    col: float
    row: float


@dataclass(frozen=True, slots=True)
class GridSpec:
    width: int
    height: int
    meters_per_cell: float = 0.6
    level_meters: float = 0.6
    north_yaw_deg: float = 0.0

    def round_cell(self, point: GridPoint, layer: int = 0) -> CellId:
        if not (math.isfinite(point.col) and math.isfinite(point.row)):
            raise ValueError("GridPoint coordinates must be finite.")
        col = int(round(point.col))
        row = int(round(point.row))
        if col < 0 or col >= self.width or row < 0 or row >= self.height:
            raise ValueError(f"Point ({point.col:.2f}, {point.row:.2f}) out of grid bounds.")
        return CellId(col, row, layer)


@dataclass(frozen=True, slots=True)
class MapKey:
    map_id: str
    revision: str


@dataclass(frozen=True, slots=True)
class MapMetadata:
    key: MapKey
    spec: GridSpec
    supports_map_ui: bool = True
    supports_rescue: bool = True


@dataclass(frozen=True, slots=True)
class NavCell:
    cell_id: CellId
    surface: Surface
    elevation_m: float | None = 0.0
    water_surface_m: float | None = None
    clearance_m: float = 0.6
    risk_seconds: float = 0.0
    tags: Region = Region.NONE
    stair_only: bool = False
    narrow: bool = False
    step_seam: bool = False
    no_landing: bool = False
    supported_perimeter: bool = False
    water_body_id: int | None = None
    bank_layer: int | None = None


@dataclass(frozen=True, slots=True)
class NavEdge:
    src: CellId
    dst: CellId
    kind: EdgeKind
    length_m: float
    delta_m: float
    bearing_deg: float
    clearance_m: float
    swept: tuple[CellId, ...] = ()
    evidence_id: str = "ground"


@dataclass(frozen=True, slots=True)
class TwinState:
    col: float
    row: float
    layer: int = 0
    elevation_m: float = 0.0
    body_yaw_deg: float = 0.0
    camera_yaw_deg: float = 0.0
    camera_offset_from_north_deg: float = 0.0
    active_keys: KeyMask = KeyMask.NONE
    speed_mps: float = 0.0
    estimated_drift_cells: float = 0.0
    shore_normal_deg: float | None = None
    along_shore_cells: float = 0.0

    def drift_along(self, axis_deg: float) -> float:
        del axis_deg
        return max(0.0, self.estimated_drift_cells)


@dataclass(frozen=True, slots=True)
class TwinFrame:
    seq: int
    mono_ms: int
    state: TwinState
    overlay_version: int = 0
    position_valid: bool = True
    body_known: bool = True
    north_trusted: bool = True
    pitch_locked: bool = True
    phase: MotionPhase = MotionPhase.IDLE


@dataclass(frozen=True, slots=True)
class MotionEvent:
    seq: int
    mono_ms: int
    kind: MotionEventKind
    keys: KeyMask = KeyMask.NONE
    dx: int = 0
    forward_m: float = 0.0
    lateral_m: float = 0.0
    pulse_ms: float = 0.0
    shore_normal_deg: float = 0.0
    in_world: bool = True
    mode: InputMode = InputMode.WORLD
    overlay_version: int | None = None
    landing: CellId | None = None
    waiting_for_step_prompt: bool = False


@dataclass(frozen=True, slots=True)
class PositionFix:
    map_key: MapKey
    captured_ms: int
    point: GridPoint
    error_cells: float
    score: float
    evidence_id: str
    layer: int | None = None
    elevation_m: float | None = None
    body_yaw_deg: float | None = None


@dataclass(frozen=True, slots=True)
class Contact:
    hit: CellId
    radius: int
    scope: BlockScope
    expires_at_ms: int
    evidence_id: str
    soft_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class ObstacleView:
    map_key: MapKey
    version: int
    blocked: frozenset[CellId] = frozenset()
    risk_seconds: dict[CellId, float] = field(default_factory=dict)
    blocked_steps: frozenset[tuple[CellId, CellId]] = frozenset()


@dataclass(frozen=True, slots=True)
class RoutePolicy:
    allow_diagonal: bool = True
    mode: TravelMode = TravelMode.WALK
    forbidden: frozenset[CellId] = frozenset()
    extra_seconds: dict[CellId, float] = field(default_factory=dict)
    turn_penalty_seconds: float = 0.0
    open_shore: frozenset[CellId] = frozenset()
    preserve_drift_until_fix: bool = False
    keep_view_on_step: bool = False
    allow_map_fix_in_view: bool = False
    anchor_distance_m: float | None = None


@dataclass(frozen=True, slots=True)
class NavGoal:
    cell: CellId
    tolerance_cells: float = 1.0
    key_target: bool = False
    facing_deg: float | None = None
    travel_policy: RoutePolicy | None = None
    allow_perimeter_stop: bool = False


@dataclass(frozen=True, slots=True)
class RouteSegment:
    kind: SegmentKind
    edges: tuple[NavEdge, ...]
    keys: KeyMask
    turn_deg: float
    turn_pair_id: int | None
    hold_ms: float
    expected_seconds: float
    expected_drift_cells: float
    can_anchor_after: bool
    expected_end: TwinState
    pre_turn_ms: float = 0.0
    elapsed_seconds: float = 0.0
    cost_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class TracePoint:
    segment_index: int
    elapsed_seconds: float
    pose: TwinState
    can_anchor: bool


@dataclass(frozen=True, slots=True)
class PlannedFix:
    segment_index: int
    reason: FixReason
    uses_map: bool


@dataclass(frozen=True, slots=True)
class RouteRequest:
    start: TwinFrame
    goals: tuple[NavGoal, ...]
    policy: RoutePolicy = field(default_factory=RoutePolicy)
    profile_id: str = "CN-0.2"
    distance_since_fix_m: float = 0.0


@dataclass(frozen=True, slots=True)
class RoutePlan:
    map_key: MapKey
    overlay_version: int
    start_seq: int
    profile_id: str
    segments: tuple[RouteSegment, ...]
    goal_end_indices: tuple[int, ...]
    total_seconds: float
    distance_since_fix_m: float = 0.0
    anchors: tuple[PlannedFix, ...] = ()
    trajectory: tuple[TracePoint, ...] = ()
    calibrated: bool = False
    cost_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class Arrival:
    goal: NavGoal
    pose: TwinFrame
    last_fix: PositionFix | None
    error_cells: float
    is_safe_stand: bool


@dataclass(frozen=True, slots=True)
class CameraReceipt:
    receipt_id: int
    before_deg: float
    sent_dx: tuple[int, ...]
    profile_id: str
    requested_deg: float = 0.0
    completed: bool = True

    @property
    def net_dx(self) -> int:
        return sum(self.sent_dx)


class NavPlanError(RuntimeError):
    """Raised when route rehearsal fails due to stale state, blocked path, or invalid pose."""

    def __init__(self, code: str, target: CellId | None, detail: str = "") -> None:
        self.code = code
        self.target = target
        self.detail = detail
        super().__init__(f"{code}: {target} ({detail})" if detail else f"{code}: {target}")
