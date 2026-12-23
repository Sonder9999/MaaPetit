"""L2 combinations: detections within one observation and closed-loop actions.

``Observation`` is re-exported as the opaque handle L3 passes back to L2 detections.
"""

from maapetit.agent.next.l1 import Observation

from .album import (
    ALBUM_SECTIONS,
    GROUPED_PACES,
    PLAIN_PACES,
    AlbumSection,
    AlbumStrip,
    AlbumTab,
    AlbumTitle,
    AlbumVision,
    album_items,
)
from .backpack import (
    BAG_TABS,
    BagList,
    BagTab,
    BagVision,
    ScrollbarState,
    detect_row_phase,
    read_scrollbar,
    same_place,
)
from .cooking_catalog import CATALOG_TABS, PENDING, CatalogCard, CatalogPage, CookingCatalogVision
from .cooking_inventory import (
    Cell,
    CookingInventoryVision,
    DetectionFailed,
    PageCells,
    RankMatcher,
    StaleBudget,
    TrayNotEmpty,
)
from .cooking_free import FreeCookingVision, ResultPage, TraySlot
from .cooking_picker import IngredientPicker
from .cooking_resources import IngredientPictures, LivingItems, dish_icons, ingredient_pictures, living_items
from .cooking_stove import Batch, CookingStoveVision, Quantity
from .item_matching import ItemMatcher, Look, Match, match_external_icon
from .item_pictures import (
    QUALITY_NAMES,
    STAR_NONE,
    STAR_ONE,
    STAR_THREE,
    STAR_THREE_SHINY,
    STAR_TWO,
    ExternalTabTemplates,
    IconFeature,
    ItemPicture,
    album_picture,
    cell_picture,
    classify_quality,
    extract_icon_feature,
    load_external_tab_templates,
    load_pictures,
    pictures_for,
    read_star_rating,
    save_pictures,
)

__all__ = [
    "ALBUM_SECTIONS", "BAG_TABS", "CATALOG_TABS", "GROUPED_PACES", "PENDING", "PLAIN_PACES", "QUALITY_NAMES",
    "STAR_NONE", "STAR_ONE", "STAR_THREE", "STAR_THREE_SHINY", "STAR_TWO", "AlbumSection", "AlbumStrip", "AlbumTab",
    "AlbumTitle", "AlbumVision", "BagList", "BagTab", "BagVision", "Batch", "CatalogCard", "CatalogPage", "Cell",
    "CookingCatalogVision", "CookingInventoryVision", "CookingStoveVision", "DetectionFailed", "ExternalTabTemplates",
    "FreeCookingVision", "IconFeature", "IngredientPicker", "IngredientPictures", "ItemMatcher", "ItemPicture",
    "LivingItems", "Look", "Match", "Observation", "PageCells", "Quantity", "RankMatcher", "ResultPage",
    "ScrollbarState", "StaleBudget", "TrayNotEmpty", "TraySlot", "album_items", "album_picture", "cell_picture",
    "classify_quality", "detect_row_phase", "dish_icons", "extract_icon_feature", "ingredient_pictures",
    "living_items", "load_external_tab_templates", "load_pictures", "match_external_icon", "pictures_for",
    "read_scrollbar", "read_star_rating", "same_place", "save_pictures",
]
