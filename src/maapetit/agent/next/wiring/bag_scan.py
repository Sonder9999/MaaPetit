"""Registers ``maapetit.next.bag_scan``."""

from __future__ import annotations

from maa.custom_action import CustomAction

from maapetit.agent.client_config import parse_custom_param
from maapetit.agent.next.l1 import runtime_adapter
from maapetit.agent.next.l2.backpack import BAG_TABS, BagVision
from maapetit.agent.next.l2.cooking_resources import living_items
from maapetit.agent.next.l2.item_pictures import load_external_tab_templates
from maapetit.agent.next.l3.backpack import BagMacros
from maapetit.agent.next.l4.bag_scan import bag_scan_task
from maapetit.agent.registration import agent_action


def assemble(context) -> BagMacros:
    datasets = {tab.key: load_external_tab_templates(tab.key) for tab in BAG_TABS}
    return BagMacros(BagVision(runtime_adapter.runtime_ops(context)), living_items(), datasets)


@agent_action("maapetit.next.bag_scan")
class BagScanAction(CustomAction):
    def run(self, context, argv):
        params = parse_custom_param(argv.custom_action_param, "背包扫描参数")
        return bag_scan_task(assemble(context), params)
