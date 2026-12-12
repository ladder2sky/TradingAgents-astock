"""多空辩论路由回归测试。

bull/bear 研究员给每条发言加上本地化角色前缀（``多头研究员: ...`` /
``空头研究员: ...``）。``should_continue_debate`` 必须据此判定上一位发言者：
若仍用硬编码的英文 ``startswith("Bull")`` 判定，多头发言后将误判为「仍是多头」，
返回的节点名不在 Bull 边的 path_map 中，触发 ``KeyError: 'Bull Researcher'``。
"""

import pytest

from tradingagents.agents.utils.context import ROLE_PREFIXES
from tradingagents.graph.conditional_logic import ConditionalLogic


def _state(count: int, current_response: str) -> dict:
    return {
        "investment_debate_state": {
            "count": count,
            "current_response": current_response,
        }
    }


@pytest.mark.unit
class TestShouldContinueDebate:
    def test_initial_state_starts_with_bull(self):
        logic = ConditionalLogic(max_debate_rounds=1)
        assert logic.should_continue_debate(_state(0, "")) == "Bull Researcher"

    def test_after_bull_turn_goes_to_bear(self):
        logic = ConditionalLogic(max_debate_rounds=1)
        state = _state(1, f"{ROLE_PREFIXES['bull']}: 看好该股后市")
        assert logic.should_continue_debate(state) == "Bear Researcher"

    def test_after_bear_turn_goes_to_bull(self):
        logic = ConditionalLogic(max_debate_rounds=2)
        state = _state(2, f"{ROLE_PREFIXES['bear']}: 看空该股估值")
        assert logic.should_continue_debate(state) == "Bull Researcher"

    def test_round_limit_goes_to_research_manager(self):
        logic = ConditionalLogic(max_debate_rounds=1)
        state = _state(2, f"{ROLE_PREFIXES['bear']}: 看空该股估值")
        assert logic.should_continue_debate(state) == "Research Manager"
