"""Tushare Pro + AKShare 数据源封装（A 股专业数据回退层）。

定位：作为 a_stock.py 的内部回退源。当 mootdx（通达信 TCP）与各直连 HTTP 源
失败、或数据本身有缺口（如北向仅当前快照、资金流仅 120 交易日窗口）时，由本模块
接管财务、股东、资金流、北向、股票列表、新闻等取数。

设计：
- 惰性初始化：仅在首次真正调用时才 import tushare / 建连；未安装或未配置 token
  时静默降级（available() 为 False），完全不影响现有直连源。
- 优雅降级：任何异常都吞掉并返回 None，由调用方决定回退策略（绝不冒泡打断主流程）。
- 轻量限频 + 内存缓存：避免触发 Tushare 积分接口的频率限制、减少重复取数。
- AKShare 免费兜底：Tushare 无 token / 积分不足时，部分能力可回落 AKShare（无需 token）。

配置：环境变量 TUSHARE_TOKEN（通常写在项目根 .env）。见 pyproject 的 [astock-data] extra。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# .env 加载（幂等）——直接 import 本模块时不依赖调用方已 load_dotenv
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv

    _ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    load_dotenv(os.path.join(_ROOT, ".env"), override=False)
except Exception:  # pragma: no cover - dotenv 缺失时静默跳过
    pass


# ---------------------------------------------------------------------------
# 状态与配置
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_pro = None
_init_attempted = False
_reason = "未初始化"
_last_call = 0.0

# Tushare 积分接口有每分钟调用上限；取一个保守的最小间隔，避免瞬时打爆触发限频。
_MIN_INTERVAL = float(os.environ.get("TUSHARE_MIN_INTERVAL", "0.15"))
# 进程内缓存，减少重复取数、节省积分。
_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_CACHE_TTL = float(os.environ.get("TUSHARE_CACHE_TTL", "3600"))


def _token() -> str:
    tok = os.environ.get("TUSHARE_TOKEN", "").strip()
    if tok:
        return tok
    try:
        from .config import get_config

        return str(get_config().get("tushare_token") or "").strip()
    except Exception:
        return ""


def _init_pro():
    """惰性初始化 Tushare pro_api。返回 client 或 None（并记录原因）。"""
    global _pro, _init_attempted, _reason
    if _init_attempted:
        return _pro
    with _lock:
        if _init_attempted:
            return _pro
        _init_attempted = True

        tok = _token()
        if not tok:
            _reason = "未配置 TUSHARE_TOKEN"
            logger.info("Tushare 未启用：%s", _reason)
            return None
        try:
            import tushare as ts
        except Exception as e:  # 未安装可选依赖
            _reason = f"未安装 tushare（{e}）"
            logger.info("Tushare 未启用：%s", _reason)
            return None
        try:
            ts.set_token(tok)
            _pro = ts.pro_api()
            _reason = "ok"
            logger.info("Tushare Pro 已启用")
        except Exception as e:
            _reason = f"初始化失败：{e}"
            logger.warning("Tushare 初始化失败：%s", e)
            _pro = None
        return _pro


def available() -> bool:
    """Tushare 是否可用（已安装且已配置 token 且初始化成功）。"""
    return _init_pro() is not None


def unavailable_reason() -> str:
    _init_pro()
    return _reason


def reset() -> None:
    """重置初始化状态（仅供测试 / 换 token 后重试）。"""
    global _pro, _init_attempted, _reason, _last_call
    with _lock:
        _pro = None
        _init_attempted = False
        _reason = "未初始化"
        _last_call = 0.0
        _CACHE.clear()


# ---------------------------------------------------------------------------
# 代码格式转换
# ---------------------------------------------------------------------------
def to_ts_code(code: str) -> str:
    """6 位 A 股代码 → Tushare ts_code（带交易所后缀）。"""
    s = str(code).strip().upper()
    if "." in s:
        return s
    s = "".join(ch for ch in s if ch.isdigit())
    if s.startswith(("60", "68", "9")):
        return s + ".SH"
    if s.startswith(("00", "30", "20")):
        return s + ".SZ"
    if s.startswith(("4", "8", "92")):
        return s + ".BJ"
    return s + (".SH" if s.startswith("6") else ".SZ")


def ts_code_to_symbol(ts_code: str) -> str:
    """ts_code（600461.SH）→ 6 位代码（600461）。"""
    return str(ts_code).split(".")[0]


# ---------------------------------------------------------------------------
# 统一调用封装
# ---------------------------------------------------------------------------
def call(
    endpoint: str,
    *,
    _retries: int = 2,
    _ttl: Optional[float] = None,
    **kwargs,
) -> Optional[pd.DataFrame]:
    """调用 Tushare 接口，返回 DataFrame；不可用或失败时返回 None。

    - 带最小间隔限频与内存缓存（key = endpoint + 排序后的参数）。
    - 命中限频类错误时按退避重试；其他错误记录 debug 日志并返回 None。
    """
    pro = _init_pro()
    if pro is None:
        return None

    key = endpoint + "|" + "|".join(f"{k}={kwargs[k]}" for k in sorted(kwargs))
    ttl = _CACHE_TTL if _ttl is None else _ttl
    hit = _CACHE.get(key)
    if hit is not None and time.time() - hit[0] < ttl:
        return hit[1]

    global _last_call
    for attempt in range(_retries + 1):
        gap = time.time() - _last_call
        if gap < _MIN_INTERVAL:
            time.sleep(_MIN_INTERVAL - gap)
        try:
            df = pro.query(endpoint, **kwargs)
            _last_call = time.time()
            if df is None:
                df = pd.DataFrame()
            _CACHE[key] = (time.time(), df)
            return df
        except Exception as e:
            _last_call = time.time()
            msg = str(e)
            if attempt < _retries and any(
                x in msg for x in ("频率", "每分钟", "过于频繁", "limit", "超过")
            ):
                time.sleep(1.5 * (attempt + 1))
                continue
            logger.debug("Tushare %s 调用失败：%s", endpoint, msg[:160])
            return None
    return None


# ---------------------------------------------------------------------------
# 高层接口（4 类能力）
# ---------------------------------------------------------------------------
def stock_basic() -> Optional[pd.DataFrame]:
    """全市场股票列表（替代 mootdx stocks）。字段含 code/name/industry/market/list_date。"""
    return call(
        "stock_basic",
        exchange="",
        list_status="L",
        fields="ts_code,symbol,name,area,industry,market,list_date",
        _ttl=24 * 3600,
    )


def daily(
    code: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """日线行情（OHLCV）。字段含 trade_date/open/high/low/close/pre_close/vol/amount。

    注意：Tushare daily 仅在交易日 17:00 后更新当天数据；盘中或收盘后未更新时，
    当天 K 线需走新浪/腾讯等实时源补充。
    vol 单位为手（1 手 = 100 股），amount 单位为千元。
    """
    kw = {"ts_code": to_ts_code(code)}
    if start_date:
        kw["start_date"] = start_date
    if end_date:
        kw["end_date"] = end_date
    if not start_date and not end_date:
        kw["start_date"] = _shift_days(-3 * 365)
        kw["end_date"] = _shift_days(0)
    return call("daily", **kw)


def daily_basic(
    code: str,
    trade_date: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """每日指标：PE/PB/总市值/流通市值/换手率/总股本/流通股本（按日期可取历史时点值）。"""
    kw = {"ts_code": to_ts_code(code)}
    if trade_date:
        kw["trade_date"] = trade_date
    if start_date:
        kw["start_date"] = start_date
    if end_date:
        kw["end_date"] = end_date
    if not trade_date and not start_date and not end_date:
        # 未给日期时取最近一段，保证有数据
        kw["start_date"] = _shift_days(-30)
        kw["end_date"] = _shift_days(0)
    return call("daily_basic", **kw)


def fina_indicator(
    code: str,
    period: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """财务指标：ROE / EPS / 每股净资产 / 毛利率 / 资产负债率等（季度）。"""
    kw = {"ts_code": to_ts_code(code)}
    if period:
        kw["period"] = period
    if start_date:
        kw["start_date"] = start_date
    if end_date:
        kw["end_date"] = end_date
    if not period and not start_date and not end_date:
        kw["start_date"] = _shift_days(-3 * 365)
        kw["end_date"] = _shift_days(0)
    return call("fina_indicator", **kw)


def moneyflow(
    code: str, start_date: str, end_date: str
) -> Optional[pd.DataFrame]:
    """个股资金流（按自然日，支持任意历史区间；解决东财 120 交易日窗口限制）。"""
    return call(
        "moneyflow",
        ts_code=to_ts_code(code),
        start_date=start_date,
        end_date=end_date,
    )


def moneyflow_hsgt(start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    """沪深港通资金流向（北向历史，解决本项目"仅当前快照"的缺口）。"""
    return call("moneyflow_hsgt", start_date=start_date, end_date=end_date)


def top10_holders(
    code: str, period: Optional[str] = None, start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """前十大股东（含持股数量 / 占比 / 报告期）。"""
    kw = {"ts_code": to_ts_code(code)}
    if period:
        kw["period"] = period
    if start_date:
        kw["start_date"] = start_date
    if end_date:
        kw["end_date"] = end_date
    return call("top10_holders", **kw)


def top10_floatholders(
    code: str, period: Optional[str] = None, start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """前十大流通股东。"""
    kw = {"ts_code": to_ts_code(code)}
    if period:
        kw["period"] = period
    if start_date:
        kw["start_date"] = start_date
    if end_date:
        kw["end_date"] = end_date
    return call("top10_floatholders", **kw)


def stk_holdertrade(
    code: str, start_date: str, end_date: str
) -> Optional[pd.DataFrame]:
    """股东增减持（大股东/董监高二级市场买卖）。"""
    return call(
        "stk_holdertrade",
        ts_code=to_ts_code(code),
        start_date=start_date,
        end_date=end_date,
    )


def news(src: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    """新闻快讯。src 例：sina / eastmoney / 10jqka。

    注意：news 接口积分门槛高于 5000（实测 5000 积分账号无权限，返回 None），
    故新闻优先走 AKShare 的 stock_news_em 与现有东财/新浪源，此函数仅作锦上添花。
    """
    return call(
        "news", src=src, start_date=start_date, end_date=end_date, _ttl=600
    )


def trade_cal(
    start_date: str, end_date: str, exchange: str = "SSE"
) -> Optional[pd.DataFrame]:
    """交易日历（免费接口）。"""
    return call(
        "trade_cal",
        exchange=exchange,
        start_date=start_date,
        end_date=end_date,
        _ttl=24 * 3600,
    )


def _shift_days(delta: int) -> str:
    from datetime import date, timedelta

    return (date.today() + timedelta(days=delta)).strftime("%Y%m%d")


# ---------------------------------------------------------------------------
# AKShare 免费兜底（无需 token；接口名随上游改版易变，全部防御式调用）
# ---------------------------------------------------------------------------
_ak = None
_ak_attempted = False


def _get_ak():
    global _ak, _ak_attempted
    if _ak_attempted:
        return _ak
    with _lock:
        if _ak_attempted:
            return _ak
        _ak_attempted = True
        try:
            import akshare as ak

            _ak = ak
            logger.info("AKShare 已启用（兜底源）")
        except Exception as e:
            logger.info("AKShare 未启用：%s", e)
            _ak = None
        return _ak


def ak_available() -> bool:
    return _get_ak() is not None


def ak_stock_code_name() -> Optional[pd.DataFrame]:
    """A 股代码-名称表（列：code, name）。"""
    ak = _get_ak()
    if ak is None:
        return None
    try:
        df = ak.stock_info_a_code_name()
        return df if df is not None and not df.empty else None
    except Exception as e:
        logger.debug("AKShare stock_info_a_code_name 失败：%s", str(e)[:120])
        return None


def ak_individual_fund_flow(code: str) -> Optional[pd.DataFrame]:
    """个股资金流历史（东财源，含主力/超大单/大单/中单/小单净额）。

    注意：akshare 1.20.45 起接口由 stock_individual_fund_flow 更名为
    stock_fund_flow_individual_hist_em（参数 symbol）。此处两者都尝试以兼容版本差异。
    """
    ak = _get_ak()
    if ak is None:
        return None
    market = "sh" if str(code).startswith("6") else "sz"
    for fn, kw in (
        ("stock_fund_flow_individual_hist_em", {"symbol": str(code)}),
        ("stock_individual_fund_flow", {"stock": str(code), "market": market}),
    ):
        func = getattr(ak, fn, None)
        if func is None:
            continue
        try:
            df = func(**kw)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            logger.debug("AKShare %s 失败：%s", fn, str(e)[:120])
    return None


def ak_northbound_hist() -> Optional[pd.DataFrame]:
    """北向资金历史（东财源）。"""
    ak = _get_ak()
    if ak is None:
        return None
    for fn, kw in (
        ("stock_hsgt_hist_em", {"symbol": "北向资金"}),
        ("stock_hsgt_north_net_flow_in_em", {"symbol": "北上"}),
    ):
        func = getattr(ak, fn, None)
        if func is None:
            continue
        try:
            df = func(**kw)
            if df is not None and not df.empty:
                return df
        except Exception as e:
            logger.debug("AKShare %s 失败：%s", fn, str(e)[:120])
    return None


def ak_financial_abstract(code: str) -> Optional[pd.DataFrame]:
    """财务摘要（关键指标：ROE/EPS/每股净资产等）。"""
    ak = _get_ak()
    if ak is None:
        return None
    try:
        df = ak.stock_financial_abstract(symbol=str(code))
        return df if df is not None and not df.empty else None
    except Exception as e:
        logger.debug("AKShare 财务摘要失败：%s", str(e)[:120])
        return None


def ak_stock_news(code: str, limit: int = 20) -> Optional[pd.DataFrame]:
    """个股新闻（东财源）。"""
    ak = _get_ak()
    if ak is None:
        return None
    try:
        df = ak.stock_news_em(symbol=str(code))
        if df is None or df.empty:
            return None
        return df.head(limit)
    except Exception as e:
        logger.debug("AKShare 个股新闻失败：%s", str(e)[:120])
        return None


def ak_industry_board() -> Optional[pd.DataFrame]:
    """行业板块行情（东财源，供 get_industry_comparison 在直连失败时兜底）。

    返回列通常含：板块名称/涨跌幅/上涨家数/下跌家数/领涨股票。与东财 push2
    同源，可靠性有限，仅在直连 push2 多次失败后作为最后一次尝试。
    """
    ak = _get_ak()
    if ak is None:
        return None
    for fn in ("stock_board_industry_name_em", "stock_board_industry_summary_ths"):
        func = getattr(ak, fn, None)
        if func is None:
            continue
        try:
            df = func()
            if df is not None and not df.empty:
                return df
        except Exception as e:
            logger.debug("AKShare %s 失败：%s", fn, str(e)[:120])
    return None

