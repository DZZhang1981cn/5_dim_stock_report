"""
fetch_stock_data.py
===================
自动从公开数据源（curl bypass Python requests 限制）抓取股票多维度数据。
对应规范：`~/.qwen/memories/feedback/per-stock-analysis-workflow.md` 数据来源兜底。

设计原理：
- 本机 Python `requests` 库被墙
- 但 curl 走系统原生 socket 不被拦
- → 用 subprocess.run(["curl", ...]) 绕开

用法：
    from fetch_stock_data import fetch_all
    data = fetch_all("600415")  # 600415 = 义乌小商品城
    # data 含 K 线 / 报价 / 财务（其他维度填 None）
"""
import json
import subprocess
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

CACHE_ROOT = Path("~/Desktop/AI工作/缓存/quant").expanduser()
CACHE_ROOT.mkdir(parents=True, exist_ok=True)


def _curl(url: str, referer: str = None, timeout: int = 15) -> tuple[int, str]:
    """curl 抓页面。返回 (http_code, body)。自动尝试 UTF-8 → GBK → latin1 解码。"""
    cmd = ["curl", "-s", "-L", "--max-time", str(timeout), "-w", "\n__HTTP__%{http_code}"]
    if referer:
        cmd += ["-H", f"Referer: {referer}"]
    cmd += ["-H", "User-Agent: Mozilla/5.0"]
    cmd.append(url)
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout + 5)
        body_bytes = r.stdout
        # 末尾是 __HTTP__<code>，剥掉
        if b"__HTTP__" in body_bytes:
            body_bytes, _, code_bytes = body_bytes.rpartition(b"__HTTP__")
            code = int(code_bytes.strip()) if code_bytes.strip().isdigit() else 0
        else:
            code = 0
        # 多编码尝试：UTF-8 (json/stock), GBK (Sina pages), latin1 (fallback)
        for enc in ('utf-8', 'gbk', 'gb18030', 'latin1'):
            try:
                return code, body_bytes.decode(enc).strip()
            except (UnicodeDecodeError, LookupError):
                continue
        return code, body_bytes.decode('utf-8', errors='replace').strip()
    except Exception as e:
        return 0, str(e)


def _safe_json(s: str) -> Optional[dict]:
    try: return json.loads(s)
    except: return None


# ====================================================================
# 维度 1: K 线（新浪）+ 实时报价（腾讯）
# ====================================================================
def fetch_index_change(index_code: str, days: int = 60) -> dict:
    """从腾讯拿指数 N 日涨幅（sh000001 上证 / sh000300 沪深300 / sz399006 创业板等）"""
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={index_code},day,,,80,qfq"
    code_h, body = _curl(url, referer=f"https://gu.qq.com/{index_code}", timeout=10)
    if code_h != 200:
        return {"_error": f"http {code_h}"}
    data = _safe_json(body)
    if not data or "data" not in data:
        return {"_error": "no data"}
    rows = (data["data"].get(index_code, {}).get("qfqday") or
            data["data"].get(index_code, {}).get("day") or [])
    if len(rows) < days + 1:
        return {"_error": f"insufficient rows ({len(rows)})"}
    last_close = float(rows[-1][2])
    last_open = float(rows[-1][1])
    prev_close = float(rows[-days-1][2])
    last_date = rows[-1][0]
    return {
        "index_code": index_code,
        "ret_Nd": round((last_close - prev_close) / prev_close * 100, 2),
        "ret_today": round((last_close - last_open) / last_open * 100, 2),
        "last_close": last_close,
        "as_of": last_date,
    }


# ====================================================================
def _fetch_tencent_kline(code: str) -> pd.DataFrame:
    """腾讯 K 线 - **带 Referer 才能通**。最多 640 天，含前复权。"""
    is_sh = code.startswith("6")
    market = "sh" if is_sh else "sz"
    symbol = f"{market}{code}"
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,,,640,qfq"
    code_h, body = _curl(url, referer=f"https://gu.qq.com/{symbol}", timeout=15)
    if code_h != 200:
        return pd.DataFrame()
    data = _safe_json(body)
    if not data or "data" not in data:
        return pd.DataFrame()
    rows = (data["data"].get(symbol, {}).get("qfqday") or
            data["data"].get(symbol, {}).get("day") or [])
    if not rows:
        return pd.DataFrame()
    # 腾讯 K 线返回：[date, open, close, high, low, volume] 或 7 列含 amount
    try:
        df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume", "amount"])
    except (ValueError, AssertionError):
        df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df.index.name = "Date"
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["volume"] = df["volume"] * 100
    # 规范化列名为 Title case，下游 (analyze_stock) 都用 'Close' / 'Volume' / 'High' / 'Low' / 'Open'
    df.columns = [c.capitalize() for c in df.columns]
    return df


def fetch_price(code: str) -> tuple[pd.DataFrame, dict]:
    """价格：腾讯 K 线（640 天，前复权）优先，新浪 200 天 fallback + 腾讯实时报价。"""
    is_sh = code.startswith("6")
    market = "sh" if is_sh else "sz"
    symbol = f"{market}{code}"

    # 1. K 线 - 腾讯优先
    df = _fetch_tencent_kline(code)
    if df.empty:
        # fallback 新浪 200 天
        sina_url = (
            f"http://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            f"CN_MarketData.getKLineData?symbol={symbol}&scale=240&ma=no&datalen=200"
        )
        code_k, body_k = _curl(sina_url, referer=f"http://finance.sina.com.cn/realstock/company/{symbol}/ncpv.shtml")
        if code_k == 200:
            data = _safe_json(body_k)
            if isinstance(data, list) and data:
                df = pd.DataFrame(data)
                df.columns = [c.lower() for c in df.columns]
                df["day"] = pd.to_datetime(df["day"])
                df = df.set_index("day").sort_index()
                df.index.name = "date"
                for c in ["open", "high", "low", "close", "volume"]:
                    if c in df.columns:
                        df[c] = pd.to_numeric(df[c], errors="coerce")
                # 统一列名为 Title case（与腾讯 K 线格式一致，下游依赖 Open/Close 等）
                df.columns = [c.capitalize() if c in ("open","high","low","close","volume","day","date") else c for c in df.columns]

    # 2. 腾讯实时报价 — 响应是 GBK 编码，**整段 GBK 解码**才能取中文名
    qt_url = f"http://qt.gtimg.cn/q={symbol}"
    code_q, body_q = _curl(qt_url, referer="https://stockapp.finance.qq.com/", timeout=10)
    quote = {}
    if code_q == 200 and "=" in body_q:
        try:
            # 编码成 bytes 再 GBK 解码（中文名）
            raw_bytes = body_q.encode('latin-1', errors='ignore')   # curl 默认输出转 latin1
            decoded = raw_bytes.decode('gbk', errors='replace')
        except Exception:
            decoded = body_q

        # 解析 v_sh600415="..." 一行
        match_line = decoded.split('"', 1)[1].rsplit('"', 1)[0] if '"' in decoded else ""
        parts = match_line.split('~')
        if len(parts) >= 47:
            try:
                quote = {
                    "name":      parts[1],
                    "code":      parts[2],
                    "current":   float(parts[3]) if parts[3] else None,
                    "prev_close":float(parts[4]) if parts[4] else None,
                    "open":      float(parts[5]) if parts[5] else None,
                    "volume_hand": parts[6],
                    "amount_yi": float(parts[37]) if parts[37] else None,
                    "change_pct":float(parts[32]) if parts[32] else None,
                    "pe":        float(parts[39]) if len(parts) > 39 and parts[39] else None,
                    "high":      float(parts[33]) if parts[33] else None,
                    "low":       float(parts[34]) if parts[34] else None,
                    "market_cap_yi": float(parts[44]) if len(parts) > 44 and parts[44] else None,
                    "as_of":     parts[30] if len(parts) > 30 else "",
                }
            except (ValueError, IndexError):
                pass

    return df, quote


# ====================================================================
# 公告 / 新闻（Sina 公告页，curl GBK 解码；最近 60 条）
# ====================================================================
def fetch_announcements(code: str, max_pages: int = 3, max_days: int = 30) -> list:
    """从新浪抓该股票最近 N 天的公告标题。

    Sina 公告页: `http://vip.stock.finance.sina.com.cn/corp/go.php/vCB_AllBulletin/stockid/<code>/Page/<n>.phtml`
    单页 ~10-20 条，按日期降序；多页拿更全的近期事件。
    """
    is_sh = code.startswith("6")
    sym_pre = "sh" if is_sh else "sz"
    is_sh = code.startswith("6")
    sym_pre = "sh" if is_sh else "sz"
    items = []
    seen = set()
    for pg in range(1, max_pages + 1):
        url = f"http://vip.stock.finance.sina.com.cn/corp/go.php/vCB_AllBulletin/stockid/{code}/Page/{pg}.phtml"
        code_h, body = _curl(url, referer=f"http://vip.stock.finance.sina.com.cn/corp/go.php/vCB_AllBulletin/stockid/{code}.phtml", timeout=12)
        if code_h != 200 or not body:
            break
        # Sina 返回 GBK 编码，用 GBK 解码
        try:
            html = body.encode('latin-1').decode('gbk', errors='replace')
        except Exception:
            html = body

        # Sina 公告的真实格式：`YYYY-MM-DD&nbsp;<a href=...>标题</a>` 之间用 <br> 分隔
        # 关键: 用 pattern 匹配 "日期+&nbsp;<a>...</a>"
        rows = re.findall(
            r"(\d{4}-\d{2}-\d{2})&nbsp;<a[^>]*href=['\"][^'\"]+['\"][^>]*>([^<]{6,120})</a>",
            html
        )

        if rows:
            for date, title in rows:
                title = title.strip()
                if title in seen or not title or len(title) < 6:
                    continue
                seen.add(title)
                items.append({"title": title, "date": date})
        else:
            # 兜底: 单独抓 <a> 文本（包括 GBK 编码导致 garbled 时）
            titles = re.findall(r"<a[^>]*>([^<]{10,120})</a>", html)
            for t in titles:
                t = t.strip()
                # GBK 解码出的真实中文字符常带方块/乱码
                if not t or t in seen:
                    continue
                if any(k in t for k in ['', '', '', '', '公告', '提示', '说明', '决议', '报告', '预案']):
                    seen.add(t)
                    items.append({"title": t, "date": ""})
        if len(items) >= 30:
            break

    # Filter by max_days if dates present
    from datetime import datetime, timedelta, timedelta
    cutoff = (datetime.now() - timedelta(days=max_days)).strftime("%Y-%m-%d")
    filtered = []
    for it in items:
        d = it.get("date", "")
        if not d or d >= cutoff:
            filtered.append(it)
    return filtered[:15]


def compute_proxy_industry_index(code: str) -> dict:
    """同业等权平均作为"行业代理指数"。返回 60/30/5 日涨跌 %。"""
    from fetch_stock_data import fetch_price  # 避免循环
    info = PEER_GROUPS.get(code)
    if not info:
        return {"_error": "no peer group"}
    peer_codes = [p[0] for p in info["peers"]]
    closes_list = []
    dates_ref = None
    for pc in peer_codes:
        df, _ = fetch_price(pc)
        if not df.empty and len(df) >= 60:
            closes_list.append(df["Close"])
            if dates_ref is None:
                dates_ref = df.index
    if not closes_list or dates_ref is None:
        return {"_error": "no peer data"}
    # 等权平均
    import pandas as pd
    peer_avg = pd.concat(closes_list, axis=1).mean(axis=1)
    last = float(peer_avg.iloc[-1])
    result = {}
    for d in [5, 30, 60]:
        if len(peer_avg) >= d:
            prev = float(peer_avg.iloc[-d])
            result[f"industry_proxy_ret_{d}d"] = round((last - prev) / prev * 100, 2)
    result["industry_proxy_label"] = "同业等权平均 (商业贸易·专业市场)"
    return result


def compute_volume_expansion(df) -> dict:
    """量能扩展速度：5/10/20/30/60 日均量 vs 当前 5 日均量，加速倍数。"""
    if df.empty or 'Volume' not in df.columns or len(df) < 60:
        return {}
    vol = df['Volume']
    last5_vol = vol.tail(5).mean()
    result = {}
    for d in [10, 20, 30, 60]:
        if len(vol) >= d:
            avg_v = vol.tail(d).head(d-5).mean()  # 取 d-5 到 d 这范围（避开最近5日）
            if avg_v > 0:
                result[f"vol_expansion_{d}d_vs_avg"] = round(last5_vol / avg_v, 2)
    return result


# ====================================================================
# 维度 2: 财务（东财 datacenter）
# ====================================================================
def fetch_financials(code: str) -> dict:
    """返回 ROE/毛利率/净利同比 等。"""
    is_sh = code.startswith("6")
    secucode = f"{code}.SH" if is_sh else f"{code}.SZ"
    url = (
        f"https://datacenter-web.eastmoney.com/api/data/v1/get?"
        f"reportName=RPT_F10_FINANCE_MAINFINADATA&columns=ALL"
        f"&filter=(SECUCODE%3D%22{secucode}%22)"
        f"&pageNumber=1&pageSize=20"
        f"&sortColumns=REPORT_DATE&sortTypes=-1"
    )
    http_c, body = _curl(url, referer="https://emweb.eastmoney.com")
    if http_c != 200: return {"_error": f"http {http_c}", "_raw": body[:500]}

    data = _safe_json(body)
    if not data or not data.get("result") or not data["result"].get("data"):
        return {"_error": "no data"}

    rows = data["result"]["data"]

    # 把最新一季的数据整理成 analyze_stock 期望的 schema
    latest = rows[0]
    name_abbr = latest.get("SECURITY_NAME_ABBR", "")
    single_q_roe = latest.get("ROEJQ") or 0
    # TTM 估算 = 单季度 ROE × 4（粗略，仅当 TTM 字段缺失时用）
    ttm_roe = single_q_roe * 4 if single_q_roe else None

    result = {
        "as_of_period": latest.get("REPORT_DATE_NAME", ""),
        "report_date":   latest.get("REPORT_DATE", ""),
        "roe_ttm":       round(ttm_roe, 2) if ttm_roe else None,
        "gross_margin_pct": latest.get("XSMLL"),       # 销售毛利率
        "net_margin_pct":   latest.get("XSJLL"),       # 销售净利率
        "revenue_yoy_pct":  latest.get("TOTALOPERATEREVETZ"),    # 营收同比
        "net_profit_yoy_pct": latest.get("PARENTNETPROFITTZ"),  # 净利同比
        "eps_ttm":          (latest.get("EPSJB") or 0) * 4 if latest.get("EPSJB") else None,  # 单季×4 估 TTM
        "pe_ttm":           None,  # 由 quote 部分补
        "extra": {
            "name_abbr": name_abbr,
            "quarter_roe": single_q_roe,
            "eps_quarter": latest.get("EPSJB"),
            "bps":         latest.get("BPS"),
            "asset_liab_ratio": latest.get("ZCFZL"),
            "operating_revenue_yi": (latest.get("TOTALOPERATEREVE") or 0) / 1e8,
            "operating_revenue_yoy": latest.get("YYZSRGDHBZC"),
            "ocf_yoy":  latest.get("KCFJCXSYJLRTZ"),  # 经营性净现金流同比
        },
    }

    # **新增**：全部历史季报（最多 20 季），用于画时间序列（**顶层字段**，不在 extra 里）
    result["_history"] = [
        {k: row.get(k) for k in ["REPORT_DATE", "REPORT_DATE_NAME",
                                   "ROEJQ", "XSMLL", "XSJLL",
                                   "YYZSRGDHBZC", "PARENTNETPROFITTZ",
                                   "TOTALOPERATEREVETZ"]}
        for row in rows
    ]

    return result


# ====================================================================
# 维度 3: 股东结构（东财 F10 Public endpoint - 已验证可通）
# ====================================================================
def fetch_shareholders(code: str) -> Optional[dict]:
    """
    东财 F10 ajax，**唯一一个公共可通的股东接口**。
    URL: https://emweb.eastmoney.com/PC_HSF10/ShareholderResearch/PageAjax?code={SH|SZ}{code}
    字段丰富：股东户数 50 期 / Top10 流通股东 / 流通概况 / 机构持股 / 基金持仓 / 十大股东
    """
    is_sh = code.startswith("6")
    sym = f"SH{code}" if is_sh else f"SZ{code}"
    url = f"https://emweb.eastmoney.com/PC_HSF10/ShareholderResearch/PageAjax?code={sym}"
    http_c, body = _curl(url, referer=f"https://emweb.eastmoney.com/PC_HSF10/ShareholderResearch/PageAjax?code={sym}")
    if http_c != 200:
        return {"_error": f"http {http_c}"}

    data = _safe_json(body)
    if not data:
        return {"_error": "json parse failed"}

    # 1. 股东户数趋势：取最新一期 + 上一期比，得到环比
    gdrs = data.get("gdrs", [])
    if not gdrs:
        return {"_error": "no gdrs (股东户数列不存在)"}

    # gdrs 按 END_DATE 倒序，第一条 = 最新季
    latest   = gdrs[0]
    previous = gdrs[1] if len(gdrs) > 1 else None

    count_current      = latest.get("HOLDER_TOTAL_NUM")
    count_change_qoq_pct = latest.get("TOTAL_NUM_RATIO")  # 这是环比 (但其实是 qoq 通常)
    avg_holding_per    = latest.get("AVG_FREE_SHARES")
    avg_holding_change = latest.get("AVG_FREESHARES_RATIO")  # 户均持股的环比变化 %

    # 2. Top10 持股集中度（东财 ltgf 字段直接给出 HOLD_NUM_RATIO = 67.02%）
    # 注意：HOLD_NUM_RATIO 是 Top10 持股 / 公司总股本，不是 / 流通股。这才是常用"集中度"。
    sdltgd = data.get("sdltgd", [])
    ltgf = data.get("ltgf", [{}])
    top10_ratio_sum = ltgf[0].get("HOLD_NUM_RATIO") if ltgf else None
    if top10_ratio_sum is not None:
        top10_ratio_sum = round(top10_ratio_sum, 2)
    else:
        # 兜底：从 sdltgd 累计 FREE_HOLDNUM_RATIO
        if sdltgd:
            s = sum((e.get("FREE_HOLDNUM_RATIO") or 0) for e in sdltgd)
            top10_ratio_sum = round(s, 2)

    # 3. 机构持仓
    jgcc = data.get("jgcc", [])
    org_total_ratio = sum(e.get("ALL_SHARES_RATIO") or 0 for e in jgcc) if jgcc else None

    # 4. 基金持仓 - 标记"是否被多基金重仓"（前 10 大基金汇总）
    jjcg = data.get("jjcg", [])
    funds_count = len(jjcg) if jjcg else 0
    funds_top5_ratio = 0.0
    funds_change_direction = "未知"
    if jjcg:
        # jjcg 含多个报告期，最近的在前。每期 10 个左右持仓
        latest_period = jjcg[0].get("REPORT_DATE", "")
        same_period_funds = [e for e in jjcg if e.get("REPORT_DATE") == latest_period]
        if same_period_funds:
            funds_top5_ratio = round(sum(e.get("TOTALSHARES_RATIO") or 0
                                          for e in same_period_funds[:5]), 2)
            funds_change_direction = "增仓" if any("增持" in (e.get("HOLDER_NAME", "") + str(e.get("HOLD_NUM_CHANGE")))
                                                   for e in same_period_funds) else \
                                    "减仓" if any("减持" in (e.get("HOLDER_NAME", "") + str(e.get("HOLD_NUM_CHANGE")))
                                                   for e in same_period_funds) else "持平"

    # 5. 机构持仓 - jgcc 4 条其实是同一日期的 4 类 ORG_TYPE（不是 4 期）：
    #    ORG_TYPE=00 全部机构, 01 基金, 03 社保, 07 其他机构 等
    #    总机构 = ORG_TYPE=00 一条
    jgcc = data.get("jgcc", [])
    org_total_ratio = None
    org_funds_ratio = None
    org_other_ratio = None
    org_orgs_count = None
    if jgcc:
        for e in jgcc:
            otype = e.get("ORG_TYPE")
            ratio = e.get("ALL_SHARES_RATIO") or 0
            count = e.get("TOTAL_ORG_NUM") or 0
            if otype == "00":  # 全部
                org_total_ratio = round(ratio, 2)
                org_orgs_count = count
            elif otype == "01":  # 基金
                org_funds_ratio = round(ratio, 2)
            elif otype == "07":  # 其他机构 / 战略股东
                org_other_ratio = round(ratio, 2)
    # jgcc 只有最新一期，没法算变化方向
    org_change_direction = "🟡 仅最新一期数据"

    # 6. 股东户数 50 期全收 + 趋势加速度判
    history_full = [
        {k: e.get(k) for k in ["END_DATE", "HOLDER_TOTAL_NUM", "TOTAL_NUM_RATIO"]}
        for e in gdrs
    ]
    accel_judgement = "数据不足"
    if len(history_full) >= 4:
        # 最近 4 季环比变化方向
        ratios = [e.get("TOTAL_NUM_RATIO") for e in history_full[:4] if e.get("TOTAL_NUM_RATIO") is not None]
        # 算加速度：3 - 2 vs 2 - 1
        if len(ratios) >= 3:
            delta_now  = ratios[0] - ratios[1]   # 最近季 vs 上一季
            delta_prev = ratios[1] - ratios[2]   # 上一季 vs 上上季
            # 户数比上升 = 分散；下降 = 集中
            if ratio_sign := (ratios[0] < ratios[1]):
                # 户数从 r1 降到 r0，越来越少 = 集中加速
                if ratios[0] < ratios[1] < ratios[2]:
                    accel_judgement = "**加速集中**（户数逐季减少）"
                else:
                    accel_judgement = "**减缓分散**（户数仍增但增速放缓）"
            else:
                if ratios[0] > ratios[1] > ratios[2]:
                    accel_judgement = "**加速分散**（户数逐季增加）"
                else:
                    accel_judgement = "**减缓集中**（户数仍减但减速）"

    return {
        "as_of_period":         latest.get("END_DATE", ""),
        "count_current":        int(count_current) if count_current else None,
        "count_change_qoq_pct": round(float(count_change_qoq_pct), 2) if count_change_qoq_pct else None,
        "avg_holding_per":      int(avg_holding_per) if avg_holding_per else None,
        "avg_holding_change_pct":round(float(avg_holding_change), 2) if avg_holding_change else None,
        "top10_holding_pct":    top10_ratio_sum if top10_ratio_sum else None,
        "org_institutional_pct": org_total_ratio if org_total_ratio else None,
        "org_funds_pct": org_funds_ratio if org_funds_ratio else None,
        "org_other_pct": org_other_ratio if org_other_ratio else None,
        "org_holders_count": org_orgs_count,
        "org_change_direction": org_change_direction,
        "funds_holding_count":  funds_count,
        "funds_top5_ratio":     funds_top5_ratio,
        "funds_change_direction": funds_change_direction,
        "history_full":         history_full,
        "history_quarters":     history_full[:6],
        "acceleration_judgement": accel_judgement,
        "_extra_top10":         [
            {"rank":  e.get("HOLDER_RANK"), "name": e.get("HOLDER_NAME"),
             "type":  e.get("HOLDER_TYPE"), "ratio": e.get("FREE_HOLDNUM_RATIO")}
            for e in sdltgd[:5]
        ] if sdltgd else [],
    }


# ====================================================================
# 同业对比 (行业 / 上下游) - 数据表驱动，按 code 选行业
# ====================================================================
PEER_GROUPS = {
    "600415": {
        "industry": "商业贸易 · 专业市场",
        "tagline": "义乌国际商贸城运营 + 商业地产 + 物业管理",
        "upstream_downstream": (
            "**上游**：建材（钢/玻璃/水泥）、物流仓储、土地资源、装修装饰\n"
            "**下游**：进出口贸易、外贸公司、消费品市场、电商平台\n"
            "**关联度**：地产景气度↑ → 商业地产估值↑；外贸景气度↑ → 市场摊位出租率↑、租金↑"
        ),
        "peers": [
            ("600655", "豫园股份"),   # 综合商业 + 地产
            ("600790", "轻纺城"),     # 同为专业市场 (浙江)
            ("002344", "海宁皮城"),   # 同为浙江专业市场
        ],
    },
}

# 板块简称映射（自动生成 173只 + 手动 20只）
SECTOR_ALIAS = {
    "000002": "房地产",
    "000858": "白酒",
    "002415": "安防",
    "300750": "新能源",
    "600036": "银行",
    "600519": "白酒",
    "600887": "食品饮料",
    "601012": "光伏",
    "601318": "保险",
    "000001": "银行",
    "000063": "通信",
    "000100": "IT设备",
    "000333": "家电",
    "000408": "有色",
    "000538": "医药",
    "000625": "汽车",
    "000651": "电力",
    "000708": "钢铁",
    "000776": "证券",
    "000783": "证券",
    "000786": "建材",
    "000963": "医药",
    "000977": "IT设备",
    "000983": "煤炭",
    "002007": "医药",
    "002027": "传媒",
    "002142": "银行",
    "002179": "电子",
    "002230": "通信",
    "002459": "IT设备",
    "002460": "新能源",
    "002466": "新能源",
    "002475": "通信",
    "002493": "石油",
    "002714": "农业",
    "002736": "证券",
    "002916": "电子",
    "300014": "新能源",
    "300122": "医药",
    "300274": "电子",
    "300316": "电力",
    "300347": "医药",
    "300394": "通信",
    "300433": "IT设备",
    "300442": "IT设备",
    "300628": "IT设备",
    "300760": "医药",
    "300763": "IT设备",
    "600000": "银行",
    "600010": "钢铁",
    "600015": "银行",
    "600016": "银行",
    "600019": "钢铁",
    "600025": "电力",
    "600028": "石油",
    "600030": "证券",
    "600048": "房地产",
    "600050": "通信",
    "600089": "电力",
    "600111": "有色",
    "600132": "食品饮料",
    "600150": "军工",
    "600161": "医药",
    "600183": "IT设备",
    "600188": "能源",
    "600196": "医药",
    "600276": "医药",
    "600309": "化工",
    "600346": "石油",
    "600362": "有色",
    "600406": "电力",
    "600415": "商贸",
    "600489": "有色",
    "600547": "有色",
    "600570": "电子",
    "600585": "建材",
    "600588": "IT设备",
    "600600": "食品饮料",
    "600660": "建材",
    "600690": "家电",
    "600703": "电子",
    "600754": "旅游",
    "600763": "医药",
    "600795": "电力",
    "600837": "证券",
    "600845": "软件",
    "600871": "石油",
    "600875": "电力",
    "600886": "电力",
    "600900": "电力",
    "600905": "能源",
    "600918": "证券",
    "600926": "银行",
    "600941": "通信",
    "600958": "证券",
    "600989": "能源",
    "600999": "证券",
    "601009": "银行",
    "601021": "军工",
    "601117": "化工",
    "601166": "银行",
    "601225": "煤炭",
    "601236": "证券",
    "601288": "银行",
    "601336": "保险",
    "601377": "证券",
    "601398": "银行",
    "601555": "证券",
    "601577": "银行",
    "601600": "有色",
    "601607": "医药",
    "601633": "汽车",
    "601658": "银行",
    "601668": "建筑",
    "601669": "电力",
    "601688": "证券",
    "601696": "证券",
    "601727": "电力",
    "601728": "电力",
    "601788": "证券",
    "601818": "银行",
    "601838": "银行",
    "601857": "石油",
    "601877": "电力",
    "601878": "证券",
    "601898": "能源",
    "601899": "有色",
    "601901": "证券",
    "601916": "银行",
    "601939": "银行",
    "601985": "电力",
    "601990": "证券",
    "601998": "银行",
    "603087": "医药",
    "603160": "IT设备",
    "603259": "医药",
    "603290": "半导体",
    "603345": "食品饮料",
    "603392": "医药",
    "603477": "农业",
    "603606": "电力",
    "603833": "建材",
    "603993": "有色",
    "605499": "食品饮料",
    "688005": "IT设备",
    "688008": "IT设备",
    "688041": "IT设备",
    "688065": "医药",
    "688072": "IT设备",
    "688169": "IT设备",
    "688180": "医药",
    "688183": "电子",
    "688187": "电力",
    "688188": "电子",
    "688220": "IT设备",
    "688223": "能源",
    "688248": "IT设备",
    "688249": "半导体",
    "688271": "医药",
    "688303": "能源",
    "688311": "电子",
    "688363": "医药",
    "688375": "电子",
    "688380": "半导体",
    "688385": "半导体",
    "688469": "半导体",
    "688484": "IT设备",
    "688498": "IT设备",
    "688538": "电子",
    "688548": "钢铁",
    "688567": "IT设备",
    "688608": "IT设备",
    "688617": "医药",
    "688629": "IT设备",
    "688639": "医药",
    "688667": "电力",
    "688696": "IT设备",
    "688702": "通信",
    "688717": "能源",
    "688778": "有色",
    "688779": "有色",
    "688798": "电子",
}

def get_sector(code: str) -> str:
    """获取股票板块名称"""
    if code in PEER_GROUPS:
        return PEER_GROUPS[code].get("industry", "").split("·")[0].strip()
    if code in SECTOR_ALIAS:
        return SECTOR_ALIAS[code]
    return ""


def fetch_sector_comparison(code: str, peer_count: int = 4) -> dict:
    """同行业对比：抓每只同业的关键 4 指标 + 多窗口涨幅 (5/30/60 日)。"""
    info = PEER_GROUPS.get(code)
    if not info:
        return {}

    rows = []
    peers = info["peers"][:peer_count]
    for peer_code, peer_name in peers:
        try:
            fin = fetch_financials(peer_code)
            roe = fin.get("roe_ttm") if fin.get("roe_ttm") is not None else 0
            pe  = fin.get("pe_ttm") if fin.get("pe_ttm") is not None else 0
            yoy = fin.get("net_profit_yoy_pct") if fin.get("net_profit_yoy_pct") is not None else 0
            df, _ = fetch_price(peer_code)
            ret_5d = ret_30d = ret_60d = 0
            if not df.empty:
                closes = df["Close"].values
                if len(closes) >= 5:   ret_5d  = (closes[-1] - closes[-5])  / closes[-5]  * 100
                if len(closes) >= 30:  ret_30d = (closes[-1] - closes[-30]) / closes[-30] * 100
                if len(closes) >= 60:  ret_60d = (closes[-1] - closes[-60]) / closes[-60] * 100
            rows.append({
                "code": peer_code, "name": peer_name,
                "roe": roe, "pe_ttm": pe, "yoy": yoy,
                "ret_5d":  round(ret_5d, 2),
                "ret_30d": round(ret_30d, 2),
                "ret_60d": round(ret_60d, 2),
            })
        except Exception as e:
            rows.append({"code": peer_code, "name": peer_name, "_error": str(e)})

    return {
        "industry": info["industry"],
        "tagline": info.get("tagline", ""),
        "upstream_downstream": info["upstream_downstream"],
        "peers": rows,
    }


# ====================================================================
# 主入口
# ====================================================================
def fetch_all(code: str) -> dict:
    """主入口：返回 analyze_stock 期望的 data dict。"""
    print(f"📡 自动抓 {code} 多维度数据 ...")

    df, quote = fetch_price(code)
    print(f"   价格 K 线: {len(df)} 天" if len(df) else "   价格 K 线: ❌")

    fin = fetch_financials(code)
    if "_error" not in fin:
        print(f"   财务: {fin.get('as_of_period', '?')}（ROE {fin.get('roe_ttm')}%）")
    else:
        print(f"   财务: ❌ {fin.get('_error', '')}")

    sh = fetch_shareholders(code)
    if sh and "_error" not in sh:
        print(f"   股东: {sh.get('as_of_period', '?')}（户数 {sh.get('count_current')}，Top10 {sh.get('top10_holding_pct')}%）")
    else:
        print(f"   股东: ❌ {sh.get('_error') if sh else '未抓'}")

    # 同业对比（含 3-4 个同行业票的 60 日涨跌）
    sec = fetch_sector_comparison(code) if code in PEER_GROUPS else {}
    if sec.get("peers"):
        print(f"   同业对比: {len(sec['peers'])} 个同业 + 上下游分析")

    # 把实时报价里的 PE / 当前价填到 financials
    if quote.get("pe"):
        fin["pe_ttm"] = quote["pe"]
    if quote.get("current") and "current_price" not in fin:
        fin["_current_price"] = quote["current"]

    # 把 K 线转成 price_data_text（CSV）
    price_csv = ""
    if not df.empty:
        price_csv = "date,open,high,low,close,volume\n"
        for d, row in df.iterrows():
            price_csv += f"{d.strftime('%Y-%m-%d')},{row['Open']},{row['High']},{row['Low']},{row['Close']},{int(row['Volume'])}\n"

    # 拼成 analyze_stock 的 input schema
    # 优先用腾讯的 name（带"义乌"），fallback 到东财的"小商品城"
    stock_name = quote.get("name", "") or fin.get("extra", {}).get("name_abbr", "") if "_error" not in fin else ""
    # 从财务数据里再兜一次（东财字段 SECURITY_NAME_ABBR）
    if not stock_name and "_error" not in fin and "extra" in fin:
        stock_name = fin["extra"].get("name_abbr", "")
    is_sh = code.startswith("6")
    market = "SH" if is_sh else "SZ"

    return {
        "code": code,
        "name": stock_name,
        "as_of": datetime.now().strftime("%Y-%m-%d"),
        "_quote": quote,
        "financials": {k: v for k, v in fin.items() if k != "_error"} if "_error" not in fin else None,
        "shareholders": {k: v for k, v in sh.items() if not k.startswith("_")} if sh and "_error" not in sh else None,
        "chip_distribution": {
            "current_price": quote.get("current"),
            "avg_cost": None,
            "concentration_90_pct": None,
        } if quote.get("current") else None,
        "fund_flow": None,               # API 暂时拿不到（自动抓接口要么 403 要么空）
        "price_data_text": price_csv,
        "_fetch_meta": {
            "kline_source": "新浪",
            "quote_source": "腾讯",
            "fin_source":   "东方财富 datacenter",
            "missing_dims": [k for k, v in {
                "shareholders": "东财 datacenter RPT_HOLDERNUM 表不存在 / 需要登录",
                "chip_distribution": "东财 RPT_CHIP_DIST 表不存在；公开 API 难拿",
                "fund_flow": "东财 datacenter 资金流接口返回空或权限不足",
            }.items() if v],
        },
    }


# ====================================================================
# 8. 情绪（个股新闻 30 天 + 简单情感）
# ====================================================================
# 中性 / 利好 / 利空 关键词
POSITIVE_KEYWORDS = [
    '上涨', '涨停', '突破', '增长', '盈利', '利好', '中标', '签约', '回购', '增持',
    '突破', '新高', '强劲', '增长', '上行', '订单', '合作', '扩张', '获批', '中标',
    '收益', '利好', '签约', '进入', '战略', '重点', '发展', '机会', '创新', '改善',
    '上行', '向好', '提升', '达成', '产能', '投入', '推进', '布局', '领先', '优势',
]
NEGATIVE_KEYWORDS = [
    '跌停', '下跌', '亏损', '下滑', '减少', '减持', '退出', '风险', '调查', '处罚',
    '诉讼', '纠纷', '违规', '警示', '问询', '关注函', '通报', '批评', '失信', '违约',
    '问题', '事故', '异常', '整改', '停牌', '终止', '失败', '退市', '风险', '利空',
    '立案', '调查', '滞涨', '走弱', '下行', '减产', '亏损', '问题', '争议', '风波',
    '下调', '降低', '撤回', '失败', '退', '疑', '减少', '亏',
]


def fetch_news_summary(code: str, days: int = 30) -> dict:
    """情绪（用 sina 个股公告 + 情感关键词分类）。

    注意：sina 个股新闻 API（feed.mix.sina.com.cn lid=2516）拿不到具体单股新闻（返回通用大杂烩）。
    改用 fetch_announcements 拉个股公告 → 标题做情感分析。
    """
    anns = fetch_announcements(code, max_pages=2, max_days=days)
    if not anns:
        return _empty_news()
    items = []
    positive = negative = neutral = 0
    cutoff_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    for a in anns:
        date_str = a.get("date", "")
        if date_str and date_str < cutoff_date:
            continue
        title = a.get("title", "")
        if not title:
            continue
        pos = sum(1 for w in POSITIVE_KEYWORDS if w in title)
        neg = sum(1 for w in NEGATIVE_KEYWORDS if w in title)
        if pos > neg:
            positive += 1
        elif neg > pos:
            negative += 1
        else:
            neutral += 1
        items.append({"date": date_str, "title": title[:80], "pos": pos, "neg": neg})
    total = positive + negative + neutral
    sentiment = (positive - negative) / max(total, 1) if total else 0
    return {
        "count": total,
        "positive": positive, "negative": negative, "neutral": neutral,
        "sentiment": round(sentiment, 3),
        "items": items[:10],
        "source": "sina 公告 + 情感关键词",
    }


def _empty_news():
    return {"count": 0, "positive": 0, "negative": 0, "neutral": 0, "sentiment": 0, "items": []}


# ====================================================================
# 9. 大盘环境（5 大指数 30 天表现）
# ====================================================================
MARKET_INDICES = [
    ("sh000300", "沪深300"),
    ("sh000001", "上证指数"),
    ("sz399001", "深证成指"),
    ("sz399006", "创业板指"),
    ("sz399987", "中证500"),
]


def fetch_market_context(days: int = 30) -> dict:
    """5 大指数 30 天表现 + 整体大盘状态。

    Returns:
        {"indices": [{name, ret_Nd, last_close}], "summary": "整体涨/跌 + 平均涨幅"}
    """
    indices = []
    for sym, name in MARKET_INDICES:
        df = fetch_sina_index(sym, datalen=days + 5)
        if df.empty or len(df) < days: continue
        last_close = float(df['close'].iloc[-1])
        prev_close = float(df['close'].iloc[-(days + 1)])
        ret_Nd = (last_close - prev_close) / prev_close * 100
        indices.append({"name": name, "code": sym, "ret_Nd": ret_Nd, "last_close": last_close})
    if not indices:
        return {"indices": [], "summary": "无大盘数据"}
    avg_ret = sum(i["ret_Nd"] for i in indices) / len(indices)
    up = sum(1 for i in indices if i["ret_Nd"] > 0)
    summary = (
        f"5 大指数 30 天 涨{up}/{len(indices)}，"
        f"平均 {avg_ret:+.2f}%"
    )
    return {"indices": indices, "summary": summary, "avg_ret": avg_ret,
            "n_up": up, "n_total": len(indices)}


# ====================================================================
# 10. 行业相对强弱（同 PEER_GROUPS 已有）
# ====================================================================
def fetch_industry_relative(code: str) -> dict:
    """同 PEER_GROUPS 中同行业的其他股票 30 天表现。
    跟这只股票对比 = 行业相对强弱（行业 α vs 行业 β）。
    """
    if code not in PEER_GROUPS:
        return {"peers": [], "summary": "无 PEER_GROUPS 配置"}
    info = PEER_GROUPS[code]
    peers_info = info.get("peers", [])
    if not peers_info:
        return {"peers": [], "summary": "无 peers"}
    peer_data = []
    target_ret = None
    # 拿这只股票 30 天
    df, _ = fetch_price(code)
    if not df.empty and len(df) >= 30:
        target_close = df['Close'].astype(float)
        target_ret = (float(target_close.iloc[-1]) - float(target_close.iloc[-31])) / float(target_close.iloc[-31]) * 100
    # 拿每只同业
    for pcode, pname in peers_info:
        pdf, _ = fetch_price(pcode)
        if pdf.empty or len(pdf) < 30: continue
        pclose = pdf['Close'].astype(float)
        if len(pclose) < 31: continue
        p_ret = (float(pclose.iloc[-1]) - float(pclose.iloc[-31])) / float(pclose.iloc[-31]) * 100
        peer_data.append({"code": pcode, "name": pname, "ret_30d": p_ret})
    if not peer_data:
        return {"peers": [], "summary": "无有效同业数据"}
    peer_avg = sum(p['ret_30d'] for p in peer_data) / len(peer_data)
    summary = f"同业 30 天 平均 {peer_avg:+.2f}%"
    if target_ret is not None:
        alpha = target_ret - peer_avg
        summary += f"；标的相对同业 {'alpha +' if alpha > 0 else 'beta -'}{alpha:.2f}%"
    return {
        "peers": peer_data,
        "summary": summary,
        "target_ret": target_ret,
        "peer_avg": peer_avg,
        "industry_name": info.get("industry", ""),
    }


# ====================================================================
# 11. sina 指数 K 线 (从 forecast_mc 借用，需要在 fetcher 里)
# ====================================================================
def fetch_sina_index(code: str, datalen: int = 600) -> pd.DataFrame:
    """从 sina 拉指数日线（沪深 300 / 上证 / 深证 / 创业板 / 中证 500 等）。"""
    url = (f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
           f"CN_MarketData.getKLineData?symbol={code}&scale=240&ma=no&datalen={datalen}")
    code_h, body = _curl(url, referer="https://finance.sina.com.cn", timeout=12)
    if code_h != 200:
        return pd.DataFrame()
    try:
        data = json.loads(body)
    except Exception:
        m = re.search(r'\(\s*(\[.*?\])\s*\)', body, re.DOTALL)
        if m: data = json.loads(m.group(1))
        else: return pd.DataFrame()
    if not isinstance(data, list) or not data:
        return pd.DataFrame()
    df = pd.DataFrame(data).rename(columns={'day': 'date'})
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date').sort_index()
    for c in ['open', 'high', 'low', 'close', 'volume']:
        if c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')
    return df.dropna()
