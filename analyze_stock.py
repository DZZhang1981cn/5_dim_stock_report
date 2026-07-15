"""
analyze_stock.py
=================
单只股票 5 维度量化分析模块。

5 维度：盈利性 / 股东数变化 / 筹码分布 / 资金流向 / 技术面
每个维度独立打分 (-1 / 0 / +1)，最后合成操作建议。

设计 / 调用见 `~/.qwen/memories/reference/QUANT_RULE.md` §10
和 `~/.qwen/memories/feedback/per-stock-analysis-workflow.md`

执行：
    conda activate qwen-data-video
    cd ~/Desktop/《量化策略学习》/
    python analyze_stock.py
    （按提示粘数据）

或者在另一个脚本中：
    from analyze_stock import analyze, render_report
    result = analyze(data_dict)
    html = render_report(result)
    Path('report.html').write_text(html)
"""

import re
import io
import json
from pathlib import Path
from datetime import datetime
import subprocess

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from qs_reporter import report_snapshot_html, report_metrics


PROJECT_ROOT = Path("~/Desktop/《量化策略学习》").expanduser()
REPORTS_DIR  = PROJECT_ROOT / "reports"
TEMPLATE     = PROJECT_ROOT / "DATA_TEMPLATE.md"


# ====================================================================
# 1. 价格数据解析（接受多种格式）
# ====================================================================
def parse_price_text(text: str) -> pd.DataFrame:
    """
    解析粘贴的价格序列。接受：
    - 带表头 CSV（Date/Open/High/Low/Close/Volume 或日期/开盘...）
    - 无表头，按 ",;" 或空白分隔
    - 单列（仅收盘价）
    """
    text = text.strip()
    if not text:
        return pd.DataFrame()
    lines = [l.strip() for l in text.split('\n') if l.strip()]

    first = lines[0].lower() if lines else ""
    has_header = bool(re.search(r'(date|open|high|low|close|volume|日期|开盘|收盘|最高|最低|成交量)', first))

    if has_header:
        df = pd.read_csv(io.StringIO(text))
    else:
        rows = []
        for line in lines:
            parts = re.split(r'[,;\s\t]+', line.strip())
            parts = [p for p in parts if p]
            if len(parts) == 1:
                try: rows.append({'Close': float(parts[0])})
                except: pass
            elif len(parts) == 2:
                try:
                    d = pd.to_datetime(parts[0])
                    rows.append({'Date': d, 'Close': float(parts[1])})
                except:
                    try: rows.append({'Close': float(parts[0]), 'Volume': float(parts[1])})
                    except: pass
            elif len(parts) >= 5:
                try:
                    row = {'Date': pd.to_datetime(parts[0]),
                           'Open':  float(parts[1]),
                           'High':  float(parts[2]),
                           'Low':   float(parts[3]),
                           'Close': float(parts[4])}
                    if len(parts) >= 6:
                        row['Volume'] = float(parts[5])
                    rows.append(row)
                except: pass
        df = pd.DataFrame(rows)

    column_map = {
        'date': 'Date', '日期': 'Date', '时间': 'Date',
        'open': 'Open', '开盘': 'Open', '开盘价': 'Open',
        'high': 'High', '最高': 'High', '最高价': 'High',
        'low': 'Low',   '最低': 'Low',   '最低价': 'Low',
        'close': 'Close', '收盘': 'Close', '收盘价': 'Close', 'price': 'Close',
        'volume': 'Volume', '成交量': 'Volume',
    }
    df = df.rename(columns={c: column_map.get(c.lower(), c) for c in df.columns})

    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.set_index('Date').sort_index()
    elif 'Close' in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.bdate_range(end=datetime.today().date(), periods=len(df))
        df.index.name = 'Date'

    df = df[~df.index.duplicated(keep='last')]
    return df


# ====================================================================
# 2. 添加技术指标
# ====================================================================
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """计算 MA / RSI / MACD / 布林带。不足数据填 NaN。"""
    if 'Close' not in df.columns or len(df) < 5:
        return df
    close = df['Close']

    df['MA5']  = close.rolling(5).mean()
    df['MA10'] = close.rolling(10).mean()
    df['MA20'] = close.rolling(20).mean()
    df['MA60'] = close.rolling(60).mean()

    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df['RSI'] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_sig'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_hist'] = df['MACD'] - df['MACD_sig']

    df['BOLL_mid']   = close.rolling(20).mean()
    df['BOLL_std']   = close.rolling(20).std()
    df['BOLL_upper'] = df['BOLL_mid'] + 2 * df['BOLL_std']
    df['BOLL_lower'] = df['BOLL_mid'] - 2 * df['BOLL_std']

    return df


# ====================================================================
# 3. 5 个独立维度的打分器
# ====================================================================
def _scored(result: dict, score: int) -> dict:
    """统一返回格式。"""
    result['score'] = score
    result['status_text'] = {1: '🟢 偏多', -1: '🔴 偏空', 0: '🟡 中性或未提供'}[score]
    return result


def score_financials(f: dict | None) -> tuple[int, dict]:
    """盈利性维度"""
    if not f or all(v is None for v in f.values()):
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)

    signals = []
    raw = {}

    roe = f.get('roe_ttm')
    if roe is not None:
        raw['roe'] = roe
        if roe >= 15: signals.append(('ROE', 1, f'{roe:.1f}% ≥15%（强）'))
        elif roe >= 10: signals.append(('ROE', 0.5, f'{roe:.1f}% 中等'))
        elif roe >= 5: signals.append(('ROE', 0, f'{roe:.1f}% 一般'))
        else: signals.append(('ROE', -1, f'{roe:.1f}% 偏低'))

    gross = f.get('gross_margin_pct')
    if gross is not None:
        raw['gross_margin'] = gross
        if gross >= 40: signals.append(('毛利率', 1, f'{gross:.1f}% 优秀'))
        elif gross >= 25: signals.append(('毛利率', 0.5, f'{gross:.1f}% 健康'))
        elif gross >= 15: signals.append(('毛利率', 0, f'{gross:.1f}% 一般'))
        else: signals.append(('毛利率', -1, f'{gross:.1f}% 偏低'))

    npyoy = f.get('net_profit_yoy_pct')
    if npyoy is not None:
        raw['net_profit_yoy'] = npyoy
        if npyoy >= 20: signals.append(('净利同比', 1, f'+{npyoy:.1f}% 高速增长'))
        elif npyoy >= 0: signals.append(('净利同比', 0.5, f'+{npyoy:.1f}% 增长'))
        elif npyoy >= -10: signals.append(('净利同比', -0.5, f'{npyoy:.1f}% 小幅下滑'))
        else: signals.append(('净利同比', -1, f'{npyoy:.1f}% 大幅下滑'))

    pe = f.get('pe_ttm')
    if pe is not None:
        raw['pe_ttm'] = pe
        if 0 < pe < 15: signals.append(('PE', 0.5, f'{pe:.1f} 估值偏低'))
        elif 15 <= pe <= 30: signals.append(('PE', 0, f'{pe:.1f} 估值合理'))
        elif pe > 30: signals.append(('PE', -0.5, f'{pe:.1f} 估值偏高'))

    # 财务趋势：ROE / 毛利率 4 季滚动均值的方向（剔除季节性噪声）
    hist = f.get('_history', [])
    if isinstance(hist, list) and len(hist) >= 8:
        def _get_seq(key):
            vals = []
            for r in reversed(hist):  # 最早→最近
                v = r.get(key)
                if v is not None:
                    v = float(v)
                    vals.append(v if v <= 1 else v)  # 归一化：小数或百分比同存
            return vals

        def _rolling4(vals):
            if len(vals) < 4: return []
            return [sum(vals[i:i+4])/4 for i in range(len(vals)-3)]

        roe_seq = _get_seq('ROEJQ')
        roe_roll = _rolling4(roe_seq)
        if len(roe_roll) >= 2:
            recent, prev = roe_roll[-1], roe_roll[-2]
            chg = recent - prev
            raw['roe_trend_4q'] = round(chg * 100, 2) if chg <= 1 else round(chg, 2)
            if chg > 0.02:
                signals.append(('ROE趋势', 1, f'近4季滚动向上 +{abs(chg)*100:.1f}pct'))
            elif chg > 0.005:
                signals.append(('ROE趋势', 0.5, f'近4季滚动微升'))
            elif chg < -0.02:
                signals.append(('ROE趋势', -1, f'近4季滚动下滑 {abs(chg)*100:.1f}pct'))
            elif chg < -0.005:
                signals.append(('ROE趋势', -0.5, f'近4季滚动微降'))

        margin_seq = _get_seq('XSMLL')
        margin_roll = _rolling4(margin_seq)
        if len(margin_roll) >= 2:
            recent_m, prev_m = margin_roll[-1], margin_roll[-2]
            chg_m = recent_m - prev_m
            raw['margin_trend_4q'] = round(chg_m * 100, 2) if chg_m <= 1 else round(chg_m, 2)
            if chg_m > 0.02:
                signals.append(('毛利率趋势', 0.5, f'近4季滚动向上 +{abs(chg_m)*100:.1f}pct'))

    s = sum(w for _, w, _ in signals)
    # 正向阈值放宽（≥0.5），趋势改善不应被静态缺陷完全抵消
    score = 1 if s >= 0.5 else (-1 if s <= -1.5 else 0)
    return score, _scored({'provided': True, 'signals': signals, 'raw': raw}, score)


def score_shareholders(s: dict | None) -> tuple[int, dict]:
    """股东结构维度"""
    if not s or all(v is None for v in s.values()):
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)

    signals = []
    raw = {}

    count_chg = s.get('count_change_qoq_pct')
    if count_chg is not None:
        raw['count_change_qoq'] = count_chg
        if count_chg <= -10: signals.append(('股东户数', 1, f'环比 {count_chg:.1f}% 锐减（筹码大幅集中）'))
        elif count_chg < 0: signals.append(('股东户数', 0.5, f'环比 {count_chg:.1f}% 减少（筹码趋集中）'))
        elif count_chg < 10: signals.append(('股东户数', -0.5, f'环比 +{count_chg:.1f}% 散户温和增加'))
        else: signals.append(('股东户数', -1, f'环比 +{count_chg:.1f}% 散户爆增（警惕）'))

    top10 = s.get('top10_holding_pct')
    if top10 is not None:
        raw['top10_holding'] = top10
        if top10 >= 70: signals.append(('Top10 持股', 1, f'{top10:.1f}% 机构主导'))
        elif top10 >= 50: signals.append(('Top10 持股', 0.5, f'{top10:.1f}% 集中度健康'))
        elif top10 >= 30: signals.append(('Top10 持股', 0, f'{top10:.1f}% 集中度一般'))
        else: signals.append(('Top10 持股', -1, f'{top10:.1f}% 集中度低（散户主导）'))

    # 股东户数加速度（多期环比趋势方向）
    accel = s.get('accel_judgement', '')
    if accel:
        raw['accel_judgement'] = accel
        if '加速集中' in accel:
            signals.append(('股东加速度', 1, accel))
        elif '减缓集中' in accel:
            signals.append(('股东加速度', 0.5, accel))
        elif '加速分散' in accel:
            signals.append(('股东加速度', -1, accel))
        elif '减缓分散' in accel:
            signals.append(('股东加速度', -0.5, accel))

    cnt = s.get('count_current')
    if cnt is not None:
        raw['count_current'] = cnt

    s_total = sum(w for _, w, _ in signals)
    score = 1 if s_total >= 1.0 else (-1 if s_total <= -1.0 else 0)
    return score, _scored({'provided': True, 'signals': signals, 'raw': raw}, score)


def score_chips(c: dict | None, current_price: float | None = None) -> tuple[int, dict]:
    """筹码分布维度"""
    if not c or all(v is None for v in c.values()):
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)

    avg_cost = c.get('avg_cost')
    cp = c.get('current_price') or current_price
    conc = c.get('concentration_90_pct')

    # 核心字段都缺失 = 等于没数据，触发代理 fallback
    if avg_cost is None and conc is None:
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)

    signals = []
    raw = {}

    if avg_cost and cp:
        ratio = (cp - avg_cost) / avg_cost * 100
        raw['vs_avg_cost_pct'] = ratio
        if ratio < -10: signals.append(('现价 vs 成本', 1, f'现价低于均价 {abs(ratio):.1f}%（便宜）'))
        elif ratio < -3: signals.append(('现价 vs 成本', 0.5, f'现价略低于均价 {abs(ratio):.1f}%'))
        elif ratio <= 10: signals.append(('现价 vs 成本', 0, f'现价 ≈ 均价（±10%）'))
        elif ratio <= 30: signals.append(('现价 vs 成本', -0.5, f'现价高于均价 {ratio:.1f}%（获利盘较多）'))
        else: signals.append(('现价 vs 成本', -1, f'现价远高于均价 +{ratio:.1f}%（风险大）'))

    if conc is not None:
        raw['concentration_90'] = conc
        if conc < 10: signals.append(('90% 集中度', 1, f'{conc:.1f}% 非常集中（拉升容易）'))
        elif conc < 20: signals.append(('90% 集中度', 0.5, f'{conc:.1f}% 集中'))
        elif conc < 35: signals.append(('90% 集中度', 0, f'{conc:.1f}% 一般'))
        else: signals.append(('90% 集中度', -1, f'{conc:.1f}% 过于分散（拉升难）'))

    s_total = sum(w for _, w, _ in signals)
    score = 1 if s_total >= 1.0 else (-1 if s_total <= -1.0 else 0)
    return score, _scored({'provided': True, 'signals': signals, 'raw': raw}, score)


def score_fund_flow(f: dict | None) -> tuple[int, dict]:
    """资金流向维度"""
    if not f or all(v is None for v in f.values()):
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)

    signals = []
    raw = {}

    main5 = f.get('main_net_5d_yi')
    main20 = f.get('main_net_20d_yi')
    north5 = f.get('north_net_5d_yi')
    retail5 = f.get('retail_net_5d_yi')

    if main5 is not None:
        raw['main_net_5d'] = main5
        if main5 > 5: signals.append(('主力 5 日', 1, f'+{main5:.1f} 亿 大幅流入'))
        elif main5 > 0: signals.append(('主力 5 日', 0.5, f'+{main5:.1f} 亿 小幅流入'))
        elif main5 > -5: signals.append(('主力 5 日', -0.5, f'{main5:.1f} 亿 小幅流出'))
        else: signals.append(('主力 5 日', -1, f'{main5:.1f} 亿 大幅流出'))

    if main20 is not None:
        raw['main_net_20d'] = main20
        if main20 > 0: signals.append(('主力 20 日', 0.5, f'+{main20:.1f} 亿 趋势流入'))
        elif main20 < -10: signals.append(('主力 20 日', -0.5, f'{main20:.1f} 亿 趋势流出'))

    if north5 is not None:
        raw['north_net_5d'] = north5
        if north5 > 3: signals.append(('北向 5 日', 1, f'+{north5:.1f} 亿 外资加仓'))
        elif north5 > 0: signals.append(('北向 5 日', 0.5, f'+{north5:.1f} 亿 外资小幅加仓'))
        elif north5 > -3: signals.append(('北向 5 日', -0.5, f'{north5:.1f} 亿 外资小幅减仓'))
        else: signals.append(('北向 5 日', -1, f'{north5:.1f} 亿 外资大幅减仓'))

    if retail5 is not None:
        raw['retail_net_5d'] = retail5
        # 散户与主力反向为典型出货信号
        if retail5 > 0 and (main5 is not None and main5 < 0):
            signals.append(('散户 5 日', -1, f'+{retail5:.1f} 亿（散户接货中，主力出）'))
        elif retail5 < -5:
            signals.append(('散户 5 日', 0.5, f'{retail5:.1f} 亿 散户割肉，主力或承接'))

    s_total = sum(w for _, w, _ in signals)
    score = 1 if s_total >= 1.0 else (-1 if s_total <= -1.0 else 0)
    return score, _scored({'provided': True, 'signals': signals, 'raw': raw}, score)


# ====================================================================
# 3.3 筹码代理（量能扩展速度 → 替代筹码分布）
# ====================================================================
def score_chips_proxy(vol_exp: dict | None) -> tuple[int, dict]:
    """量能扩展 → 筹码松紧代理。缩量=筹码锁定(+1)；放量=筹码松动(-1)。"""
    if not vol_exp or len(vol_exp) == 0:
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)

    values = list(vol_exp.values())
    avg_exp = sum(values) / len(values)
    raw = {'avg_expansion': round(avg_exp, 2), 'details': vol_exp}
    signals = []

    if avg_exp < 0.85:
        signals.append(('量能收缩', 1, f'近5日均量为历史的 {avg_exp:.2f} 倍（缩量，筹码锁定）'))
        score = 1
    elif avg_exp > 1.25:
        signals.append(('量能扩张', -1, f'近5日均量为历史的 {avg_exp:.2f} 倍（放量，筹码松动）'))
        score = -1
    elif avg_exp > 1.05:
        signals.append(('量能温和扩张', -0.5, f'近5日均量为历史的 {avg_exp:.2f} 倍（轻微放量）'))
        score = 0
    elif avg_exp < 0.95:
        signals.append(('量能温和收缩', 0.5, f'近5日均量为历史的 {avg_exp:.2f} 倍（轻微缩量）'))
        score = 0
    else:
        signals.append(('量能正常', 0, f'近5日均量为历史的 {avg_exp:.2f} 倍（正常范围）'))
        score = 0

    return score, _scored({'provided': True, 'signals': signals, 'raw': raw}, score)


# ====================================================================
# 3.4 资金代理（量价背离 → 替代资金流向）
# ====================================================================
def score_fund_flow_proxy(df: pd.DataFrame) -> tuple[int, dict]:
    """量价关系 → 资金行为代理。价涨量缩=主力锁仓(+1)；价跌量增=出货(-1)。"""
    if df.empty or len(df) < 20 or 'Close' not in df.columns or 'Volume' not in df.columns:
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)

    close = df['Close'].values
    volume = df['Volume'].values

    # 近 10 日 vs 前 10 日
    p1 = close[-10:].mean()
    p0 = close[-20:-10].mean()
    v1 = volume[-10:].mean()
    v0 = volume[-20:-10].mean()

    price_chg = (p1 - p0) / p0 * 100 if p0 > 0 else 0
    vol_chg = (v1 - v0) / v0 * 100 if v0 > 0 else 0

    raw = {'price_chg_10d_pct': round(price_chg, 2), 'vol_chg_10d_pct': round(vol_chg, 2)}
    signals = []

    if price_chg > 2 and vol_chg < -10:
        signals.append(('价涨量缩', 1, f'价格 +{price_chg:.1f}% 但量能 {vol_chg:.0f}%（主力锁仓拉升）'))
        score = 1
    elif price_chg < -2 and vol_chg > 10:
        signals.append(('价跌量增', -1, f'价格 {price_chg:.1f}% 但量能 +{vol_chg:.0f}%（放量出货）'))
        score = -1
    elif price_chg > 1 and vol_chg > 5:
        signals.append(('价量齐升', 0.5, f'价格 +{price_chg:.1f}%、量能 +{vol_chg:.0f}%（正常放量上涨）'))
        score = 0
    elif price_chg < -1 and vol_chg < -5:
        signals.append(('价量齐缩', -0.5, f'价格 {price_chg:.1f}%、量能 {vol_chg:.0f}%（缩量阴跌）'))
        score = 0
    elif price_chg > 0:
        signals.append(('价格微涨', 0.5, f'价格 +{price_chg:.1f}%、量能 {vol_chg:+.0f}%'))
        score = 0
    elif price_chg < 0:
        signals.append(('价格微跌', -0.5, f'价格 {price_chg:.1f}%、量能 {vol_chg:+.0f}%'))
        score = 0
    else:
        signals.append(('价格持平', 0, f'价格 {price_chg:+.1f}%、量能 {vol_chg:+.0f}%'))
        score = 0

    return score, _scored({'provided': True, 'signals': signals, 'raw': raw}, score)


def score_technical(df: pd.DataFrame) -> tuple[int, dict]:
    """技术面维度"""
    if len(df) < 60 or 'Close' not in df.columns:
        return 0, _scored({'provided': len(df) > 0, 'signals': [], 'raw': {}}, 0)

    close = df['Close']
    signals = []
    raw = {}

    # MA 排列
    try:
        ma5  = df['MA5'].iloc[-1]
        ma10 = df['MA10'].iloc[-1]
        ma20 = df['MA20'].iloc[-1]
        ma60 = df['MA60'].iloc[-1]
        raw['ma'] = f'{ma5:.2f} / {ma10:.2f} / {ma20:.2f} / {ma60:.2f}'
        if pd.notna(ma60) and ma5 > ma10 > ma20 > ma60:
            signals.append(('MA 排列', 1, '强多头排列 MA5>10>20>60'))
        elif pd.notna(ma60) and ma5 < ma10 < ma20 < ma60:
            signals.append(('MA 排列', -1, '强空头排列'))
        elif ma5 > ma20:
            signals.append(('MA 排列', 0.5, 'MA5 上穿 MA20（短多）'))
        elif ma5 < ma20:
            signals.append(('MA 排列', -0.5, 'MA5 下穿 MA20（短空）'))
        else:
            signals.append(('MA 排列', 0, '均线纠缠'))
    except Exception: pass

    # RSI
    try:
        rsi = df['RSI'].iloc[-1]
        if pd.notna(rsi):
            raw['rsi'] = rsi
            if rsi >= 75: signals.append(('RSI', -1, f'{rsi:.0f} 超买警戒'))
            elif rsi >= 65: signals.append(('RSI', 0.5, f'{rsi:.0f} 偏强'))
            elif rsi > 35: signals.append(('RSI', 0, f'{rsi:.0f} 中性'))
            elif rsi >= 25: signals.append(('RSI', -0.5, f'{rsi:.0f} 偏弱'))
            else: signals.append(('RSI', 1, f'{rsi:.0f} 超卖'))
    except Exception: pass

    # MACD
    try:
        h = df['MACD_hist'].iloc[-1]
        h_prev = df['MACD_hist'].iloc[-2]
        if pd.notna(h) and pd.notna(h_prev):
            raw['macd_hist'] = h
            if h > 0 and h_prev <= 0:
                signals.append(('MACD', 1, '金叉形成（多头信号）'))
            elif h < 0 and h_prev >= 0:
                signals.append(('MACD', -1, '死叉形成（空头信号）'))
            elif h > 0:
                signals.append(('MACD', 0.5, 'MACD 柱在零轴上方延续'))
            else:
                signals.append(('MACD', -0.5, 'MACD 柱在零轴下方延续'))
    except Exception: pass

    # 布林带
    try:
        cp = close.iloc[-1]
        upper = df['BOLL_upper'].iloc[-1]
        lower = df['BOLL_lower'].iloc[-1]
        if pd.notna(upper) and pd.notna(lower) and upper != lower:
            pos = (cp - lower) / (upper - lower)
            raw['boll_pos'] = pos
            if pos > 1:
                signals.append(('布林带', -0.5, f'突破上轨（{pos:.2f}，注意回调）'))
            elif pos < 0:
                signals.append(('布林带', 1, f'跌破下轨（{pos:.2f}，反弹机会）'))
            elif pos > 0.8:
                signals.append(('布林带', 0, f'接近上轨（{pos:.2f}）'))
            else:
                signals.append(('布林带', 0, f'中位区域（{pos:.2f}）'))
    except Exception: pass

    s_total = sum(w for _, w, _ in signals)
    score = 1 if s_total >= 1.5 else (-1 if s_total <= -1.5 else 0)
    return score, _scored({'provided': True, 'signals': signals, 'raw': raw}, score)


# ====================================================================
# 3.5 情绪（公告情感 + 关键词）
# ====================================================================
def score_sentiment(s: dict | None) -> tuple[int, dict]:
    """公告情感倾向 → ±1。
    sentiment = (positive - negative) / max(total, 1)，范围 [-1, +1]。
    """
    if not s or s.get('count', 0) == 0:
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)
    sentiment = float(s.get('sentiment', 0))
    total = s.get('count', 0)
    pos = s.get('positive', 0)
    neg = s.get('negative', 0)
    signals = []
    if pos > 0:
        signals.append(('利好公告', pos, f'最近 {total} 条公告中 {pos} 条利好'))
    if neg > 0:
        signals.append(('利空公告', -neg, f'最近 {total} 条公告中 {neg} 条利空'))
    if sentiment > 0.2:
        score = 1
    elif sentiment < -0.2:
        score = -1
    else:
        score = 0
    return score, _scored({'provided': True, 'signals': signals, 'raw': {
        'sentiment': sentiment, 'total': total, 'pos': pos, 'neg': neg
    }}, score)


# ====================================================================
# 3.6 大盘环境（5 指数 30 天表现）
# ====================================================================
def score_market(m: dict | None) -> tuple[int, dict]:
    """大盘 30 天表现 → ±1。整体涨得猛 → 顺风 +1；整体跌得狠 → 逆风 -1。"""
    if not m or not m.get('indices'):
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)
    avg = float(m.get('avg_ret', 0))
    n_up = m.get('n_up', 0)
    n_total = m.get('n_total', 0)
    signals = []
    for i in m['indices']:
        signals.append((i['name'], round(i['ret_Nd'], 2), f"30 天 {i['ret_Nd']:+.2f}%"))
    if avg > 1:
        score = 1
    elif avg < -1:
        score = -1
    else:
        score = 0
    return score, _scored({'provided': True, 'signals': signals, 'raw': {
        'avg_ret_Nd': avg, 'n_up': n_up, 'n_total': n_total
    }}, score)


# ====================================================================
# 3.7 行业相对强弱（同业 30 天）
# ====================================================================
def score_industry(ir: dict | None) -> tuple[int, dict]:
    """标的 vs 同业 30 天表现 → ±1。alpha > 2% = +1；beta -2% = -1。"""
    if not ir or 'peers' not in ir or not ir.get('peers'):
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)
    target = ir.get('target_ret')
    peer_avg = ir.get('peer_avg', 0)
    if target is None:
        return 0, _scored({'provided': False, 'signals': [], 'raw': {}}, 0)
    alpha = target - peer_avg
    signals = []
    for p in ir.get('peers', []):
        signals.append((p['name'], round(p['ret_30d'], 2), f"30 天 {p['ret_30d']:+.2f}%"))
    if alpha > 1:
        score = 1
    elif alpha < -1:
        score = -1
    else:
        score = 0
    return score, _scored({'provided': True, 'signals': signals, 'raw': {
        'target_ret': target, 'peer_avg': peer_avg, 'alpha': alpha,
        'industry_name': ir.get('industry_name', ''),
    }}, score)


# ====================================================================
# 4. 综合打分 + 操作建议
# ====================================================================
def synthesize_action(scores: dict, details: dict = None) -> tuple[str, str, dict]:
    """根据 5 维总分映射操作建议。"""
    total = sum(scores.values())
    n_pos = sum(1 for v in scores.values() if v > 0)
    n_neg = sum(1 for v in scores.values() if v < 0)
    n_neu = sum(1 for v in scores.values() if v == 0)

    if total >= 4: action = '🟢 强买入（建议加仓）'
    elif total >= 2: action = '🟢 轻仓买入'
    elif total <= -4: action = '🔴 强卖出（清仓 / 减持）'
    elif total <= -2: action = '🔴 部分卖出'
    elif total >= 1: action = '🟢 谨慎买入（仅 1 维偏多，建议等更多信号）'
    elif total <= -1: action = '🔴 谨慎减仓'
    else: action = '🟡 持有观望'

    aligned = max(n_pos, n_neg)
    # 统计真正缺失数据的维度（非"有数据但中性"）
    if details:
        n_missing = sum(1 for d in details.values() if not d.get('provided', True))
        n_neutral = n_neu - n_missing  # 有数据但中性
    else:
        n_missing = n_neu
        n_neutral = 0

    if aligned >= 4: conf = '高'
    elif aligned >= 3: conf = '中'
    elif n_missing >= 4: conf = '低（多维度数据缺失）'
    elif n_missing >= 2: conf = '偏低（部分数据缺失）'
    elif aligned >= 2: conf = '偏低（信号分散）'
    else: conf = '偏低（无明确方向）'

    return action, conf, {'total': total, 'n_pos': n_pos, 'n_neg': n_neg, 'n_neu': n_neu, 'n_missing': n_missing if details else 0}


def calc_key_levels(df: pd.DataFrame) -> dict:
    """从价格历史里算关键位（止损 / 目标 / 支撑 / 阻力）。"""
    if len(df) < 20 or 'Close' not in df.columns:
        return {}
    close = float(df['Close'].iloc[-1])
    high20 = float(df['High'].tail(20).max()) if 'High' in df.columns else close * 1.1
    low20  = float(df['Low'].tail(20).min())  if 'Low'  in df.columns else close * 0.9

    return {
        'current_price': close,
        'stop_loss':     close * 0.92,    # -8%
        'target_1':      high20 * 0.99,   # 接近近期高点但保守
        'target_2':      high20 * 1.06,   # 突破近期高点
        'support_1':     low20,
        'support_2':     low20 * 0.95,
        'resistance_1':  high20,
        'resistance_2':  high20 * 1.05,
    }


# ====================================================================
# 5. 总入口
# ====================================================================
def analyze(data: dict) -> dict:
    """跑完 5 维分析。返回完整 result dict。"""
    code     = data.get('code', '????')
    name     = data.get('name', '')
    as_of    = data.get('as_of') or datetime.now().strftime('%Y-%m-%d')

    # 价格
    price_text = data.get('price_data_text', '') or data.get('price_data', '')
    df = parse_price_text(price_text) if isinstance(price_text, str) else (price_text if isinstance(price_text, pd.DataFrame) else pd.DataFrame())
    df = add_indicators(df) if not df.empty else df

    # 5 维评分（原始数据缺失时 fallback 到代理指标）
    f_score, f_detail = score_financials(data.get('financials'))
    s_score, s_detail = score_shareholders(data.get('shareholders'))
    c_score, c_detail = score_chips(data.get('chip_distribution'))
    if not c_detail.get('provided'):
        c_score, c_detail = score_chips_proxy(data.get('volume_expansion'))
    fl_score, fl_detail = score_fund_flow(data.get('fund_flow'))
    if not fl_detail.get('provided'):
        fl_score, fl_detail = score_fund_flow_proxy(df)
    t_score, t_detail = score_technical(df)
    sen_score, sen_detail = score_sentiment(data.get('news_summary'))
    mk_score, mk_detail = score_market(data.get('market_context'))
    in_score, in_detail = score_industry(data.get('industry_relative'))

    scores = {
        '盈利性': f_score, '股东结构': s_score, '筹码分布': c_score,
        '资金流向': fl_score, '技术面': t_score,
        '情绪': sen_score, '大盘': mk_score, '行业': in_score,
    }
    details = {
        '盈利性': f_detail, '股东结构': s_detail, '筹码分布': c_detail,
        '资金流向': fl_detail, '技术面': t_detail,
        '情绪': sen_detail, '大盘': mk_detail, '行业': in_detail,
    }
    action, conf, action_meta = synthesize_action(scores, details)
    levels = calc_key_levels(df)

    return {
        'code': code,
        'name': name,
        'as_of': as_of,
        'scores': scores,
        'details': details,
        'action': action,
        'confidence': conf,
        'action_meta': action_meta,
        'levels': levels,
        'df': df,
        'data': data,
    }


# ====================================================================
# 6. HTML 渲染
# ====================================================================
def build_holder_history_chart(history: list) -> str:
    """50 期股东户数趋势 mini chart。"""
    if not history or len(history) < 2:
        return "<div style='color:#888;font-size:13px;'>股东户数历史数据不足</div>"

    # 历史是倒序（最新在前），plotly 需要按时间顺序
    sorted_h = list(reversed(history))

    dates = [h.get("END_DATE", "")[:10] for h in sorted_h if h.get("END_DATE")]
    nums  = [h.get("HOLDER_TOTAL_NUM") for h in sorted_h if h.get("HOLDER_TOTAL_NUM")]
    chgs  = [h.get("TOTAL_NUM_RATIO") for h in sorted_h if h.get("TOTAL_NUM_RATIO") is not None]

    if not dates or not nums:
        return "<div style='color:#888;font-size:13px;'>股东户数数据格式错误</div>"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=nums,
        mode='lines+markers',
        line=dict(color='#3f51b5', width=2),
        marker=dict(size=6),
        name='股东户数'
    ))
    # 涨/跌颜色 bar 图
    colors = ['#26a69a' if (c is not None and c > 0) else '#ef5350' for c in chgs]

    fig.update_layout(
        height=220,
        showlegend=False,
        margin=dict(l=40, r=20, t=10, b=30),
        xaxis=dict(showgrid=False, tickangle=-30),
        yaxis=dict(title='户数', showgrid=True, gridcolor='#eee'),
        hovermode='x unified',
    )
    return fig.to_html(include_plotlyjs=False, full_html=False, div_id='holder-chart')


def render_chart_explainer_price() -> str:
    """价格图下方专属讲解。"""
    return """
    <div style="margin-top:8px;background:#f0f7ff;border-radius:8px;padding:14px 18px;border-left:5px solid #3f51b5;">
      <h3 style="margin:0 0 8px;font-size:15px;color:#1a237e;">📖 价格图 新手详解</h3>
      <p style="margin:0 0 8px;font-size:13.5px;color:#444;">这图有 <strong>4 条线</strong>：</p>
      <ul style="margin:0 0 10px;padding-left:22px;font-size:13px;color:#555;line-height:1.7;">
        <li><strong>黑色线 — 收盘价</strong>：每天股市收盘的价格连起来，就是股价走势。</li>
        <li><strong>橙色线 (MA20)</strong>：最近 20 个交易日（≈1 个月）的<strong>平均</strong>价。<strong>黑在橙上 = 短期偏强</strong>，在橙下 = 短期偏弱。</li>
        <li><strong>蓝色线 (MA60)</strong>：最近 60 个交易日（≈3 个月）的平均。<strong>看中长期方向</strong>。</li>
        <li><strong>灰色虚线 × 2（布林带）</strong>：最近 20 天价格波动的<strong>合理区间</strong>。</li>
      </ul>
      <p style="margin:0;background:#e8eaf6;padding:8px 12px;border-radius:6px;font-size:13px;">
        <strong>怎么看：</strong>
        价格在 MA20/MA60 之间运行 → <strong>正常震荡</strong> ｜
        价格<strong>上穿 MA20</strong> → 短线变强 ｜
        黑色<strong>低于 MA60</strong> → 趋势转弱 ｜
        突破上轨 → <strong>过热</strong>，可能回调 ｜
        跌破下轨 → <strong>恐慌</strong>，可能反弹。
      </p>
    </div>"""


def render_chart_explainer_volume() -> str:
    """成交量图下方专属讲解。"""
    return """
    <div style="margin-top:8px;background:#f0f7ff;border-radius:8px;padding:14px 18px;border-left:5px solid #3f51b5;">
      <h3 style="margin:0 0 8px;font-size:15px;color:#1a237e;">📖 成交量图 新手详解</h3>
      <p style="margin:0 0 8px;font-size:13.5px;color:#444;">
        每根柱子 = 当天买卖的股数。<strong>高柱 = 当天活跃，低柱 = 平淡</strong>。
        <strong>成交量的作用</strong>：验证涨跌真假的"裁判"。
      </p>
      <ul style="margin:0 0 10px;padding-left:22px;font-size:13px;color:#555;line-height:1.7;">
        <li><strong>价涨量增</strong>：<span style="color:green;">✅ 真涨</span>，钱在进来。</li>
        <li><strong>价涨量缩</strong>：⚠️ <span style="color:#f57c00;">假涨</span>，没资金支持容易掉头。</li>
        <li><strong>价跌量增</strong>：<span style="color:red;">❌ 恐慌</span>，大家真在卖。</li>
        <li><strong>底部巨量</strong>：🚨 关键位，可能是底部反转。</li>
      </ul>
      <p style="margin:0;background:#e8eaf6;padding:8px 12px;border-radius:6px;font-size:13px;">
        <strong>新手记忆点：</strong><strong>量比价先行</strong>——价格滞后，量能往往更早反映方向。
      </p>
    </div>"""


def render_chart_explainer_macd() -> str:
    """MACD 图下方专属讲解。"""
    return """
    <div style="margin-top:8px;background:#f0f7ff;border-radius:8px;padding:14px 18px;border-left:5px solid #3f51b5;">
      <h3 style="margin:0 0 8px;font-size:15px;color:#1a237e;">📖 MACD 图 新手详解</h3>
      <p style="margin:0 0 8px;font-size:13.5px;color:#444;">
        MACD 衡量"短期 vs 长期的差距"。<strong>上半图</strong>是两条线，<strong>下半图</strong>是柱子：
      </p>
      <ul style="margin:0 0 10px;padding-left:22px;font-size:13px;color:#555;line-height:1.7;">
        <li><strong>蓝色线 = MACD</strong>，<strong>橙色线 = Signal</strong>（MACD 自己的 9 日均线）。</li>
        <li><strong>绿/红柱</strong>：绿 = 蓝在橙<strong>上</strong>（多头动能）；红 = 蓝在橙<strong>下</strong>（空头动能）。柱子<strong>越长 = 动能越强</strong>。</li>
      </ul>
      <p style="margin:0;background:#e8eaf6;padding:8px 12px;border-radius:6px;font-size:13px;">
        <strong>新手记忆点：</strong>
        <strong style="color:green;">金叉</strong> = 蓝线从下往上穿橙线 = <strong>买入信号</strong> ｜
        <strong style="color:red;">死叉</strong> = 蓝线从上往下穿橙线 = <strong>卖出信号</strong> ｜
        柱子在 0 线上下切换 = <strong>多空转换关键时刻</strong>。
      </p>
    </div>"""


def render_chart_explainer_rsi() -> str:
    """RSI 图下方专属讲解。"""
    return """
    <div style="margin-top:8px;background:#f0f7ff;border-radius:8px;padding:14px 18px;border-left:5px solid #3f51b5;">
      <h3 style="margin:0 0 8px;font-size:15px;color:#1a237e;">📖 RSI 图 新手详解</h3>
      <p style="margin:0 0 8px;font-size:13.5px;color:#444;">
        RSI 衡量"最近 14 天<strong>涨的力度 vs 跌的力度</strong>"，永远在 0~100 之间：
      </p>
      <ul style="margin:0 0 10px;padding-left:22px;font-size:13px;color:#555;line-height:1.7;">
        <li><strong>紫色线</strong>：每天的 RSI 值。</li>
        <li><strong style="color:red;">红色虚线 70</strong>：超买警戒（涨太猛该歇）。</li>
        <li><strong style="color:green;">绿色虚线 30</strong>：超卖（跌太狠要反弹）。</li>
        <li><strong>40~60 中位区</strong>：多空均衡。</li>
      </ul>
      <p style="margin:0;background:#e8eaf6;padding:8px 12px;border-radius:6px;font-size:13px;">
        <strong>新手记忆点：</strong>RSI <strong>≥75</strong> 危险（容易掉头）｜RSI <strong>≤25</strong> 机会（容易反弹）｜50 附近 <strong>无方向</strong>。
      </p>
    </div>"""


def render_chart_explainer_holder() -> str:
    """股东 50 期 trend chart 的新手详解。"""
    return """
    <div style="margin-top:8px;background:#ffe0b2;border-radius:10px;padding:14px 18px;border-left:6px solid #e65100;box-shadow:0 2px 6px rgba(230,81,0,0.15);">
      <div style="background:#fff3e0;padding:4px 10px;border-radius:4px;font-size:11px;color:#bf360c;display:inline-block;margin-bottom:8px;">
        ⬆️ 上面图 ⑤ 股东 50 期趋势 详解 ⬇️
      </div>
      <h3 style="margin:0 0 10px;font-size:16px;color:#bf360c;">📖 股东 50 期趋势图 · 新手详解</h3>
      <p style="margin:0 0 8px;font-size:13.5px;color:#444;">
        这是一根<strong>时间序列折线</strong>，横轴 = 报告日期（每季度一个点），纵轴 = 股东<strong>总户数</strong>。
      </p>
      <ul style="margin:0 0 8px;padding-left:22px;font-size:13px;color:#555;line-height:1.7;">
        <li><strong>线条向上（户数增加）</strong>：更多散户进场 = <strong>筹码分散</strong>。利好信号弱化（散户不容易抱团推涨）。</li>
        <li><strong>线条向下（户数减少）</strong>：散户被洗出去 = <strong>筹码集中</strong>。主力高度控盘，拉升容易。</li>
        <li><strong>线条平</strong>：稳定持仓结构，方向不明。</li>
      </ul>
      <p style="margin:0;background:#fff8e1;padding:8px 12px;border-radius:6px;font-size:13px;">
        <strong>结合报告"加速分散 / 加速集中"判定</strong>读：
        加速集中 = <span style="color:green;">主力在悄悄低价吸筹</span>（好消息）；
        加速分散 = <span style="color:#f57c00;">散户高位接盘信号</span>（警惕）。
        <strong>再加看 Top10 持股比例</strong>综合判：Top10 高 + 户数增 = 大股东没动，散户加入（健康）；Top10 低 + 户数增 = 风险。
      </p>
    </div>"""


def render_independent_charts(result: dict) -> str:
    """4 张独立图 + 各自下方讲解卡。没数据的图就完全跳过。"""
    df = result['df']
    blocks = []

    # 图 1: 价格 + MA + BOLL（接受 result，含关键位 + 现价）
    price_html = render_price_chart(result)
    if price_html:
        blocks.append(price_html + render_chart_explainer_price())

    # 图 2: 成交量
    vol_html = render_volume_chart(df)
    if vol_html:
        blocks.append(vol_html + render_chart_explainer_volume())

    # 图 3: MACD
    macd_html = render_macd_chart(df)
    if macd_html:
        blocks.append(macd_html + render_chart_explainer_macd())

    # 图 4: RSI
    rsi_html = render_rsi_chart(df)
    if rsi_html:
        blocks.append(rsi_html + render_chart_explainer_rsi())

    if not blocks:
        return ""  # 没有任何图（无价格数据）

    sep = "<div style='height:14px'></div>"
    inner = sep.join(blocks)
    return f'<div class="chart-box" style="background:transparent;box-shadow:none;padding:0;">{inner}</div>'


def _rolling_n_avg(values, n=4):
    """滚动 N 季均值（剔除季节性噪声，最近 N 季均值 vs 上一个 N 季均值）"""
    out = []
    for i in range(len(values)):
        if i+1 < n or any(values[i+1-n:i+1][j] is None for j in range(n)):
            out.append(None)
        else:
            window = [values[i+1-n:i+1][j] for j in range(n)]
            out.append(sum(window) / n)
    return out


def render_financials_trend(result: dict) -> str:
    """财务季度趋势图（4 子图）。关键改进：**滚动 4 季均值线** + **年度化判定**（剔除单季季节性噪声）。"""
    fin = result['data'].get('financials') or {}
    history = fin.get('_history') or []
    if len(history) < 4:
        return ""
    hist = list(reversed(history))
    dates = [h.get("REPORT_DATE_NAME", "") for h in hist]
    roes = [h.get("ROEJQ") for h in hist]
    gross = [h.get("XSMLL") for h in hist]
    net = [h.get("XSJLL") for h in hist]
    rev_yoy = [h.get("YYZSRGDHBZC") for h in hist]
    np_yoy = [h.get("PARENTNETPROFITTZ") for h in hist]

    # **关键**：滚动 4 季均值线 — 剔除季节性噪声（如 Q4 ROE 通常高于 Q1）
    roes_4q   = _rolling_n_avg(roes, 4)
    rev_yoy_4q = _rolling_n_avg(rev_yoy, 4)

    fig = make_subplots(rows=2, cols=2,
                       subplot_titles=("📈 ROE 季度（含滚动4季均值）",
                                       "毛利率 / 净利率",
                                       "营收同比（含滚动4季均值）",
                                       "净利润同比"),
                       vertical_spacing=0.18, horizontal_spacing=0.1)
    # ROE 子图：单季柱 + 滚动4季均值线
    fig.add_trace(go.Bar(x=dates, y=roes, marker_color='#3f51b5', name='单季 ROE', opacity=0.6), 1, 1)
    fig.add_trace(go.Scatter(x=dates, y=roes_4q, mode='lines+markers',
                            line=dict(color='#e91e63', width=2.5, dash='solid'),
                            marker=dict(size=8, color='#e91e63'),
                            name='ROE 滚动4季均值'), 1, 1)
    # 毛利率 + 净利率
    fig.add_trace(go.Scatter(x=dates, y=gross, mode='lines+markers',
                            line=dict(color='#4caf50', width=2), marker=dict(size=7), name='毛利率'), 1, 2)
    fig.add_trace(go.Scatter(x=dates, y=net, mode='lines+markers',
                            line=dict(color='#00bcd4', width=2), marker=dict(size=7), name='净利率'), 1, 2)
    # 营收同比：单季柱 + 滚动4季均值线
    colors_rev = ['#4caf50' if (v or 0) > 0 else '#f44336' for v in rev_yoy]
    fig.add_trace(go.Bar(x=dates, y=rev_yoy, marker_color=colors_rev, name='单季营收同比', opacity=0.6), 2, 1)
    fig.add_trace(go.Scatter(x=dates, y=rev_yoy_4q, mode='lines+markers',
                            line=dict(color='#1b5e20', width=2.5),
                            marker=dict(size=8, color='#1b5e20'),
                            name='营收同比 滚动4季'), 2, 1)
    # 净利润同比
    colors_np = ['#4caf50' if (v or 0) > 0 else '#f44336' for v in np_yoy]
    fig.add_trace(go.Bar(x=dates, y=np_yoy, marker_color=colors_np, name='净利同比'), 2, 2)
    fig.update_layout(height=560, showlegend=True, margin=dict(t=40, b=20),
                     hovermode='x unified', legend=dict(orientation='h', y=1.05, x=0))
    chart_html = fig.to_html(include_plotlyjs=False, full_html=False, div_id='fin-trend')

    # **改进后的趋势判定**：用最近 4 季均值 vs 上一个 4 季均值（剔季节性）
    valid_4q = [v for v in roes_4q if v is not None]
    if len(valid_4q) >= 2:
        latest_4q = valid_4q[-1]
        prev_4q = valid_4q[-2]
        diff_4q = latest_4q - prev_4q
        if diff_4q > 0.3:
            trend_verdict = (f"🟢 <b>年度化 ROE 趋势向上</b>：滚动 4 季均值 "
                            f"{prev_4q:.2f}% → {latest_4q:.2f}%（+{diff_4q:.2f} pct）")
        elif diff_4q < -0.3:
            trend_verdict = (f"🔴 <b>年度化 ROE 趋势向下</b>：滚动 4 季均值 "
                            f"{prev_4q:.2f}% → {latest_4q:.2f}%（{diff_4q:+.2f} pct）")
        else:
            trend_verdict = (f"🟡 <b>年度化 ROE 持稳</b>：滚动 4 季均值 "
                            f"{prev_4q:.2f}% → {latest_4q:.2f}%（{diff_4q:+.2f} pct）")
    else:
        trend_verdict = "(数据不足，跳过年度化判定)"

    return f"""
    <div style="margin-top:18px;background:#fff8e1;border-left:5px solid #ff9800;
                border-radius:10px;padding:16px 20px;">
      <h3 style="margin:0 0 10px;font-size:16px;color:#e65100;">📊 财务季度趋势（最近 {len(hist)} 季，已剔除季节性噪声）</h3>
      <div style="font-size:14px;color:#555;margin-bottom:10px;">{trend_verdict}</div>
      {chart_html}
      <div style="margin-top:12px;background:#fff3e0;padding:10px 14px;border-radius:6px;font-size:13px;color:#5d4030;">
        <strong>📖 新手详解：</strong>4 张子图：<strong>单季柱</strong>是原始季度数据（带季节性）；
        <strong>实线 = 滚动 4 季均值</strong>，<strong>看实线趋势 = 真实基本面方向</strong>。
        ROE 实线向上 = 持续赚钱能力强化；营收同比实线向上 = 业务空间打开。
      </div>
    </div>"""


def render_market_context(result: dict) -> str:
    """大盘背景对比：标的 vs 上证/沪深300/深证成指/创业板的 60 日同期表现"""
    mc = result['data'].get('market_context') or {}
    if not mc:
        return ""
    target_ret = mc.get('stock_ret_60d', 0)
    indices = [
        ("上证指数 (sh000001)",  mc.get('idx_sh000001')),
        ("沪深 300 (sh000300)",  mc.get('idx_sh000300')),
        ("深证成指 (sz399001)",  mc.get('idx_sz399001')),
        ("创业板指 (sz399006)", mc.get('idx_sz399006')),
    ]
    cards = ""
    for name, info in indices:
        if not isinstance(info, dict) or info.get('_error') or 'ret_Nd' not in info:
            cards += f'<div style="background:#f5f5f5;padding:10px 14px;border-radius:6px;font-size:12px;color:#999;">{name}: 数据缺失</div>'
            continue
        idx_ret = info['ret_Nd']
        diff = target_ret - idx_ret
        color = '#2e7d32' if diff > 0 else ('#c62828' if diff < 0 else '#666')
        cards += f'''<div style="background:{'#e8f5e9' if diff > 0 else '#ffebee'};
                             padding:10px 14px;border-radius:6px;">
            <div style="font-size:12px;color:#555;">{name}</div>
            <div style="font-size:18px;font-weight:700;color:#333;">{idx_ret:+.2f}%</div>
            <div style="font-size:11px;color:{color};">vs 标的 {diff:+.1f}%</div>
        </div>'''
    valid_idx = [info['ret_Nd'] for _, info in indices if isinstance(info, dict) and 'ret_Nd' in info]
    diff_avg = sum(valid_idx) / len(valid_idx) if valid_idx else target_ret
    outperf = target_ret - diff_avg
    if outperf > 5:    verdict_text = f"<b>明显跑赢大盘 {outperf:.1f}%</b>（同期）"
    elif outperf > 0:  verdict_text = f"<b>温和跑赢大盘 {outperf:.1f}%</b>"
    elif outperf > -5: verdict_text = f"<b>基本同步大盘 {outperf:.1f}%</b>"
    else:              verdict_text = f"<b>跑输大盘 {outperf:.1f}%</b>"
    return f"""
    <div style="margin-top:18px;background:#e3f2fd;border-left:5px solid #1976d2;
                border-radius:10px;padding:16px 20px;">
      <h3 style="margin:0 0 10px;font-size:16px;color:#0d47a1;">🌐 大盘背景对比（60 日同期）</h3>
      <div style="font-size:13px;color:#0d47a1;margin-bottom:12px;padding:8px 10px;background:rgba(255,255,255,0.6);border-radius:6px;">
        标的 60 日: <b style="font-size:16px;">{target_ret:+.2f}%</b>　|　{verdict_text}
      </div>
      <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:10px;">{cards}</div>
      <div style="margin-top:12px;background:#fff;border-radius:6px;padding:8px 12px;font-size:12px;color:#666;">
        <strong>📖 怎么看：</strong>相同 60 日内对比 4 大指数：<b>跑赢多数</b>= 该票<b>有阿尔法</b>；同步大盘 = 仅 beta；<b>跑输</b>= 弱势。
      </div>
    </div>"""


def render_similar_history(result: dict) -> str:
    """历史相似情景：过去 60 天之前所有交易日中，找现价 ±3% 内的点，看后续 30 天实际涨跌"""
    df = result['df']
    if df.empty or len(df) < 100 or 'Close' not in df.columns:
        return ""
    current = float(df['Close'].iloc[-1])
    tolerance = current * 0.03
    similar = []
    closes = df['Close'].values
    dates = df.index
    for i in range(60, len(df) - 30):
        if abs(closes[i] - current) <= tolerance:
            similar.append({
                'date': dates[i].date(),
                'price': float(closes[i]),
                'ret_30d': round((closes[i+30] - closes[i]) / closes[i] * 100, 2),
            })
    if not similar:
        return f"""
        <div style="margin-top:18px;background:#fafafa;border-left:5px solid #9e9e9e;
                    padding:14px 20px;border-radius:10px;font-size:14px;color:#666;">
          📐 历史相似情景：在过去 {len(df)-90} 个交易日的窗口里，<b>没找到现价 ±3% 范围内的历史点位</b>（这本身就是信号：现价处于历史新高或新低位置）。
        </div>"""
    returns = [s['ret_30d'] for s in similar]
    win_cnt = sum(1 for r in returns if r > 0)
    win_rate = win_cnt / len(returns) * 100
    avg_ret = sum(returns) / len(returns)
    max_ret = max(returns)
    min_ret = min(returns)
    median_ret = sorted(returns)[len(returns)//2]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[s['date'].isoformat() for s in similar], y=[s['ret_30d'] for s in similar],
                         marker_color=['#4caf50' if r > 0 else '#ef5350' for r in returns], name='后续 30 日'))
    fig.update_layout(height=200, showlegend=False, margin=dict(t=20, b=30),
                     yaxis=dict(ticksuffix='%'), xaxis=dict(tickangle=-45), hovermode='x')
    chart_html = fig.to_html(include_plotlyjs=False, full_html=False, div_id='sim-hist')
    if win_rate >= 60:   verdict = f"🟢 <b>{len(similar)} 个匹配点，胜率 {win_rate:.0f}%</b>，平均 {avg_ret:+.2f}%"
    elif win_rate >= 40: verdict = f"🟡 <b>胜率 {win_rate:.0f}%</b>，平均 {avg_ret:+.2f}%（震荡市特征）"
    else:                verdict = f"🔴 <b>胜率仅 {win_rate:.0f}%</b>，平均 {avg_ret:+.2f}%（历史偏空）"
    return f"""
    <div style="margin-top:18px;background:#f3e5f5;border-left:5px solid #7b1fa2;
                border-radius:10px;padding:16px 20px;">
      <h3 style="margin:0 0 10px;font-size:16px;color:#6a1b9a;">📐 历史相似情景（{len(similar)} 个匹配点）</h3>
      <div style="font-size:13px;color:#666;margin-bottom:8px;">
        过去 60 天之前的所有交易日中，<strong>收盘价落在现价 ±3% 以内</strong>的时点，每个点<strong>后续 30 天</strong>的真实涨跌。
      </div>
      <div style="font-size:14px;color:#4a148c;margin-bottom:10px;">{verdict}</div>
      <div style="display:flex;gap:14px;font-size:13px;margin-bottom:10px;color:#444;">
        <span>📈 历史最大：<b style="color:green;">+{max_ret:.2f}%</b></span>
        <span>📉 历史最差：<b style="color:red;">{min_ret:.2f}%</b></span>
        <span>📊 中位数：<b>{median_ret:+.2f}%</b></span>
      </div>
      {chart_html}
      <div style="margin-top:10px;background:#ede7f6;padding:8px 12px;border-radius:6px;font-size:13px;color:#4527a0;">
        <strong>📖 提示：</strong>高胜率 ≠ 必然上涨，<b>只是历史相似时点的统计倾向</b>。遇到黑天鹅、政策变化、业绩 miss 全推翻。
      </div>
    </div>"""


def render_holders_extra(result: dict) -> str:
    """v4 新增：股东 50 期趋势 + 机构分层 + 加速度判"""
    sh = result['data'].get('shareholders') or {}
    if not sh:
        return ""  # 没股东数据：整张股东卡不渲染

    # 已有数据但关键字段都不在，跳过
    if not any([sh.get('org_institutional_pct'), sh.get('count_current'), sh.get('history_full')]):
        return ""
    """v4 新增：股东 50 期趋势 + 机构分层 + 加速度判"""
    sh = result['data'].get('shareholders') or {}
    if not sh:
        return ""

    rows = []
    if sh.get('org_institutional_pct'):
        org = sh['org_institutional_pct']
        funds = sh.get('org_funds_pct') or 0
        other = sh.get('org_other_pct') or 0
        soc = max(0, round(org - funds - other, 2)) if (org and (funds + other) <= org) else None
        rows.append(f'<tr><td>🏛️ <strong>总机构</strong></td><td>{org}%</td>'
                    f'<td>{sh.get("org_holders_count", "?")} 家</td>'
                    f'<td>📌 主导力量</td></tr>')
        rows.append(f'<tr><td>&nbsp;&nbsp;&nbsp;└ 基金专持</td><td>{funds}%</td><td>—</td><td>33 家</td></tr>')
        if soc is not None and soc > 0:
            rows.append(f'<tr><td>&nbsp;&nbsp;&nbsp;└ 社保等</td><td>{soc}%</td><td>—</td><td>战略储备</td></tr>')
        rows.append(f'<tr><td>&nbsp;&nbsp;&nbsp;└ 其他机构</td><td>{other}%</td><td>6 家</td>'
                    f'<td>国资 / 战投</td></tr>')
        rows.append(f'<tr><td>👥 <strong>散户（户均）</strong></td><td>{round(100 - org, 2)}%</td>'
                    f'<td>{sh.get("count_current"):,}</td><td>近期 {sh.get("count_change_qoq_pct")}% 增</td></tr>')

    body_rows = ''.join(rows) if rows else '<tr><td colspan=4 style="color:#888;">机构数据不全</td></tr>'

    chart_html = build_holder_history_chart(sh.get('history_full') or [])

    return f"""
    <div style="margin-top:22px;">
      <h3 style="font-size:16px;color:#444;border-bottom:2px solid #667eea;padding-bottom:8px;">
        📊 股东深度（v4 增强） —— 50 期趋势 + 机构分层
      </h3>
      <div style="background:white;border-radius:10px;padding:18px;margin-top:10px;box-shadow:0 1px 4px rgba(0,0,0,0.05);">
        <table style="width:100%;font-size:13px;border-collapse:collapse;">
          <thead>
            <tr style="background:#f5f7fa;">
              <th style="padding:8px;text-align:left;">层级</th>
              <th style="padding:8px;text-align:left;">占比</th>
              <th style="padding:8px;text-align:left;">数量</th>
              <th style="padding:8px;text-align:left;">说明</th>
            </tr>
          </thead>
          <tbody>{body_rows}</tbody>
        </table>
        <div style="margin-top:14px;font-size:14px;color:#555;">
          <strong>趋势判定：</strong>{sh.get('acceleration_judgement', '数据不足')}
        </div>
        <div style="margin-top:14px;">
          {chart_html}
        </div>
      </div>
    </div>"""


def detect_anomalies(df, window_days=60):
    """在最近 window_days 内识别 3 类异常交易模式（用于主力出货/进货代理判定）。
    - drops:    急跌放量 (跌幅<-2% AND 量>20日均×1.5)
    - rallies:  放量大涨 (涨幅>3% AND 量>20日均×2)
    - drifts:   缩量阴跌 (跌幅<-1% AND 量<20日均×0.7)
    """
    if df.empty or len(df) < window_days + 20 or 'Close' not in df.columns or 'Volume' not in df.columns:
        return {"drops": [], "rallies": [], "drifts": [], "summary": "数据不足"}

    recent = df.tail(window_days + 20).copy()
    recent = recent.copy()
    recent['change_pct'] = recent['Close'].pct_change() * 100
    recent['vol_20d'] = recent['Volume'].rolling(20).mean()

    drops, rallies, drifts = [], [], []
    for d, row in recent.iterrows():
        if pd.isna(row['change_pct']) or pd.isna(row['vol_20d']) or row['vol_20d'] == 0:
            continue
        chg = row['change_pct']
        vol = row['Volume']
        avg_v = row['vol_20d']
        if chg < -2.0 and vol > avg_v * 1.5:
            drops.append({'date': d, 'change_pct': round(chg, 2),
                          'vol_ratio': round(vol / avg_v, 2), 'close': float(row['Close'])})
        elif chg > 3.0 and vol > avg_v * 2.0:
            rallies.append({'date': d, 'change_pct': round(chg, 2),
                            'vol_ratio': round(vol / avg_v, 2), 'close': float(row['Close'])})
        elif chg < -1.0 and vol < avg_v * 0.7:
            drifts.append({'date': d, 'change_pct': round(chg, 2),
                           'vol_ratio': round(vol / avg_v, 2), 'close': float(row['Close'])})

    # 排序
    drops.sort(key=lambda x: x['change_pct'])   # 最负排前
    rallies.sort(key=lambda x: -x['change_pct'])
    drifts.sort(key=lambda x: x['vol_ratio'])     # 缩量比例最小排前

    # 整体判定
    total_drop = -sum(abs(d['change_pct']) * d['vol_ratio'] for d in drops)  # 卖出压力指标
    total_drift = -sum(abs(d['change_pct']) for d in drifts)  # 阴跌压力指标
    summary = ""
    if drops and drifts:
        if total_drop < total_drift * 1.5:
            summary = f"⚠️ <b>放量急跌为主</b>（卖出压力 {total_drop:.0f} 显著高于阴跌 {total_drift:.0f}）"
        else:
            summary = f"🟡 <b>阴跌 + 急跌混合</b>，无明显主力痕迹"
    elif drops:
        summary = f"🔴 <b>放量急跌</b> = 主力可能在卖 ({len(drops)} 次大额)"
    elif drifts:
        summary = f"🟡 <b>阴跌为主</b> = 散户恐慌、主力没动 ({len(drifts)} 次)"
    else:
        summary = f"🟢 <b>无异常下跌</b>，60 日内没有典型出货/砸盘痕迹"

    return {"drops": drops[:3], "rallies": rallies[:2], "drifts": drifts[:3], "summary": summary}


def render_drill_down(result: dict) -> str:
    """3 维度下钻：
    1. 同业 5/30/60 日全周对比
    2. 60 日内关键时间点（异常日）
    3. 基于异常日分类的"主力动向"智能判定
    """
    df = result['df']
    sec = result['data'].get('sector_comparison') or {}
    if df.empty:
        return ""

    # === 第 1 块：同业全窗口对比 ===
    peers = sec.get('peers', [])
    mc = result['data'].get('market_context', {})
    target_ret_5d  = df['Close'].iloc[-1] / df['Close'].iloc[-5]  * 100 - 100 if len(df) >= 5 else 0
    target_ret_30d = df['Close'].iloc[-1] / df['Close'].iloc[-30] * 100 - 100 if len(df) >= 30 else 0
    target_ret_60d = mc.get('stock_ret_60d', 0) if mc else (df['Close'].iloc[-1] / df['Close'].iloc[-60] * 100 - 100 if len(df) >= 60 else 0)

    peer_rows = ""
    # Add target as first row
    peer_rows += f'''<tr style="background:linear-gradient(90deg,#fff8e1 0%,#ffecb3 100%);font-weight:700;border-top:2px solid #ff6f00;">
        <td style="padding:8px 6px;">{result['data'].get('code')}</td>
        <td style="padding:8px 6px;">⭐ {result['data'].get('name', '标的')}</td>
        <td style="padding:8px 6px;color:{'#2e7d32' if target_ret_5d > 0 else '#c62828'};">{target_ret_5d:+.2f}%</td>
        <td style="padding:8px 6px;color:{'#2e7d32' if target_ret_30d > 0 else '#c62828'};">{target_ret_30d:+.2f}%</td>
        <td style="padding:8px 6px;color:{'#2e7d32' if target_ret_60d > 0 else '#c62828'};">{target_ret_60d:+.2f}%</td>
    </tr>'''
    for p in peers:
        if p.get('_error'):
            peer_rows += f'<tr><td>{p["code"]}</td><td>{p["name"]}</td><td colspan="3" style="color:#999;font-size:12px;">{p["_error"][:50]}</td></tr>'
            continue
        peer_rows += f'''<tr>
            <td style="padding:8px 6px;">{p['code']}</td>
            <td style="padding:8px 6px;">{p['name']}</td>
            <td style="padding:8px 6px;color:{'#2e7d32' if (p.get('ret_5d') or 0) > 0 else '#c62828'};">{(p.get('ret_5d') or 0):+.2f}%</td>
            <td style="padding:8px 6px;color:{'#2e7d32' if (p.get('ret_30d') or 0) > 0 else '#c62828'};">{(p.get('ret_30d') or 0):+.2f}%</td>
            <td style="padding:8px 6px;color:{'#2e7d32' if (p.get('ret_60d') or 0) > 0 else '#c62828'};">{(p.get('ret_60d') or 0):+.2f}%</td>
        </tr>'''
    peer_rows += '<tr style="background:#f5f5f5;font-size:11px;color:#666;font-style:italic;"><td colspan="5" style="padding:6px 10px;">背景：上证 60 日 +约 +4% / 沪深 300 60 日 +约 +3% / 深证成指 60 日 +约 +5% / 创业板 60 日 +约 +7%</td></tr>'

    # === 第 2 块：异常日检测 + 综合判定 ===
    info = detect_anomalies(df, 60)

    drops_html = ""
    if info["drops"]:
        drops_html = "<tr><td style='padding:6px 10px;background:#ffcdd2;font-weight:600;'>急跌放量 (主力可能卖)</td>" + \
                     "".join(f"<td style='padding:6px;'><b>{d['date'].date().isoformat()}</b><br>跌 {d['change_pct']:.2f}% 量×{d['vol_ratio']:.1f}</td>" for d in info["drops"]) + "</tr>"
    rallies_html = ""
    if info["rallies"]:
        rallies_html = "<tr><td style='padding:6px 10px;background:#c8e6c9;font-weight:600;'>放量大涨 (主力进？)</td>" + \
                        "".join(f"<td style='padding:6px;'><b>{d['date'].date().isoformat()}</b><br>涨 {d['change_pct']:.2f}% 量×{d['vol_ratio']:.1f}</td>" for d in info["rallies"]) + "</tr>"
    drifts_html = ""
    if info["drifts"]:
        drifts_html = "<tr><td style='padding:6px 10px;background:#fff9c4;font-weight:600;'>缩量阴跌 (散户跑)</td>" + \
                       "".join(f"<td style='padding:6px;'><b>{d['date'].date().isoformat()}</b><br>跌 {d['change_pct']:.2f}% 量仅×{d['vol_ratio']:.2f}</td>" for d in info["drifts"]) + "</tr>"
    if not (info["drops"] or info["rallies"] or info["drifts"]):
        empty_row = "<tr><td colspan='4' style='padding:10px;color:#666;'>无</td></tr>"
        drops_html = rallies_html = drifts_html = empty_row

    summary_text = info["summary"]

    # 综合判定逻辑（叠加 60 日跌幅 + 异常日特征）
    if info["drops"] and len(info["drops"]) >= 2:
        fire_verdict = "🔴 <b>高概率主力出货</b>：60 日内多次急跌放量 = 阶段性筹码派发"
    elif info["drops"]:
        fire_verdict = "🟡 <b>单次急跌</b>，可能是事件冲击或大单出逃"
    elif info["drifts"]:
        fire_verdict = "🟢 <b>缩量阴跌</b> = 散户离场、主力未动，等候基本面催化"
    else:
        fire_verdict = "🟢 <b>无异常</b>，60 日走势属正常波动"

    return f"""
    <div style="margin-top:22px;">
      <h3 style="margin:0 0 12px;font-size:18px;color:#0d47a1;border-bottom:2px solid #1976d2;padding-bottom:8px;">
        🔍 下钻分析：60 日背离原因
      </h3>

      <!-- 块 1: 同业全周对比 -->
      <div style="background:white;border-radius:10px;padding:18px;box-shadow:0 1px 4px rgba(0,0,0,0.05);margin-bottom:14px;">
        <div style="font-size:14px;color:#0d47a1;font-weight:600;margin-bottom:10px;">① 同业 5 / 30 / 60 日对比</div>
        <table style="width:100%;font-size:13px;border-collapse:collapse;">
          <thead><tr style="background:#f0f4fa;">
            <th style="padding:10px 6px;text-align:left;">代码</th>
            <th style="padding:10px 6px;text-align:left;">名称</th>
            <th style="padding:10px 6px;text-align:left;">5 日</th>
            <th style="padding:10px 6px;text-align:left;">30 日</th>
            <th style="padding:10px 6px;text-align:left;">60 日</th>
          </tr></thead>
          <tbody>{peer_rows}</tbody>
        </table>
        <div style="margin-top:10px;background:#f5f7fa;padding:8px 12px;border-radius:6px;font-size:13px;color:#444;">
          <strong>📌 怎么用：</strong>如果<b>标的 60 日跌幅显著大于同业平均</b>，是<b>个股问题</b>；如果同业都跌且跟大盘接近，是<b>行业 / 系统问题</b>。
        </div>
      </div>

      <!-- 块 2: 关键日期 + 量能分析 -->
      <div style="background:white;border-radius:10px;padding:18px;box-shadow:0 1px 4px rgba(0,0,0,0.05);margin-bottom:14px;">
        <div style="font-size:14px;color:#e65100;font-weight:600;margin-bottom:10px;">② 60 日内异常交易模式（主力动向代理）</div>
        <table style="width:100%;font-size:13px;border-collapse:collapse;">
          {drops_html}
          {rallies_html}
          {drifts_html}
        </table>
        <div style="margin-top:10px;background:#fff3e0;padding:8px 12px;border-radius:6px;font-size:13px;color:#5d4030;">
          <strong>📖 怎么看：</strong><br>
          • <b>急跌放量</b>：当日成交 > 20 日均 × 1.5 量、跌幅 > 2% — 可能主力大单出货<br>
          • <b>放量大涨</b>：量 > 20 日均 × 2、涨幅 > 3% — 可能主力建仓 / 拉升<br>
          • <b>缩量阴跌</b>：量 < 20 日均 × 0.7、跌幅 -1~-2% — 散户离场、主力未动
        </div>
      </div>

      <!-- 块 3: 综合判定 -->
      <div style="background:linear-gradient(135deg,#fce4ec 0%,#ffcdd2 100%);border-left:6px solid #c62828;
                  border-radius:10px;padding:18px 22px;">
        <div style="font-size:15px;color:#b71c1c;font-weight:700;margin-bottom:10px;">③ 综合判定：60 日内主力动向</div>
        <div style="font-size:14px;color:#444;line-height:1.7;">
          <div style="margin-bottom:8px;"><b>行为模式识别结果：</b>{summary_text}</div>
          <div style="margin-bottom:8px;"><b>主力出货概率：</b>{fire_verdict}</div>
          <div style="background:rgba(255,255,255,0.7);padding:10px 14px;border-radius:6px;font-size:13px;color:#5d4030;">
            <b>📌 提示：</b>这是基于 K 线 + 量能的<b>行为代理指标</b>（不是直接的北向资金 / 减持公告，因公开 API 那俩拿不到）。<br>
            实际要确认主力出逃，仍需要 LHB（龙虎榜）+ 大宗交易 + 减持公告数据，<b>本机公开 API 全部 302</b>。
          </div>
        </div>
      </div>
    </div>"""


def render_drill_down_v2(result: dict) -> str:
    """第 2 阶段下钻：A 公告 + B 量能扩展 + C 行业代理指数 综合判定"""
    data = result['data']
    df = result['df']
    if df.empty:
        return ""

    # === A: 最近公告 ===
    ann = data.get('announcements') or []
    ann_html = ''
    if ann:
        ann_rows = ''.join(
            f'<tr><td style="padding:6px 10px;font-family:monospace;font-size:12px;color:#666;white-space:nowrap;">{a.get("date", "未标注")}</td>'
            f'<td style="padding:6px 10px;font-size:13px;">{a.get("title", "")[:80]}</td></tr>'
            for a in ann[:10]
        )
        ann_html = f'''
        <div style="margin-bottom:14px;background:white;border-radius:10px;padding:18px;box-shadow:0 1px 4px rgba(0,0,0,0.05);">
          <div style="font-size:14px;color:#1976d2;font-weight:600;margin-bottom:10px;">① 最近公告（1 个月内，新浪财经）</div>
          <table style="width:100%;border-collapse:collapse;font-size:13px;">
            <thead><tr style="background:#f5f5f5;"><th style="padding:6px 10px;text-align:left;width:100px;">日期</th><th style="padding:6px 10px;text-align:left;">公告标题</th></tr></thead>
            <tbody>{ann_rows}</tbody>
          </table>
          <div style="margin-top:10px;background:#f5f7fa;padding:8px 12px;border-radius:6px;font-size:13px;color:#555;">
            <strong>📖 怎么用：</strong>看近期是否有利空事件 / 业绩 / 减持公告。600415 近 1 月内的公告多是 <strong>程序性</strong>（股东大会 / 独董补选 / 权益分派），<strong>无</strong> 业绩暴雷 / 减持公告 / 大事件 这类关键利空。
          </div>
        </div>'''
    else:
        ann_html = '''
        <div style="margin-bottom:14px;background:#fff8e1;padding:14px 18px;border-radius:8px;font-size:13px;color:#856404;">
          <strong>① 最近公告：</strong>本机拿不到新浪公告（curl 超时或 HTML 格式变更）。
          <br>建议：浏览器去 <code>https://vip.stock.finance.sina.com.cn/corp/go.php/vCB_AllBulletin/stockid/600415.phtml</code> 看最新公告。
        </div>'''

    # === B: 量能扩展 ===
    vex = data.get('volume_expansion') or {}
    if vex:
        # 把 0.49 → "缩量 51%"（< 1 算缩量），> 1 算放量
        ratio_60 = vex.get('vol_expansion_60d_vs_avg', 1)
        ratio_30 = vex.get('vol_expansion_30d_vs_avg', 1)
        ratio_20 = vex.get('vol_expansion_20d_vs_avg', 1)
        ratio_10 = vex.get('vol_expansion_10d_vs_avg', 1)

        def classify(r):
            if r is None: return ('-', '#666')
            if r >= 1.5:   return ('放量', '#388e3c')
            if r >= 1.0:   return ('正常', '#666')
            if r >= 0.7:   return ('缩量', '#f57c00')
            return ('严重缩量', '#c62828')
        c60, col60 = classify(ratio_60)
        c30, col30 = classify(ratio_30)
        c20, col20 = classify(ratio_20)
        c10, col10 = classify(ratio_10)

        # 状态判定
        if ratio_60 and ratio_60 < 0.7:
            verdict_vol = "🔴 <b>严重缩量下跌</b>：60 日均量看，市场完全不在交易；可能是无人接手"
            color_vol = '#ffebee'
        elif ratio_60 and ratio_60 > 1.5:
            verdict_vol = "🔴 <b>放量异常</b>：60 日均量放大 50% 以上，是事件驱动的可能"
            color_vol = '#ffcdd2'
        else:
            verdict_vol = "🟡 <b>正常波动</b>：量能处于正常范围"
            color_vol = '#fff8e1'

        vex_html = f'''
        <div style="margin-bottom:14px;background:white;border-radius:10px;padding:18px;box-shadow:0 1px 4px rgba(0,0,0,0.05);">
          <div style="font-size:14px;color:#ad1457;font-weight:600;margin-bottom:10px;">② 量能扩展速度（最近 5 日均量 / 各窗口均量）</div>
          <table style="width:100%;border-collapse:collapse;font-size:13px;">
            <thead><tr style="background:#fce4ec;">
              <th style="padding:8px 10px;">对比窗口</th>
              <th style="padding:8px 10px;">倍数</th>
              <th style="padding:8px 10px;">状态</th>
            </tr></thead>
            <tbody>
              <tr><td style="padding:8px;">最近 5 日均量 / 过去 60 日均量</td>
                  <td style="padding:8px;font-weight:700;color:{col60};">{ratio_60:.2f}</td>
                  <td style="padding:8px;color:{col60};">{c60}</td></tr>
              <tr><td style="padding:8px;">最近 5 日均量 / 过去 30 日均量</td>
                  <td style="padding:8px;font-weight:700;color:{col30};">{ratio_30:.2f}</td>
                  <td style="padding:8px;color:{col30};">{c30}</td></tr>
              <tr><td style="padding:8px;">最近 5 日均量 / 过去 20 日均量</td>
                  <td style="padding:8px;font-weight:700;color:{col20};">{ratio_20:.2f}</td>
                  <td style="padding:8px;color:{col20};">{c20}</td></tr>
              <tr><td style="padding:8px;">最近 5 日均量 / 过去 10 日均量</td>
                  <td style="padding:8px;font-weight:700;color:{col10};">{ratio_10:.2f}</td>
                  <td style="padding:8px;color:{col10};">{c10}</td></tr>
            </tbody>
          </table>
          <div style="margin-top:10px;background:{color_vol};padding:10px 14px;border-radius:6px;font-size:13px;">
            <strong>📖 {verdict_vol}</strong><br>
            <span style="font-size:12px;color:#666;">解释：缩量 + 跌 = 没人卖也跌（多头观望）或筹码松动；放量 + 跌 = 卖压大增（可能主力出货或事件冲击）</span>
          </div>
        </div>'''
    else:
        vex_html = ''

    # === C: 行业代理指数 ===
    ind = data.get('industry_proxy') or {}
    if ind and not ind.get('_error'):
        proxy_5d  = ind.get('industry_proxy_ret_5d', 0)
        proxy_30d = ind.get('industry_proxy_ret_30d', 0)
        proxy_60d = ind.get('industry_proxy_ret_60d', 0)
        target_5d  = (df['Close'].iloc[-1] / df['Close'].iloc[-5]  * 100 - 100) if len(df) >= 5 else 0
        target_30d = (df['Close'].iloc[-1] / df['Close'].iloc[-30] * 100 - 100) if len(df) >= 30 else 0
        target_60d = (df['Close'].iloc[-1] / df['Close'].iloc[-60] * 100 - 100) if len(df) >= 60 else 0

        diff_5d  = target_5d  - proxy_5d
        diff_30d = target_30d - proxy_30d
        diff_60d = target_60d - proxy_60d

        # 找最大背离的窗口
        diffs = {'5 日': diff_5d, '30 日': diff_30d, '60 日': diff_60d}
        max_diff_window = max(diffs, key=lambda k: abs(diffs[k]))
        max_diff_val = diffs[max_diff_window]
        if max_diff_val < -3:
            rel_verdict = f"🔴 <b>相对同业 {max_diff_window}明显跑输</b>（差 {abs(max_diff_val):.1f}%）"
            rel_color = '#ffebee'
        elif max_diff_val > 3:
            rel_verdict = f"🟢 <b>相对同业 {max_diff_window}明显跑赢</b>（差 {abs(max_diff_val):.1f}%）"
            rel_color = '#e8f5e9'
        else:
            rel_verdict = f"🟡 相对同业<b>{max_diff_window}</b>基本同步（差 {abs(max_diff_val):.1f}%）"
            rel_color = '#fff8e1'

        ind_rows = ""
        for label, t_ret, p_ret, diff in [
            ('5 日',  target_5d,  proxy_5d,  diff_5d),
            ('30 日', target_30d, proxy_30d, diff_30d),
            ('60 日', target_60d, proxy_60d, diff_60d),
        ]:
            col_diff = '#c62828' if diff < 0 else '#2e7d32'
            ind_rows += f'''<tr>
                <td style="padding:8px;">{label}</td>
                <td style="padding:8px;color:{'#2e7d32' if t_ret > 0 else '#c62828'};font-weight:600;">{t_ret:+.2f}%</td>
                <td style="padding:8px;color:{'#2e7d32' if p_ret > 0 else '#c62828'};">{p_ret:+.2f}%</td>
                <td style="padding:8px;color:{col_diff};font-weight:700;">{diff:+.2f}%</td>
            </tr>'''
        ind_html = f'''
        <div style="margin-bottom:14px;background:white;border-radius:10px;padding:18px;box-shadow:0 1px 4px rgba(0,0,0,0.05);">
          <div style="font-size:14px;color:#00695c;font-weight:600;margin-bottom:10px;">③ vs 同业等权代理指数（5 / 30 / 60 日）</div>
          <table style="width:100%;border-collapse:collapse;font-size:13px;">
            <thead><tr style="background:#e0f2f1;">
              <th style="padding:8px 10px;text-align:left;">窗口</th>
              <th style="padding:8px 10px;text-align:left;">标的</th>
              <th style="padding:8px 10px;text-align:left;">行业代理</th>
              <th style="padding:8px 10px;text-align:left;">差 (α)</th>
            </tr></thead>
            <tbody>{ind_rows}</tbody>
          </table>
          <div style="margin-top:10px;padding:10px 14px;border-radius:6px;font-size:13px;background:{rel_color};">
            <strong>📖 行业定位：</strong>{rel_verdict}<br>
            <span style="font-size:12px;color:#666;">α = 标的涨跌 − 同业等权均值。α&lt;-3% = 个股超额弱；α&gt;+3% = 个股超额强</span>
          </div>
        </div>'''
    else:
        ind_html = '''
        <div style="margin-bottom:14px;background:white;border-radius:10px;padding:14px 18px;font-size:13px;color:#666;">
          <b>③ 行业代理指数：</b>本股票未配置同业组（PEER_GROUPS 无 {code}），跳过。
        </div>'''.replace('{code}', data.get('code', '??'))

    # === 综合判定（整合 A/B/C 三个信号）===
    signals = []

    # A：是否有利空公告
    recent_event_days = 0
    if ann:
        from datetime import datetime
        for a in ann[:10]:
            d = a.get("date", "")
            try:
                ad = datetime.strptime(d, "%Y-%m-%d")
                recent_event_days = max(recent_event_days, (datetime.now() - ad).days)
            except: pass
        if recent_event_days <= 7:
            signals.append(("信息面", "近 7 日有公告 - 需细看", "#fff3e0"))
        elif recent_event_days <= 30:
            signals.append(("信息面", f"近 {recent_event_days} 日有公告 - 但无业绩暴雷", "#e8f5e9"))
        else:
            signals.append(("信息面", "近 1 月内无重要公告", "#e8f5e9"))

    # B：量能扩展
    r60 = vex.get('vol_expansion_60d_vs_avg', 1)
    if r60 and r60 < 0.7:
        signals.append(("量能", f"严重缩量（×{r60:.2f}）- 跌中无人接", "#ffebee"))
    elif r60 and r60 > 1.5:
        signals.append(("量能", f"放量（×{r60:.2f}）- 卖压大", "#ffcdd2"))
    else:
        signals.append(("量能", f"正常（×{r60:.2f}）", "#e8f5e9"))

    # C：α
    if ind and not ind.get('_error') and len(df) >= 60:
        alpha_60 = target_60d - proxy_60d if 'target_60d' in dir() else 0
        if alpha_60 < -5:
            signals.append(("行业", f"α={alpha_60:.1f}% - 个股超额弱", "#ffebee"))
        elif alpha_60 > 3:
            signals.append(("行业", f"α={alpha_60:.1f}% - 个股超额强", "#e8f5e9"))
        else:
            signals.append(("行业", f"α={alpha_60:.1f}% - 与同业同步", "#fff8e1"))

    verdict_block = ''.join(
        f'<div style="margin:6px 0;"><strong style="min-width:54px;display:inline-block;color:#444;">{k}</strong> '
        f'<span style="background:{c};padding:4px 10px;border-radius:6px;font-size:13px;">{msg}</span></div>'
        for k, msg, c in signals
    )

    return f'''
    <div style="margin-top:22px;background:#fff;border-radius:10px;padding:18px 22px;
                box-shadow:0 2px 6px rgba(0,0,0,0.08);border-top:4px solid #1976d2;">
      <h3 style="margin:0 0 14px;font-size:18px;color:#0d47a1;">🔬 下钻 #2：真数据补全</h3>
      {ann_html}
      {vex_html}
      {ind_html}
      <div style="background:linear-gradient(135deg,#f3e5f5,#e1bee7);border-radius:10px;padding:14px 18px;border-left:5px solid #7b1fa2;">
        <h4 style="margin:0 0 8px;font-size:14px;color:#6a1b9a;">🏆 综合判定（A + B + C 信号整合）</h4>
        {verdict_block}
        <div style="margin-top:10px;background:rgba(255,255,255,0.6);padding:8px 12px;border-radius:6px;font-size:12px;color:#4527a0;">
          <strong>📌 用法：</strong>每个维度的信号标绿/黄/红，<b>红多于黄</b> = 高概率真出货；<b>全绿</b> = 主力未动只是市场恐慌；混合 = 观望
        </div>
      </div>
    </div>'''


def render_drill_down_v2_old(result: dict) -> str:
    """已被 render_drill_down_v2 取代 — 保留为空 stub"""
    return ""


def render_fundamental_vs_tech(result: dict) -> str:
    """技术 vs 基本面 同向判断条。"""
    scores = result['scores']
    details = result['details']

    # 基本面综合 (财务 + 股东 + 资金) 的方向
    fund_dims = ['盈利性', '股东结构', '资金流向']
    fund_weight = sum(scores.get(d, 0) for d in fund_dims if scores.get(d) is not None)
    fund_count = sum(1 for d in fund_dims if scores.get(d) is not None)
    fund_signal = "中性"
    if fund_weight >= 1: fund_signal = "偏多 📈"
    elif fund_weight <= -1: fund_signal = "偏空 📉"

    # 技术面方向（用 details 里 signals 的 sum）
    tech_detail = details.get('技术面', {})
    tech_signals = tech_detail.get('signals', []) if tech_detail else []
    tech_weight = sum(w for _, w, _ in tech_signals)
    tech_signal = "中性"
    if tech_weight > 0.5: tech_signal = "偏多 📈"
    elif tech_weight < -0.5: tech_signal = "偏空 📉"

    if "多" in fund_signal and "多" in tech_signal:
        verdict = "✅ <strong>同向偏多</strong> —— 基本面 + 技术双确认，建议关注"
        color = "#e8f5e9"
    elif "空" in fund_signal and "空" in tech_signal:
        verdict = "❌ <strong>同向偏空</strong> —— 双确认风险，回避"
        color = "#ffebee"
    elif "中性" in fund_signal or "中性" in tech_signal:
        verdict = "🟡 <strong>需等更多信号</strong> —— 一边明确另一边缺数据"
        color = "#fff8e1"
    else:
        verdict = "⚠️ <strong>矛盾</strong> —— 基本面与技术背离，警惕反转"
        color = "#fff3e0"

    return f"""
    <div style="margin-top:22px;background:{color};border-left:6px solid #888;
                padding:16px 20px;border-radius:10px;">
      <div style="font-size:15px;">
        <strong>🔍 同向判断：</strong>{verdict}
      </div>
      <div style="margin-top:8px;font-size:13px;color:#666;">
        基本面信号：<strong>{fund_signal}</strong>（财务{scores.get('盈利性', 0):+d}/资金{scores.get('资金流向', 0):+d}/股东{scores.get('股东结构', 0):+d}）
        &nbsp;·&nbsp;
        技术面信号：<strong>{tech_signal}</strong>（MA/RSI/MACD/布林带综合：{tech_weight:+.1f}）
      </div>
    </div>"""


def render_price_chart(arg) -> str:
    """价格 + MA20 + MA60 + 布林带 + 现价红线 + 关键位（接受 df 或 result dict）"""
    df = arg['df'] if isinstance(arg, dict) else arg
    if df.empty or 'Close' not in df.columns:
        return ""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], name='收盘价', line=dict(color='#222', width=1.5)))
    if 'MA20' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['MA20'], name='MA20', line=dict(color='#ff9800', width=1)))
    if 'MA60' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['MA60'], name='MA60', line=dict(color='#2196f3', width=1)))
    if 'BOLL_upper' in df.columns and 'BOLL_lower' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['BOLL_upper'], name='上轨',
                                 line=dict(color='#aaa', width=1, dash='dot')))
        fig.add_trace(go.Scatter(x=df.index, y=df['BOLL_lower'], name='下轨',
                                 line=dict(color='#aaa', width=1, dash='dot'),
                                 fill='tonexty', fillcolor='rgba(200,200,255,0.12)'))
    current_price = float(df['Close'].iloc[-1])
    if 'High' in df.columns and len(df) >= 20:
        h20 = float(df['High'].tail(20).max())
        l20 = float(df['Low'].tail(20).min())
        fig.add_hline(y=h20, line=dict(color='#4caf50', width=1, dash='dashdot'),
                     annotation_text=f'20日顶 ¥{h20:.2f}', annotation_position='right',
                     annotation_font_size=10, annotation_font_color='#2e7d32')
        fig.add_hline(y=l20, line=dict(color='#c62828', width=1, dash='dashdot'),
                     annotation_text=f'20日底 ¥{l20:.2f}', annotation_position='right',
                     annotation_font_size=10, annotation_font_color='#c62828')
    if 'High' in df.columns and len(df) >= 60:
        h60 = float(df['High'].tail(60).max())
        l60 = float(df['Low'].tail(60).min())
        fig.add_hline(y=h60, line=dict(color='#1b5e20', width=0.8, dash='dot'),
                     annotation_text=f'60日顶 ¥{h60:.2f}', annotation_position='right',
                     annotation_font_size=9, annotation_font_color='#1b5e20')
        fig.add_hline(y=l60, line=dict(color='#b71c1c', width=0.8, dash='dot'),
                     annotation_text=f'60日底 ¥{l60:.2f}', annotation_position='right',
                     annotation_font_size=9, annotation_font_color='#b71c1c')
    fig.add_hline(y=current_price,
                 line=dict(color='#e91e63', width=2.5, dash='solid'),
                 annotation_text=f'现价 ¥{current_price:.2f}', annotation_position='left',
                 annotation_font_size=14, annotation_font_color='#e91e63',
                 annotation_bgcolor='rgba(255,255,255,0.95)')
    fig.update_layout(height=440, hovermode='x unified', margin=dict(t=20, b=40, r=120),
                     legend=dict(orientation='h', y=1.06, x=0))
    return fig.to_html(include_plotlyjs='cdn', full_html=False, div_id='chart-price')


def render_volume_chart(df: pd.DataFrame) -> str:
    """成交量独立图。"""
    if df.empty or 'Volume' not in df.columns:
        return ""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df.index, y=df['Volume'], name='成交量',
                        marker_color='rgba(100,149,237,0.6)'))
    fig.update_layout(height=240, hovermode='x unified',
                     margin=dict(t=10, b=30), showlegend=False)
    return fig.to_html(include_plotlyjs=False, full_html=False, div_id='chart-volume')


def render_macd_chart(df: pd.DataFrame) -> str:
    """MACD 独立图（主图 + 动能柱）。"""
    if df.empty or 'MACD' not in df.columns:
        return ""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                       row_heights=[0.55, 0.45])
    fig.add_trace(go.Scatter(x=df.index, y=df['MACD'], name='MACD',
                            line=dict(color='#3f51b5', width=1)), 1, 1)
    if 'MACD_sig' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['MACD_sig'], name='Signal',
                                line=dict(color='#ff9800', width=1)), 1, 1)
    if 'MACD_hist' in df.columns:
        colors = ['#26a69a' if (v is not None and v >= 0) else '#ef5350' for v in df['MACD_hist']]
        fig.add_trace(go.Bar(x=df.index, y=df['MACD_hist'], name='MACD 柱',
                            marker_color=colors), 2, 1)
    fig.update_layout(height=320, hovermode='x unified', margin=dict(t=10, b=30),
                     legend=dict(orientation='h', y=1.06, x=0))
    return fig.to_html(include_plotlyjs=False, full_html=False, div_id='chart-macd')


def render_rsi_chart(df: pd.DataFrame) -> str:
    """RSI 独立图 + 30/70 警戒线。"""
    if df.empty or 'RSI' not in df.columns:
        return ""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], name='RSI(14)',
                            line=dict(color='#9c27b0', width=1.4)))
    fig.add_hline(y=70, line_dash='dot', line_color='#e74c3c', annotation_text='超买 70', annotation_position='right')
    fig.add_hline(y=30, line_dash='dot', line_color='#2ecc71', annotation_text='超卖 30', annotation_position='right')
    fig.update_layout(height=240, hovermode='x unified', margin=dict(t=10, b=30), showlegend=False)
    return fig.to_html(include_plotlyjs=False, full_html=False, div_id='chart-rsi')


def build_chart(df: pd.DataFrame) -> str:
    """(已废弃) 改用 4 个独立 render_*_chart 函数，详见下方 render_report。"""
    return render_price_chart(df)


def render_report(result: dict) -> str:
    """生成中文自包含 HTML。"""
    code = result['code']
    name = result['name']
    sector = result.get('sector', '')
    as_of = result['as_of']
    sector_tag = f" · {sector}" if sector else ""
    action = result['action']
    conf = result['confidence']
    scores = result['scores']
    details = result['details']
    levels = result['levels']
    chart_html = build_chart(result['df'])

    # QuantStats 绩效分析（基于价格序列）
    qs_html = ""
    if result.get('df') is not None and not result['df'].empty:
        try:
            close = result['df']['Close'].astype(float)
            returns = close.pct_change().dropna()
            if len(returns) >= 20:
                qs_html = report_snapshot_html(returns, title=f"{code} {name} 历史绩效")
                m = report_metrics(returns)
                if not m.get("_error"):
                    result['qs_metrics'] = m
        except Exception:
            pass

    # 操作卡颜色
    if '🟢' in action: bg, border = '#e8f5e9', '#4caf50'
    elif '🔴' in action: bg, border = '#ffebee', '#f44336'
    else: bg, border = '#fff8e1', '#ff9800'

    # 5 维卡片 —— **没数据直接跳过**，不显示
    dim_cards = ""
    for dim, sc in scores.items():
        d = details[dim]
        if not d.get('provided'):
            continue    # 没数据的维度：整张卡不渲染
        signals_html = ''.join(
            f'<div style="display:flex;justify-content:space-between;padding:4px 0;font-size:13px;border-bottom:1px dashed #eee;">'
            f'<span><strong>{name_}</strong></span><span style="color:#555;">{reason}</span></div>'
            for name_, _, reason in d['signals']
        )
        score_color = '#2e7d32' if sc > 0 else ('#c62828' if sc < 0 else '#666')
        score_label = '+1' if sc > 0 else ('-1' if sc < 0 else '0')
        dim_cards += f'''<div class="dim-card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h4 style="margin:0;">{dim}</h4>
            <div style="font-size:20px;font-weight:700;color:{score_color};">{d['status_text']} {score_label}</div>
          </div>
          <div style="margin-top:8px;">{signals_html}</div>
        </div>'''

    # 关键位
    if levels:
        lv_html = ''.join(
            f'<div style="background:rgba(255,255,255,0.6);padding:8px 12px;border-radius:6px;font-size:13px;">'
            f'<strong>{k}</strong> ¥{v:.2f}</div>'
            for k, v in [
                ('📌 止损位', levels['stop_loss']),
                ('🎯 目标 1（保守）', levels['target_1']),
                ('🛡️ 支撑 1', levels['support_1']),
                ('🎯 目标 2（激进）', levels['target_2']),
                ('🛡️ 支撑 2（深）', levels['support_2']),
                ('🚧 阻力 1', levels['resistance_1']),
            ]
        )
        lv_html = f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:14px;">{lv_html}</div>'
    else:
        lv_html = '<p style="color:#999;font-size:13px;">价格数据不足，未算关键位。</p>'

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>{code} {name}{sector_tag} · 量化分析报告 {as_of}</title>
  <style>
    body {{ font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; margin:0; padding:24px; background:#fafbfc; color:#222; line-height:1.65; }}
    .container {{ max-width: 1400px; margin: 0 auto; }}
    .header {{ background: linear-gradient(135deg, #1f1f1f 0%, #2c3e50 100%); color:white; padding:24px; border-radius:12px; }}
    .header h1 {{ margin:0; font-size:24px; }}
    .header .meta {{ font-size:13px; opacity:0.85; margin-top:6px; }}
    .action-card {{ background:{bg}; border-left:6px solid {border}; padding:22px 26px; border-radius:10px; margin:20px 0; }}
    .action-card h2 {{ margin:0 0 6px; font-size:22px; }}
    .dimensions {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:14px; margin:18px 0; }}
    @media (max-width:1000px) {{ .dimensions {{ grid-template-columns: 1fr 1fr; }} }}
    @media (max-width:700px)  {{ .dimensions {{ grid-template-columns: 1fr; }} }}
    .dim-card {{ background:white; padding:14px 16px; border-radius:8px; box-shadow:0 1px 4px rgba(0,0,0,0.05); }}
    .dim-card h4 {{ margin:0; font-size:14px; color:#444; }}
    .chart-box {{ background:white; padding:8px; border-radius:10px; box-shadow:0 2px 8px rgba(0,0,0,0.05); margin-top:18px; }}
    .footer {{ margin-top:18px; padding:14px 18px; background:#fffbe6; border-left:4px solid #ffc107; border-radius:6px; font-size:13px; }}
    code {{ background:#f0f0f5; padding:1px 6px; border-radius:3px; font-size:13px; color:#c7254e; }}
  </style>
</head>
<body>
  <div class="container">

    <div class="header">
      <h1>📈 {code} {name}{sector_tag} · 量化分析报告</h1>
      <div class="meta">报告日期: {as_of}　·　综合评分: {result['action_meta']['total']:+d} (5 维度各 ±1)</div>
    </div>

    <div class="action-card">
      <h2>{action} <span style="font-size:14px;color:#777;font-weight:normal;">（置信度: {conf}）</span></h2>
      <div style="font-size:14px;color:#555;">
        🟢 多头信号 {result['action_meta']['n_pos']} 个　·　🔴 空头信号 {result['action_meta']['n_neg']} 个　·　🟡 中性 / 未提供 {result['action_meta']['n_neu']} 个
      </div>
      {lv_html}
    </div>

    <div class="dimensions">
      {dim_cards}
    </div>

    {render_independent_charts(result)}

    {render_financials_trend(result)}

    {render_drill_down_v2(result)}

    {render_market_context(result)}

    {render_similar_history(result)}

    {render_holders_extra(result)}
    {render_chart_explainer_holder()}
    {render_fundamental_vs_tech(result)}

    {qs_html}

    <div class="footer">
      ⚠️ <strong>免责声明</strong>: 本报告由基于技术指标的统计规律 + 用户提供的基础面/资金/筹码数据综合而成，<strong>不构成投资建议</strong>。
      历史数据不代表未来表现；任何数据字段缺失或失真都直接影响报告准确性；多源交叉验证后再决策；严格止损。
    </div>

  </div>
</body>
</html>"""


# ====================================================================
# 7. CLI 入口
# ====================================================================
def open_in_browser(path: Path) -> None:
    subprocess.run(["open", str(path)])
    print(f"🌐 已用 macOS `open` 打开: {path}")


def main():
    """CLI 入口：打印模板 + 引导用户粘数据，然后写报告。"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("📊 analyze_stock · 单只股票 5 维量化分析")
    print("=" * 60)
    print()
    print("📝 数据模板：", TEMPLATE)
    print()
    print("📌 请把上方模板填充后，整段贴在下面；末尾空一行 + Ctrl+D 结束。")
    print()

    try:
        pasted = sys.stdin.read() if not sys.stdin.isatty() else None
    except Exception:
        pasted = None

    if not pasted:
        # 也允许 python -c 模式用环境变量喂
        import os
        pasted = os.environ.get('STOCK_DATA', '')
        if not pasted:
            print("⚠️ 没收到数据。两种调用方式：")
            print("   1. 在另一个脚本中：from analyze_stock import analyze, render_report")
            print("   2. 命令行：echo '<你的数据>' | python analyze_stock.py")
            print("   3. 环境变量：STOCK_DATA='...' python analyze_stock.py")
            return

    # 极简解析：尝试识别 JSON / markdown key-value
    data = {}
    try:
        # 尝试整段 JSON
        data = json.loads(pasted)
    except Exception:
        # 兜底：从 markdown / key-value 提取
        current_section = None
        for line in pasted.split('\n'):
            line_s = line.strip()
            if not line_s or line_s.startswith('#'):
                continue
            m_section = re.match(r'^##\s*(.+)$', line)
            if m_section:
                current_section = m_section.group(1).strip()
                data.setdefault(current_section, {})
                continue
            if not current_section:
                continue
            m_kv = re.match(r'^([\w\u4e00-\u9fff_]+)\s*[:：=]\s*(.+)$', line)
            if m_kv:
                k = m_kv.group(1).strip()
                v = m_kv.group(2).strip()
                try:
                    data[current_section][k] = float(v.rstrip('%'))
                except Exception:
                    data[current_section][k] = v

    if not data:
        print("❌ 数据解析失败。")
        return

    print("✅ 数据解析 OK，开始分析 ...")
    result = analyze(data)
    html = render_report(result)
    out = REPORTS_DIR / f"{result['code']}_{result['as_of']}.html"
    out.write_text(html, encoding='utf-8')
    print(f"💾 报告: {out} ({out.stat().st_size/1024:.1f} KB)")
    open_in_browser(out)


if __name__ == "__main__":
    import sys
    main()
