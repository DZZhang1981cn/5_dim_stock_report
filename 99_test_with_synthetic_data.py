"""
99_test_with_synthetic_data.py
==============================
用途：当实时行情数据源不可达（akshare / baostock / yfinance 都失败）时，
用 numpy 生成合成 OHLCV 数据，先把 02_backtest 的整套流水线跑通。
这是 02_backtest_MA20_breakout.py 的预演，验证逻辑无误。

执行：
    conda activate qwen-data-video
    cd ~/Desktop/《量化策略学习》/
    python 99_test_with_synthetic_data.py

⚠️ 输出仅用于"流水线测试"，**不是真实回测结论**。网络恢复后请改跑 02_backtest。
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import vectorbt as vbt

# === 固定随机种子，确保结果可复现 ===
np.random.seed(42)

# === 项目路径（与 02_backtest 一致）===
PROJECT_ROOT = Path("~/Desktop/《量化策略学习》").expanduser()
CACHE_DIR    = PROJECT_ROOT / "缓存"
OUTPUT_DIR   = PROJECT_ROOT / "输出" / f"synthetic_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_synthetic_ohlcv(n_days: int = 600) -> pd.DataFrame:
    """
    生成 n_days 行合成 OHLCV 数据。
    几何布朗运动 + 合理波动率，模拟股票走势。
    """
    print(f"🎲 生成 {n_days} 天合成 OHLCV 数据 ...")

    # 日对数收益率: 均值 0.05% / 天，波动率 2%（A股典型）
    daily_returns = np.random.normal(loc=0.0005, scale=0.02, size=n_days)

    # 起始价 10 元，累乘得到价格序列
    close = 10 * np.exp(np.cumsum(daily_returns))

    # OHLC 用 close 反推（简单模型）
    # 高 = close * (1 + |noise|), 低 = close * (1 - |noise|)
    intraday_range = np.abs(np.random.normal(0, 0.015, size=n_days))
    high = close * (1 + intraday_range)
    low  = close * (1 - intraday_range)
    # 开盘 = 前一日 close（jitter 一下，避免所有 open = close.shift(1)）
    open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + np.random.normal(0, 0.005, size=n_days))
    # 成交量：与绝对日收益率成正比
    volume = np.abs(daily_returns) * 1e7 + np.random.uniform(5e6, 1e7)

    # 业务日期索引（跳过周末）
    dates = pd.bdate_range(end=datetime.today().date(), periods=n_days)

    df = pd.DataFrame({
        "开盘": open_, "最高": high, "最低": low, "收盘": close, "成交量": volume
    }, index=dates)
    df.index.name = "日期"

    print(f"   {df.index[0].date()} → {df.index[-1].date()}, {len(df)} 行")
    print(f"   起始价: {close[0]:.2f}, 结束价: {close[-1]:.2f}")
    return df


def main():
    print("=" * 60)
    print("🧪 合成数据回测（验证流水线）")
    print("=" * 60)
    print()

    # 1. 生成数据
    df = generate_synthetic_ohlcv(600)

    # 2. 写缓存 parquet（与 02 一样的命名规约，证明 I/O 通路对）
    cache_path = CACHE_DIR / "synthetic_xxx_daily_600days_qfq.parquet"
    df.to_parquet(cache_path)
    print(f"💾 缓存写入: {cache_path.name} ({cache_path.stat().st_size/1024:.1f} KB)")

    # 3. 信号（与 02 完全一致）
    close = df["收盘"]
    ma20 = close.rolling(20).mean()
    entries = (close > ma20) & (close.shift(1) <= ma20.shift(1))
    exits   = (close < ma20) & (close.shift(1) >= ma20.shift(1))

    print(f"📊 信号: 买入 {entries.sum()} 次, 卖出 {exits.sum()} 次")

    # 4. 回测
    pf = vbt.Portfolio.from_signals(
        close=close, entries=entries, exits=exits,
        init_cash=100_000, freq="1D",
        fees=0.0, slippage=0.0
    )

    # 5. 简版报告（控制台）
    print()
    print("=" * 60)
    print("📊 流水线条目（5 段式中的核心指标）")
    print("=" * 60)
    print(f"区间:        {df.index[0].date()} → {df.index[-1].date()}")
    print(f"最终资产:    ¥{pf.final_value():,.2f}")
    print(f"总收益:      {pf.total_return():.2%}")
    print(f"年化收益:    {pf.annualized_return():.2%}")
    print(f"夏普比率:    {pf.sharpe_ratio():.2f}")
    print(f"最大回撤:    {pf.max_drawdown():.2%}")
    print(f"胜率:        {pf.trades.win_rate():.2%}")
    print(f"交易次数:    {pf.trades.count()}")

    # 6. 写出 Plotly 收益曲线 HTML
    fig = pf.plot()
    html_path = OUTPUT_DIR / "equity_curve.html"
    fig.write_html(html_path)
    print()
    print(f"💾 收益曲线 → {html_path}")
    print()
    print("=" * 60)
    print("✅ 流水线验证通过！网络恢复后：python 02_backtest_MA20_breakout.py 跑真实数据")
    print("=" * 60)


if __name__ == "__main__":
    main()
