"""
test_analyze_stock.py
======================
烟测 5 维分析全链路（用合成数据，不需要网络）。
对应规范：`~/.qwen/memories/reference/QUANT_RULE.md` §10.

执行：
    conda activate qwen-data-video
    cd ~/Desktop/《量化策略学习》/
    python test_analyze_stock.py
"""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from datetime import datetime

# 把同目录的 analyze_stock 当模块 import
import sys
sys.path.insert(0, str(Path(__file__).parent))
from analyze_stock import analyze, render_report


PROJECT_ROOT = Path("~/Desktop/《量化策略学习》").expanduser()
REPORTS_DIR  = PROJECT_ROOT / "reports"


def synth_data(seed: int = 42) -> dict:
    """造一组合理 A 股风格的合成数据，跑通 5 维分析。"""
    np.random.seed(seed)

    # 价格：600 天几何布朗
    daily_returns = np.random.normal(0.0005, 0.02, 600)
    close = 10 * np.exp(np.cumsum(daily_returns))
    dates = pd.bdate_range(end=datetime.today().date(), periods=600)
    df = pd.DataFrame({"Close": close}, index=dates)
    csv_text = "date,close\n" + "\n".join(f"{d.strftime('%Y-%m-%d')},{c:.2f}"
                                             for d, c in zip(df.index, df['Close']))

    return {
        "code": "DEMO01",
        "name": "合成 A",
        "as_of": df.index[-1].strftime("%Y-%m-%d"),

        # 5 维：故意造一组"略偏多"的画像
        "financials": {
            "roe_ttm": 12.5,            # 中等偏好
            "gross_margin_pct": 32.0,   # 健康
            "net_margin_pct": 15.5,
            "revenue_yoy_pct": 8.2,     # 增长
            "net_profit_yoy_pct": 12.0, # 增长
            "eps_ttm": 1.85,
            "pe_ttm": 14.5,             # 估值合理
        },
        "shareholders": {
            "count_current": 200000,
            "count_change_qoq_pct": -4.5,    # 户数减 = 筹码集中
            "top10_holding_pct": 56.0,
        },
        "chip_distribution": {
            "avg_cost": float(close[-1]) * 0.94,    # 平均成本低 → 接近现价
            "current_price": float(close[-1]),
            "concentration_90_pct": 15.0,
        },
        "fund_flow": {
            "main_net_5d_yi": 1.8,       # 主力净流入
            "main_net_20d_yi": 0.5,
            "north_net_5d_yi": 0.7,      # 北向净流入
            "retail_net_5d_yi": -2.5,    # 散户净流出（被吸筹）
        },
        "price_data_text": csv_text,
    }


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data = synth_data()
    print("✅ 合成数据生成 OK")
    print(f"   标的: {data['name']} ({data['code']})")
    print(f"   价格: 600 天, 末价 ¥{data['chip_distribution']['current_price']:.2f}")

    result = analyze(data)
    print()
    print("=" * 50)
    print(f"🎯 综合: {result['action']}")
    print(f"   置信度: {result['confidence']}")
    print(f"   总分: {result['action_meta']['total']:+d}")
    print(f"   各维: " + ", ".join(f"{k}={v:+d}" for k, v in result['scores'].items()))
    print("=" * 50)

    html = render_report(result)
    out = REPORTS_DIR / f"demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    out.write_text(html, encoding='utf-8')
    print(f"\n💾 报告: {out} ({out.stat().st_size/1024:.1f} KB)")
    subprocess.run(["open", str(out)])
    print("🌐 已交给 macOS open")


if __name__ == "__main__":
    main()
