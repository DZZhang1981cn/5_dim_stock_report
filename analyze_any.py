"""
analyze_any.py — 通用股票量化分析入口

用法：
    conda activate qwen-data-video
    cd ~/Desktop/《量化策略学习》/
    python analyze_any.py 600415
    python analyze_any.py 002344         # 海宁皮城
    python analyze_any.py 000001         # 平安银行 (未配同业组，跳过行业对比)
    python analyze_any.py 000001 002344  # 批量

设计：通用股票适配，PEER_GROUPS 包含的票全功能；未配置的票跳过行业对比但其他维度都跑。
输出：~/Desktop/《量化策略学习》/reports/<code>_<date>_v12.html
"""
import sys
from pathlib import Path
from datetime import datetime
import subprocess

# 与 qwen-data-video env 同步
from fetch_stock_data import (fetch_all, fetch_sector_comparison, fetch_index_change,
                               get_sector, fetch_price, fetch_announcements,
                               compute_volume_expansion, compute_proxy_industry_index,
                               fetch_news_summary)
from analyze_stock import analyze, render_report


def analyze_one(code: str) -> Path:
    """单只股票 → 出报告。返回报告路径。"""
    print(f"\n{'='*60}\n📊 分析 {code}\n{'='*60}")
    print("📡 fetch_all (价格+财务+股东) ...")
    data = fetch_all(code)

    # 通用：股票名查询（不带 fetcher 因为是 GBK 编码坑）
    # 用户可手动在 DATA_TEMPLATE.md 里贴上正确的名
    if not data.get('name'):
        # 兜底：用财务里的 SECURITY_NAME_ABBR
        fin = data.get('financials') or {}
        data['name'] = fin.get('extra', {}).get('name_abbr', code) if fin else code

    # 同业 / 行业代理（仅 PEER_GROUPS 里有才跑）
    print("📡 同业对比 ...")
    data['sector_comparison'] = fetch_sector_comparison(code) if code in PEER_GROUPS_INDICATOR else {}
    print("📡 行业代理指数 ...")
    data['industry_proxy'] = compute_proxy_industry_index(code) if code in PEER_GROUPS_INDICATOR else {}

    # 大盘背景对比
    print("📡 大盘对比（沪/沪300/深/创业） ...")
    df60, _ = fetch_price(code)
    stock_ret_60d = 0.0
    if not df60.empty and len(df60) >= 60:
        stock_ret_60d = (float(df60['Close'].iloc[-1]) - float(df60['Close'].iloc[-60])) / float(df60['Close'].iloc[-60]) * 100
    data['market_context'] = {
        'stock_ret_60d': round(stock_ret_60d, 2),
        'idx_sh000001': fetch_index_change('sh000001', 60),
        'idx_sh000300': fetch_index_change('sh000300', 60),
        'idx_sz399001': fetch_index_change('sz399001', 60),
        'idx_sz399006': fetch_index_change('sz399006', 60),
    }

    # === 下钻 #2 数据 ===
    print("📡 公告 + 情感分析 ...")
    data['news_summary'] = fetch_news_summary(code, days=30)
    print("📡 量能扩展 ...")
    data['volume_expansion'] = compute_volume_expansion(df60)

    print()
    result = analyze(data)
    result['sector'] = get_sector(code)  # 板块标签
    print(f"🎯 {result['action']}  ({result['confidence']})")
    print(f"   总分: {result['action_meta']['total']:+d}")
    print(f"   各维: " + ', '.join(f"{k}={v:+d}" for k, v in result['scores'].items()))

    # 输出 HTML
    reports_dir = Path("~/Desktop/《量化策略学习》/reports").expanduser()
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = reports_dir / f"{code}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_v12.html"
    out.write_text(render_report(result), encoding='utf-8')
    print(f"\n💾 {out}  ({out.stat().st_size/1024:.1f} KB)")
    subprocess.run(['open', str(out)])
    print("🌐 已开浏览器")
    return out


# 借用 fetcher 的 PEER_GROUPS 做查表
from fetch_stock_data import PEER_GROUPS
PEER_GROUPS_INDICATOR = set(PEER_GROUPS.keys())


def main():
    if len(sys.argv) < 2:
        print("用法: python analyze_any.py <代码1> [代码2] ...")
        print("  例如: python analyze_any.py 600415")
        print("        python analyze_any.py 600415 002344 000001")
        sys.exit(1)

    codes = [c.strip() for c in sys.argv[1:] if c.strip()]
    results = []
    for code in codes:
        if not code.isdigit() or len(code) != 6:
            print(f"⚠️  跳过 {code}：股票代码必须是 6 位数字")
            continue
        try:
            out = analyze_one(code)
            results.append((code, out))
        except Exception as e:
            print(f"❌ {code} 失败: {e}")
            import traceback; traceback.print_exc()

    print("\n" + "="*60)
    print("📋 批量完成")
    print("="*60)
    for code, p in results:
        print(f"  {code} → {p}")


if __name__ == "__main__":
    main()
