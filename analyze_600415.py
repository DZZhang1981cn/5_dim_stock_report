"""一次性：自动抓 + analyze + 出报告 (v13: 8 维 = 5 原 + 情绪/大盘/行业)"""
from pathlib import Path
import subprocess
from datetime import datetime
from fetch_stock_data import (fetch_all, fetch_sector_comparison, fetch_index_change,
                               fetch_price, fetch_announcements,
                               compute_volume_expansion, compute_proxy_industry_index,
                               fetch_news_summary, fetch_market_context, fetch_industry_relative)
from analyze_stock import analyze, render_report

CODE = '600415'

data = fetch_all(CODE)
data['name'] = '义乌小商品城'
data['sector_comparison'] = fetch_sector_comparison(CODE)

# 大盘背景对比
df60, _ = fetch_price(CODE)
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

# === 第 2 阶段下钻数据 ===
print("📡 抓公告 / 情绪 / 大盘 / 行业...")
data['announcements'] = fetch_announcements(CODE, max_pages=3, max_days=30)
data['news_summary']    = fetch_news_summary(CODE, days=30)
data['market_context']  = fetch_market_context(30)
data['industry_relative'] = fetch_industry_relative(CODE)
data['volume_expansion']  = compute_volume_expansion(df60)
data['industry_proxy']    = compute_proxy_industry_index(CODE)

print()
result = analyze(data)
print(f'🎯 {result["action"]}')
print(f'   置信度: {result["confidence"]}')
print(f'   总分: {result["action_meta"]["total"]:+d} (8 维)')
print(f'   各维: ' + ', '.join(f'{k}={v:+d}' for k, v in result['scores'].items()))
print()
sh = data.get('shareholders') or {}
print(f'户数 {sh.get("count_current"):,}  Top10={sh.get("top10_holding_pct")}%')
fin = data.get('financials') or {}
print(f'ROE TTM {fin.get("roe_ttm")}%  净利同比 +{fin.get("net_profit_yoy_pct")}%')
mc = data.get('market_context', {})
print(f'大盘 30 天: {mc.get("summary", "")}')
ns = data.get('news_summary', {})
print(f'公告情绪: 利好 {ns.get("positive", 0)} / 利空 {ns.get("negative", 0)}  sentiment={ns.get("sentiment", 0)}')
ir = data.get('industry_relative', {})
print(f'行业相对: 标的 30d {ir.get("target_ret", 0):.2f}%  vs 同业 {ir.get("peer_avg", 0):.2f}%')

out_dir = Path('~/Desktop/《量化策略学习》/reports').expanduser()
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / f"{data['code']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_v13.html"
out.write_text(render_report(result), encoding='utf-8')
print(f'\n💾 {out}')
subprocess.run(['open', str(out)])
print('🌐 已开')
