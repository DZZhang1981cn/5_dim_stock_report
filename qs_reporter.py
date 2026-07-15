"""
qs_reporter.py
==============
quantstats 封装工具：将价格序列 / 收益率直接输出为中文绩效报告或指标 dict。

用法：
    from qs_reporter import report_metrics, report_cn_html, report_snapshot_html
    m = report_metrics(returns)           # {"sharpe": 0.82, ...}
    html = report_cn_html(returns, code="600415")  # 全中文 HTML 报告
    html = report_snapshot_html(returns)  # 嵌入式快照卡片

依赖：pip install quantstats（已在 qwen-data-video 环境安装）
"""

import warnings
import io
import base64
from pathlib import Path

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)


# ====================================================================
# 1. 核心指标提取（返回 dict，可嵌入任何 HTML 报告）
# ====================================================================
def report_metrics(returns: pd.Series) -> dict:
    """
    从日收益率序列提取关键指标。

    Args:
        returns: pd.Series with DatetimeIndex, daily returns (e.g. close.pct_change().dropna())

    Returns:
        {"sharpe": float, "sortino": float, "cagr": float, "max_dd": float,
         "calmar": float, "volatility": float, "win_rate": float, ...}
    """
    import quantstats as qs

    if returns.empty or len(returns) < 5:
        return {"_error": "insufficient data (<5 data points)"}

    # quantstats 对输入的严格要求：pd.Series, DatetimeIndex, float
    if not isinstance(returns.index, pd.DatetimeIndex):
        returns = returns.copy()
        returns.index = pd.to_datetime(returns.index)
    returns = returns.astype(float).dropna()

    if len(returns) < 5:
        return {"_error": "insufficient data after cleaning"}

    # 压缩模式：不打印到 stdout
    try:
        m = {
            "sharpe":     round(float(qs.stats.sharpe(returns)), 3),
            "sortino":    round(float(qs.stats.sortino(returns)), 3),
            "cagr":       round(float(qs.stats.cagr(returns)) * 100, 2),
            "max_dd":     round(float(qs.stats.max_drawdown(returns)) * 100, 2),
            "calmar":     round(float(qs.stats.calmar(returns)), 3),
            "volatility": round(float(qs.stats.volatility(returns)) * 100, 2),
            "win_rate":   round(float(qs.stats.win_rate(returns)) * 100, 1),
            "best_day":   round(float(qs.stats.best(returns)) * 100, 2),
            "worst_day":  round(float(qs.stats.worst(returns)) * 100, 2),
            "avg_return": round(float(qs.stats.avg_return(returns)) * 100, 3),
            "n_days":     len(returns),
        }
        # 可能失败的指标（需要足够数据）
        try:
            m["profit_factor"] = round(float(qs.stats.profit_factor(returns)), 2)
        except Exception:
            m["profit_factor"] = None
        try:
            m["cvar_95"] = round(float(qs.stats.conditional_value_at_risk(returns)) * 100, 2)
        except Exception:
            m["cvar_95"] = None
    except Exception as e:
        return {"_error": str(e)}

    return m


# ====================================================================
# 2. 生成独立 HTML tearsheet（自包含，自动浏览器打开）
# ====================================================================
def report_tearsheet(returns: pd.Series, title: str = "策略绩效报告",
                     output_path: str = None, open_browser: bool = False) -> str:
    """
    生成 quantstats 原生英文 tearsheet（已不推荐，请用 report_cn_html）。

    Args:
        returns: pd.Series with DatetimeIndex, daily returns
        title: 报告标题
        output_path: 输出路径（None 则返回 HTML 字符串）
        open_browser: 是否自动打开浏览器

    Returns:
        HTML 字符串（当 output_path=None）或文件路径
    """
    import quantstats as qs

    if not isinstance(returns.index, pd.DatetimeIndex):
        returns = returns.copy()
        returns.index = pd.to_datetime(returns.index)
    returns = returns.astype(float).dropna()

    if output_path:
        qs.reports.html(returns, title=title, output=output_path)
        if open_browser:
            import subprocess
            subprocess.run(["open", str(output_path)])
        return output_path
    else:
        buf = io.StringIO()
        qs.reports.html(returns, title=title, output=buf)
        return buf.getvalue()


# ====================================================================
# 2b. 全中文量化绩效报告（替代原生英文 tearsheet）
# ====================================================================
def _fig_to_b64(fig, dpi=120) -> str:
    """matplotlib Figure → base64 PNG"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode('utf-8')
    import matplotlib.pyplot as plt
    plt.close(fig)
    return b64


def _explain_sharpe(v: float) -> str:
    if v < 0:     return "亏损，风险收益倒挂"
    if v < 0.5:   return "偏低，收益勉强覆盖风险"
    if v < 1.0:   return "一般，及格线附近"
    if v < 2.0:   return "不错，超过多数理财产品"
    return "优秀，风险调整后收益很高"


def _explain_maxdd(v: float) -> str:
    vv = abs(v)
    if vv < 10:   return "回撤很小，走势平稳"
    if vv < 20:   return "正常波动范围"
    if vv < 35:   return "回撤较大，需关注"
    if vv < 50:   return "回撤严重，经历过大幅下跌"
    return "回撤极大，风险很高"


def _explain_calmar(v: float) -> str:
    if v < 0:     return "负值，收益为负"
    if v < 0.3:   return "偏低，回撤吃掉大部分收益"
    if v < 0.7:   return "一般"
    if v < 1.5:   return "不错，收益能覆盖回撤"
    return "优秀，收益远超回撤"


def _explain_winrate(v: float) -> str:
    if v < 45:    return "偏低，亏多赚少"
    if v < 50:    return "接近五五开"
    if v < 55:    return "正常，略超一半"
    return "较高，盈利日偏多"


def report_cn_html(returns: pd.Series, code: str = "", name: str = "",
                   output_path: str = None, close: pd.Series = None) -> str:
    """
    生成全中文量化绩效报告（自包含 HTML）。

    报告内容：
    - 核心指标卡片（夏普 / 回撤 / 年化 / 波动率 / 胜率，每项配大白话解释）
    - 累计收益曲线（本金 1 万元起步）
    - 回撤曲线（标出最大回撤日期和幅度）
    - 月度收益热力图
    - 日收益分布图
    - 风险提醒

    Args:
        returns: 日收益率 Series (DatetimeIndex)
        code: 股票代码
        name: 股票名称
        output_path: 输出路径（None 则返回 HTML 字符串）
        close: 原始收盘价 Series（可选，用于显示总涨幅和价格区间）

    Returns:
        HTML 字符串或文件路径
    """
    import quantstats as qs
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    # 中文字体
    plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'STHeiti', 'Arial Unicode MS', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False

    if not isinstance(returns.index, pd.DatetimeIndex):
        returns = returns.copy()
        returns.index = pd.to_datetime(returns.index)
    returns = returns.astype(float).dropna()

    m = report_metrics(returns)
    if m.get("_error"):
        html = f'<html><body><p style="color:red;">指标计算失败: {m["_error"]}</p></body></html>'
        if output_path:
            Path(output_path).write_text(html, encoding='utf-8')
        return html

    label = f"{code} {name}".strip() if code else "策略"

    # === 图 1：累计收益曲线（万元起步） ===
    fig1, ax1 = plt.subplots(figsize=(10, 4.5))
    cum = (1 + returns).cumprod() * 10000
    ax1.plot(cum.index, cum.values, color='#1976d2', linewidth=1.6, label=label)
    ax1.fill_between(cum.index, 10000, cum.values, where=(cum.values >= 10000),
                     color='#c8e6c9', alpha=0.3)
    ax1.fill_between(cum.index, 10000, cum.values, where=(cum.values < 10000),
                     color='#ffcdd2', alpha=0.3)
    ax1.axhline(y=10000, color='#999', linewidth=0.8, linestyle='--')
    ax1.set_title(f'{label} 累计收益（本金 1 万元起步）', fontsize=14, fontweight='bold', pad=14)
    ax1.set_ylabel('资产（元）')
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'¥{x:,.0f}'))
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)
    final_v = cum.iloc[-1]
    color_final = '#2e7d32' if final_v >= 10000 else '#c62828'
    ax1.annotate(f'最终 ¥{final_v:,.0f}\n({(final_v/10000-1)*100:+.1f}%)',
                 xy=(cum.index[-1], final_v), fontsize=11, fontweight='bold', color=color_final,
                 xytext=(20, 20), textcoords='offset points',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    img1 = _fig_to_b64(fig1)

    # === 图 2：回撤曲线 ===
    fig2, ax2 = plt.subplots(figsize=(10, 3.2))
    dd = qs.stats.to_drawdown_series(returns) * 100
    ax2.fill_between(dd.index, 0, dd.values, color='#ef5350', alpha=0.6)
    ax2.plot(dd.index, dd.values, color='#c62828', linewidth=1)
    ax2.set_title(f'{label} 回撤曲线（最大回撤 {m["max_dd"]:.1f}%）', fontsize=13, fontweight='bold', pad=10)
    ax2.set_ylabel('回撤 (%)')
    ax2.invert_yaxis()
    ax2.grid(True, alpha=0.3)
    # 标最大回撤
    dd_min_idx = dd.idxmin()
    dd_min_val = dd.min()
    ax2.annotate(f'最大回撤日\n{dd_min_idx.strftime("%Y-%m-%d")}\n{dd_min_val:.1f}%',
                 xy=(dd_min_idx, dd_min_val), fontsize=9, color='#b71c1c', fontweight='bold',
                 xytext=(0, -30), textcoords='offset points',
                 arrowprops=dict(arrowstyle='->', color='#b71c1c', lw=1.2))
    img2 = _fig_to_b64(fig2)

    # === 图 3：月度热力图 ===
    try:
        fig3 = qs.plots.monthly_heatmap(returns, title=f'{label} 月度收益热力图 (%)', show=False)
        img3 = _fig_to_b64(fig3, dpi=100)
    except Exception:
        img3 = None

    # === 图 4：日收益分布 ===
    fig4, ax4 = plt.subplots(figsize=(10, 3.5))
    ax4.hist(returns * 100, bins=50, color='#1976d2', alpha=0.7, edgecolor='white')
    ax4.axvline(x=0, color='#999', linewidth=0.8, linestyle='--')
    ax4.axvline(x=returns.mean() * 100, color='#c62828', linewidth=1.2, linestyle='-',
                label=f'日均 {returns.mean()*100:.3f}%')
    ax4.set_title(f'{label} 日收益分布', fontsize=13, fontweight='bold', pad=10)
    ax4.set_xlabel('日收益率 (%)')
    ax4.set_ylabel('天数')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    img4 = _fig_to_b64(fig4)

    # === 组装 HTML ===
    heat_html = f'<img src="data:image/png;base64,{img3}" style="width:100%;max-width:600px;border-radius:8px;" alt="月度热力图">' if img3 else ''
    total_return = (final_v / 10000 - 1) * 100

    metrics_cards = f"""
    <div class="metrics-grid">
      <div class="metric-card" style="border-left-color: #1976d2;">
        <div class="metric-value {('green' if m['sharpe']>1 else ('amber' if m['sharpe']>0 else 'red'))}">{m['sharpe']:.2f}</div>
        <div class="metric-label">夏普比率</div>
        <div class="metric-hint">{_explain_sharpe(m['sharpe'])}</div>
      </div>
      <div class="metric-card" style="border-left-color: #c62828;">
        <div class="metric-value {('green' if abs(m['max_dd'])<15 else ('amber' if abs(m['max_dd'])<30 else 'red'))}">{m['max_dd']:.1f}%</div>
        <div class="metric-label">最大回撤</div>
        <div class="metric-hint">{_explain_maxdd(m['max_dd'])}</div>
      </div>
      <div class="metric-card" style="border-left-color: #2e7d32;">
        <div class="metric-value {('green' if m['cagr']>10 else ('amber' if m['cagr']>0 else 'red'))}">{m['cagr']:+.1f}%</div>
        <div class="metric-label">年化收益 (CAGR)</div>
        <div class="metric-hint">复利年化，{'正收益' if m['cagr']>0 else '负收益'}</div>
      </div>
      <div class="metric-card" style="border-left-color: #f57c00;">
        <div class="metric-value">{m['volatility']:.1f}%</div>
        <div class="metric-label">年化波动率</div>
        <div class="metric-hint">{'高波动' if m['volatility']>35 else ('中等' if m['volatility']>20 else '低波动')}</div>
      </div>
      <div class="metric-card" style="border-left-color: #7b1fa2;">
        <div class="metric-value {('green' if m['calmar']>0.7 else ('amber' if m['calmar']>0.2 else 'red'))}">{m['calmar']:.2f}</div>
        <div class="metric-label">卡尔玛比率</div>
        <div class="metric-hint">{_explain_calmar(m['calmar'])}</div>
      </div>
      <div class="metric-card" style="border-left-color: #00838f;">
        <div class="metric-value">{m['win_rate']:.1f}%</div>
        <div class="metric-label">日胜率</div>
        <div class="metric-hint">{_explain_winrate(m['win_rate'])}</div>
      </div>
    </div>"""

    # 总涨幅 + 价格区间（如有 close）
    price_info = ""
    if close is not None and not close.empty:
        close = close.astype(float).dropna()
        price_info = f"""
         · 价格区间：¥{close.min():.2f} ~ ¥{close.max():.2f} · 最新价 ¥{close.iloc[-1]:.2f}"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>{label} · 量化绩效报告</title>
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{
    font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: #f5f6fa; color: #222; line-height:1.7; padding:16px;
  }}
  .container {{ max-width:1100px; margin:0 auto; }}
  .header {{
    background: linear-gradient(135deg, #1a237e 0%, #283593 50%, #1976d2 100%);
    color: white; padding: 28px 32px; border-radius: 14px; margin-bottom: 18px;
  }}
  .header h1 {{ font-size:24px; margin-bottom:6px; }}
  .header .sub {{ font-size:14px; opacity:0.9; }}
  .summary-box {{
    background: white; border-radius:12px; padding:22px 28px; margin-bottom:16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
  }}
  .summary-box h2 {{ font-size:17px; color:#1a237e; margin-bottom:16px; }}
  .metrics-grid {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px;
    margin-bottom: 18px;
  }}
  @media (max-width: 700px) {{ .metrics-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  .metric-card {{
    background: white; border-radius: 10px; padding: 16px 18px;
    border-left: 4px solid #ccc; box-shadow: 0 1px 4px rgba(0,0,0,0.05);
  }}
  .metric-value {{ font-size: 26px; font-weight: 700; margin-bottom: 4px; }}
  .metric-value.green {{ color: #2e7d32; }}
  .metric-value.red {{ color: #c62828; }}
  .metric-value.amber {{ color: #f57c00; }}
  .metric-label {{ font-size: 13px; color: #666; font-weight: 600; }}
  .metric-hint {{ font-size: 12px; color: #999; margin-top: 4px; }}
  .chart-box {{
    background: white; border-radius: 12px; padding: 18px 20px; margin-bottom: 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06); text-align: center;
  }}
  .chart-box img {{ max-width: 100%; border-radius: 6px; }}
  .chart-box h3 {{ text-align: left; font-size: 15px; color: #1a237e; margin-bottom:12px; }}
  .footer {{
    background: #fff8e1; border-left: 5px solid #ffc107; border-radius: 8px;
    padding: 14px 20px; margin-top: 18px; font-size: 13px; color: #5d4030;
  }}
  .tag {{ display:inline-block; padding:2px 10px; border-radius:12px; font-size:12px; }}
  .tag-green {{ background:#c8e6c9; color:#1b5e20; }}
  .tag-red {{ background:#ffcdd2; color:#b71c1c; }}
  .tag-amber {{ background:#fff3cd; color:#856404; }}
</style>
</head>
<body>
<div class="container">

  <div class="header">
    <h1>📊 {label} · 量化绩效报告</h1>
    <div class="sub">
      数据区间：{returns.index[0].strftime('%Y-%m-%d')} → {returns.index[-1].strftime('%Y-%m-%d')}
      · 共 {m['n_days']} 个交易日
      · 总收益 <span class="tag {'tag-green' if total_return>0 else 'tag-red'}">{total_return:+.1f}%</span>{price_info}
    </div>
  </div>

  <div class="summary-box">
    <h2>🎯 核心指标一览（点一下指标名看解释）</h2>
    {metrics_cards}
  </div>

  <div class="chart-box">
    <h3>📈 累计收益曲线 — 本金 1 万元，最终变成 ¥{final_v:,.0f}</h3>
    <img src="data:image/png;base64,{img1}" alt="累计收益曲线">
  </div>

  <div class="chart-box">
    <h3>📉 回撤曲线 — 最大回撤发生日已标出</h3>
    <img src="data:image/png;base64,{img2}" alt="回撤曲线">
  </div>

  <div class="chart-box">
    <h3>🗓️ 月度收益热力图 — 红色 = 亏钱月，绿色 = 赚钱月</h3>
    {heat_html if heat_html else '<p style="color:#999;">热力图生成失败</p>'}
  </div>

  <div class="chart-box">
    <h3>📊 日收益分布 — 大部分日子涨跌幅集中在哪个区间</h3>
    <img src="data:image/png;base64,{img4}" alt="收益分布">
  </div>

  <div class="footer">
    ⚠️ <strong>风险提示</strong>：本报告由 quantstats 自动生成。所有指标基于历史数据计算，<strong>历史表现不代表未来收益</strong>。
    最大回撤 {m['max_dd']:.1f}% 意味着如果最倒霉时买入，可能亏损 {abs(m['max_dd']):.0f}%。
    本报告不构成任何投资建议，请独立判断。
  </div>

</div>
</body>
</html>"""

    if output_path:
        Path(output_path).write_text(html, encoding='utf-8')
        import subprocess
        subprocess.run(["open", str(output_path)])
        return output_path
    return html


# ====================================================================
# 3. 生成嵌入式 HTML 片段（可插入现有报告）
# ====================================================================
def report_snapshot_html(returns: pd.Series, title: str = "") -> str:
    """
    生成嵌入式快照卡片 HTML：累计收益曲线 + 核心指标表。

    用于嵌入 analyze_stock.py / forecast_sensitivity.py 的 HTML 报告中。

    Returns:
        HTML 字符串（含内联 CSS），可直接插入 <div>
    """
    import quantstats as qs

    if not isinstance(returns.index, pd.DatetimeIndex):
        returns = returns.copy()
        returns.index = pd.to_datetime(returns.index)
    returns = returns.astype(float).dropna()

    if returns.empty or len(returns) < 5:
        return f'<p style="color:#999;">⚠️ 数据不足（{len(returns)} 个交易日），无法生成 quantstats 快照。</p>'

    m = report_metrics(returns)
    if m.get("_error"):
        return f'<p style="color:#999;">⚠️ quantstats 指标计算失败: {m["_error"]}</p>'

    # 中文字体
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Heiti SC', 'STHeiti', 'Arial Unicode MS', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False

    # 生成快照图（Base64 嵌入）
    try:
        fig = qs.plots.snapshot(returns, title=title or "绩效快照", show=False)
        img_buf = io.BytesIO()
        fig.savefig(img_buf, format='png', dpi=120, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        img_buf.seek(0)
        img_b64 = base64.b64encode(img_buf.read()).decode('utf-8')
        plt.close(fig)
    except Exception:
        img_b64 = None

    # 月度热力图
    try:
        fig2 = qs.plots.monthly_heatmap(returns, show=False)
        heat_buf = io.BytesIO()
        fig2.savefig(heat_buf, format='png', dpi=100, bbox_inches='tight',
                     facecolor='white', edgecolor='none')
        heat_buf.seek(0)
        heat_b64 = base64.b64encode(heat_buf.read()).decode('utf-8')
        plt.close(fig2)
    except Exception:
        heat_b64 = None

    # 指标表行（配大白话解释）
    metric_rows = ""
    metrics_display = [
        ("夏普比率", f"{m['sharpe']:.2f}", "每承担 1 份风险，赚多少收益。＞1=不错，＞2=很好，＜0=亏钱"),
        ("索提诺比率", f"{m['sortino']:.2f}", "和夏普类似，但只看「下跌」的风险。＞1=不错"),
        ("最大回撤", f"{m['max_dd']:.1f}%", "最倒霉时买入会亏多少。＜-20%=需关注，＜-50%=风险很高"),
        ("年化收益", f"{m['cagr']:.1f}%", "按复利算，平均每年赚/亏多少"),
        ("年化波动率", f"{m['volatility']:.1f}%", "价格上蹿下跳的程度。＞35%=高波动，＜20%=低波动"),
        ("卡尔玛比率", f"{m['calmar']:.2f}", "年化收益 ÷ 最大回撤。＞1=收益能覆盖回撤，＜0.3=回撤吃掉大部分收益"),
        ("日胜率", f"{m['win_rate']:.1f}%", "多少个交易日是涨的。≈50%=涨跌各半"),
        ("最佳交易日", f"{m['best_day']:.2f}%", "单日最大涨幅"),
        ("最差交易日", f"{m['worst_day']:.2f}%", "单日最大跌幅"),
        ("尾部风险 CVaR", f"{m.get('cvar_95', 'N/A')}%", "最倒霉的 5% 日子里，平均亏多少"),
    ]
    for name, val, note in metrics_display:
        metric_rows += f"""
        <tr>
          <td style="padding:6px 12px;font-weight:600;white-space:nowrap;">{name}</td>
          <td style="padding:6px 12px;text-align:right;font-weight:700;font-size:15px;">{val}</td>
          <td style="padding:6px 12px;font-size:11px;color:#888;line-height:1.4;">{note}</td>
        </tr>"""

    snapshot_img = f'<img src="data:image/png;base64,{img_b64}" style="width:100%;max-width:700px;border-radius:8px;" alt="绩效快照">' if img_b64 else '<p style="color:#999;">快照图生成失败</p>'
    heat_img = f'<img src="data:image/png;base64,{heat_b64}" style="width:100%;max-width:500px;border-radius:8px;" alt="月度热力图">' if heat_b64 else ''

    return f"""
    <div style="background:white;border-radius:12px;padding:22px 26px;margin-top:16px;box-shadow:0 2px 8px rgba(0,0,0,0.05);">
      <h3 style="margin:0 0 6px;color:#1a237e;">📊 历史绩效分析</h3>
      <p style="font-size:12px;color:#999;margin-bottom:14px;">
        基于 {m['n_days']} 个交易日的真实价格数据（{returns.index[0].strftime('%Y-%m-%d')} → {returns.index[-1].strftime('%Y-%m-%d')}）。
        下面每个指标和每张图都配了白话解释。
      </p>

      <!-- ===== 绩效快照图 + 解释 ===== -->
      <div style="display:flex;flex-wrap:wrap;gap:20px;margin-bottom:18px;">
        <div style="flex:1.2;min-width:350px;">
          {snapshot_img}
        </div>
        <div style="flex:0.8;min-width:280px;">
          <div style="background:#f5f7fa;border-radius:10px;padding:14px 18px;margin-bottom:12px;">
            <div style="font-size:13px;font-weight:700;color:#1a237e;margin-bottom:8px;">📈 左上：累计收益曲线</div>
            <div style="font-size:12px;color:#555;line-height:1.7;">
              蓝线 = 投 1 块钱进去，到今天变成多少。<br>
              <b>线往上走 = 赚钱，线往下走 = 亏钱。</b><br>
              斜率越陡 = 赚钱/亏钱速度越快。<br>
              <span style="color:#888;">这条线就是你的"总成绩单"。</span>
            </div>
          </div>
          <div style="background:#f5f7fa;border-radius:10px;padding:14px 18px;margin-bottom:12px;">
            <div style="font-size:13px;font-weight:700;color:#1a237e;margin-bottom:8px;">📉 左下：回撤曲线</div>
            <div style="font-size:12px;color:#555;line-height:1.7;">
              红色区域 = 从最高点到最低点的跌幅。<br>
              <b>红色越深、面积越大 = 跌得越惨。</b><br>
              最深的那个坑 = <b>最大回撤</b>，即"最倒霉时买入会亏多少"。<br>
              <span style="color:#888;">回撤大 = 持有体验差，容易拿不住。</span>
            </div>
          </div>
          <div style="background:#f5f7fa;border-radius:10px;padding:14px 18px;">
            <div style="font-size:13px;font-weight:700;color:#1a237e;margin-bottom:8px;">📊 右下：每日涨跌幅</div>
            <div style="font-size:12px;color:#555;line-height:1.7;">
              每根柱子 = 一天的涨跌幅。<br>
              <b>绿色柱子 = 涨了，红色柱子 = 跌了。</b><br>
              柱子越高 = 涨跌幅度越大。<br>
              <span style="color:#888;">柱子密集的地方 = 波动大；稀疏 = 平稳。</span>
            </div>
          </div>
        </div>
      </div>

      <!-- ===== 指标表 ===== -->
      <table style="width:100%;border-collapse:collapse;font-size:13px;margin-bottom:18px;">
        <tr style="background:#f5f7fa;"><th style="text-align:left;padding:8px 12px;">指标</th><th style="text-align:right;padding:8px 12px;width:80px;">数值</th><th style="text-align:left;padding:8px 12px;">大白话解释</th></tr>
        {metric_rows}
      </table>

      <!-- ===== 月度热力图 + 解释 ===== -->
      <div style="display:flex;flex-wrap:wrap;gap:20px;align-items:flex-start;">
        <div style="flex:0.7;min-width:280px;text-align:center;">
          {heat_img}
        </div>
        <div style="flex:1;min-width:280px;">
          <div style="background:#f5f7fa;border-radius:10px;padding:14px 18px;">
            <div style="font-size:13px;font-weight:700;color:#1a237e;margin-bottom:8px;">🗓️ 月度收益热力图 — 怎么看？</div>
            <div style="font-size:12px;color:#555;line-height:1.8;">
              <p><b>每个格子 = 一个月的涨跌幅。</b></p>
              <p>🟢 <b>绿色 = 赚钱月</b>，颜色越深赚越多。<br>
                 🔴 <b>红色 = 亏钱月</b>，颜色越深亏越多。<br>
                 ⬜ 白色/浅色 = 基本不赚不亏。</p>
              <p><b>横向看：</b>同一行 1-12 月，看哪几个月容易赚钱/亏钱（季节性）。<br>
                 <b>纵向看：</b>同一列不同年份，看长期趋势——是越来越好还是越来越差。</p>
              <p><b>实战用法：</b>
                 <br>• 如果某个月常年红色 → 这个月历史上就是"倒霉月"，回避。
                 <br>• 如果连续多个月绿色 → 这段时期是上涨趋势。
                 <br>• 如果最近几个月全红 → 当前处于下跌通道，谨慎。</p>
            </div>
          </div>
        </div>
      </div>
    </div>"""


# ====================================================================
# 4. 命令行测试入口
# ====================================================================
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from fetch_stock_data import fetch_price

    code = sys.argv[1] if len(sys.argv) > 1 else "600415"
    print(f"🧪 测试 quantstats 集成 — {code}")

    df, _ = fetch_price(code)
    close = df['Close'].astype(float)
    returns = close.pct_change().dropna()

    # 4.1 指标 dict
    m = report_metrics(returns)
    print("\n=== 核心指标 ===")
    for k, v in m.items():
        print(f"  {k}: {v}")

    # 4.2 中文绩效报告
    out = Path(f"~/Desktop/《量化策略学习》/reports/{code}_qs_cn.html").expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    report_cn_html(returns, code=code, output_path=str(out), close=close)
    print(f"\n💾 中文绩效报告: {out}")
