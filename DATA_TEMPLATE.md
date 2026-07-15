# 单只股票数据输入模板

把下面模板**复制 → 填数据 → 整段贴回给 AI**。**任何字段缺失不影响其他维度**（未填写的维度报告中标"未提供"）。

输出 HTML 报告路径：`~/Desktop/《量化策略学习》/reports/<股票代码>_<日期>.html`

---

## 推荐数据来源（每个字段去哪里查）

| 字段 | 哪里看 |
|---|---|
| 盈利性 6 项 | 东方财富 / 同花顺 → 个股 → "财务"页（最近一期季报） |
| 股东数 3 项 | 东方财富 → 个股 → "股东"页（季报，每季度更新） |
| 筹码 2 项 | 同花顺 → 个股 → "K线/筹码"页 或 东方财富 → "K线"页 → 鼠标悬停 → 右下角"筹码分布" |
| 资金流 4 项 | 东方财富 → 个股 → "资金流向"页（5日 / 20日 主力、北向、散户） |
| 价格序列 | 同花顺 / 东财 → "日 K" → "导出数据" 或 手动粘贴 CSV |

---

## 模板（粘下来填）

```yaml
## 基本信息
code: <6位股票代码，如 000001>
name: <股票名，如 平安银行>
as_of: <报告日期，如 2026-07-11>

## 盈利性（financials）
roe_ttm: <ROE 滚动 12月，单位%>
gross_margin_pct: <毛利率，%>
net_margin_pct: <净利率，%>
revenue_yoy_pct: <营收同比，%>
net_profit_yoy_pct: <净利同比，%>
eps_ttm: <每股收益，¥>
pe_ttm: <PE 滚动 12月>

## 股东结构（shareholders）
count_current: <当前股东户数，整数>
count_change_qoq_pct: <环比季变化，%>
top10_holding_pct: <前十大股东持股比例，%>

## 筹码分布（chip_distribution）
avg_cost: <市场平均成本，¥>
current_price: <当前价，¥>
concentration_90_pct: <90% 筹码的成本区间宽度，%>

## 资金流向（fund_flow）
main_net_5d_yi: <主力 5 日净流入，亿元>
main_net_20d_yi: <主力 20 日净流入，亿元>
north_net_5d_yi: <北向资金 5 日净流入，亿元>
retail_net_5d_yi: <散户 5 日净流入，亿元>

## 价格序列（price_data_text）
# 粘你的 CSV 进来。接受格式：
# - 带表头：date,open,high,low,close,volume
# - 无表头：2024-01-02,1680.50,1695,1670,1685.20,1234567
# - 仅收盘价：1680.50\n1695.20\n...
```

---

## JSON 等价模板（如果你熟悉 JSON）

```json
{
  "code": "000001",
  "name": "平安银行",
  "as_of": "2026-07-11",
  "financials": {
    "roe_ttm": 11.5,
    "gross_margin_pct": 38.5,
    "net_margin_pct": 25.0,
    "revenue_yoy_pct": 5.2,
    "net_profit_yoy_pct": 8.1,
    "eps_ttm": 2.10,
    "pe_ttm": 6.5
  },
  "shareholders": {
    "count_current": 580000,
    "count_change_qoq_pct": -3.2,
    "top10_holding_pct": 68.5
  },
  "chip_distribution": {
    "avg_cost": 11.20,
    "current_price": 12.15,
    "concentration_90_pct": 12.5
  },
  "fund_flow": {
    "main_net_5d_yi": 1.2,
    "main_net_20d_yi": -0.8,
    "north_net_5d_yi": 0.5,
    "retail_net_5d_yi": -1.7
  },
  "price_data_text": "date,close\n2024-01-02,12.34\n..."
}
```

---

## 关键规则

1. **单位一致性**：金额字段没标注的为「亿元」，价格字段为「元」，比例为「%」
2. **正负号约定**：
   - 净流入 = 正数（如 `+1.2`）
   - 净流出 = 负数（如 `-0.8`）
   - 同比增长 = 正数（如 `+5.2`）
   - 同比下滑 = 负数（如 `-3.4`）
3. **数据可缺失** —— 任何一个字段不填都行，AI 会按"中性"打分并在报告里标"未提供"
4. **价格序列至少 60 天** —— 不够 60 天技术面维度按"数据不足"处理（其他维度仍正常）

---

## 完成后

把填充好的整段数据**粘到对话窗口**。AI 会自动跑分析并打开 HTML 报告。

报告包括：

- **综合操作卡**：买卖建议 + 置信度 + 关键位（止损/目标/支撑/阻力）
- **5 维度独立卡片**：每维度的得分 + 关键数字 + 1~2 句话理由
- **价格技术图**（4 子图）：蜡烛 / 成交量 / MACD / RSI
- **风险声明**
