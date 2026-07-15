# 量化策略学习 · A 股单只股票实战分析工具

> 用 Python + 公开 API 给 A 股做 **5 维度量化分析 + 自动报告** 的本地工具
> 主要基于 `curl` 旁路 Python `requests` 网络层限制（`subprocess.run` 链路），不需要付费数据源

---

## 这是什么

输入 → 一个 A 股代码（比如 `600415`）
输出 → 一个**自包含的中文 HTML 报告**，自动用浏览器打开。报告含 16+ 个章节，含新手详解、关键位、风险声明。

适用场景：
- 个人投资者快速分析一只票
- 多票横向对比（批量）
- 教学/学习用（每张图下方有"📖 新手详解"卡片）

---

## 数据维度（5 + 3 增强）

| 维度 | 自动抓？ | 数据源 |
|---|---|---|
| ✅ 价格 K 线（640 天） | 是 | 腾讯 `web.ifzq.gtimg.cn`（带前复权）|
| ✅ 实时报价 + PE | 是 | 腾讯 `qt.gtimg.cn` |
| ✅ 财务（ROE/毛利/同比等 20 季） | 是 | 东方财富 datacenter `RPT_F10_FINANCE_MAINFINADATA` |
| ✅ 股东结构（户数 / Top10 / 基金 / 机构） | 是 | 东方财富 F10 `ShareholderResearch/PageAjax` |
| ❌ **资金流向** | **否** | 公开 API 全 302 / 404，需付费（米筐 / Choice）或代理网络 |
| ❌ **筹码分布** | **否** | 公开 API 都没有，仅同花顺客户端有 |
| ✅ 公告（近 1 个月） | 是 | 新浪 `vCB_AllBulletin` (HTML 抓取) |
| ✅ 行业代理指数 | 是 | 同业等权（公开 K 线计算） |
| ✅ 量能扩展 / 异常日 | 是 | 纯 K 线 + 量能推导 |

死锁的 2 个维度（资金流向 / 筹码分布）：本机公开 API 都拿不到，用**替代代理指标**做尽力推断。

---

## 快速开始

### 1. 一次性安装（首次使用）

```bash
cd ~/Desktop/《量化策略学习》/
bash setup.sh
```

它会：
1. 检查 conda 环境
2. 创建 `qwen-data-video` conda env（Python 3.11）
3. 通过清华镜像安装所有依赖（akshare / vectorbt / pyarrow 等）
4. 准备好输出/缓存目录

### 2. 分析一只股票

```bash
conda activate qwen-data-video
python analyze_any.py 600415         # 义乌小商品城
python analyze_any.py 000001         # 平安银行（无同业配置）
python analyze_any.py 600415 002344  # 批量
```

浏览器会自动打开报告。

### 3. 跑合成数据测试（无需任何股票）

```bash
python test_analyze_stock.py
```

---

## 项目结构

```
~/Desktop/《量化策略学习》/
├── analyze_any.py          # 主入口（CLI，接受股票代码参数）
├── analyze_stock.py        # 5 维度评分 + HTML 渲染（核心，约 1400 行）
├── fetch_stock_data.py     # curl-based 数据获取层
├── DATA_TEMPLATE.md         # 用户手填数据的模板（备用，当前自动抓数据已够用）
├── test_analyze_stock.py    # 合成数据烟测（不需联网股票）
├── setup.sh                 # 环境一键安装
├── run.sh                   # 常用命令包装
├── README.md                # 本文件
├── reports/                 # 输出报告：{code}_{YYYYMMDD_HHMMSS}_v12.html
└── ~/Desktop/AI工作/缓存/quant/   # 跨项目缓存（预留，可选）
```

历史脚本：项目早先有一组"边学边练"脚本（`01_*.py` 到 `100_*.py`），它们是 v1-v11 的迭代过程。本 README 主要描述最终版本 (v12) 的工具，对应的入口是 `analyze_any.py`。

---

## 报告章节一览（v12）

1. 报告头 + 关键指标
2. **综合操作卡**（建议 + 关键位 + 置信度）
3. **5 维度独立卡**（缺失维度不显示）
4. 价格图 + 现价红线 + 4 关键位
5. 价格图下方📖 新手详解
6. 成交量图 + 📖 详解
7. MACD 图 + 📖 详解
8. RSI 图 + 📖 详解
9. **5 维进阶分析**（波动率 / 回撤 / 趋势 / 关键位 / 估值）
10. **财务季度趋势**（含滚动 4 季均值线，剔季节性）
11. **下钻 #2**：① 公告 ② 量能扩展 ③ 行业代理 ④ 综合判定
12. **大盘背景对比**（4 大指数）
13. **历史相似情景**（过去 60 天内 ±3% 价位 +30 天后表现）
14. **同业对比 + 上下游**（仅 PEER_GROUPS 含有的票）
15. **股东深度**（机构分层 + 50 期户数图）
16. 同向判断条 + 风险声明

---

## 关键限制 & 诚实声明

### 公开 API 拿不到的数据维度
1. **资金流向**（主力 / 北向资金 / 大单交易）
   - 公开接口全 302 死锁
   - 替代方案：tushare PRO（付费 ~¥500/年），或换公司网络 + akshare
2. **筹码分布**（90% 集中度 / 平均成本 / 获利比例）
   - 任何公开 API 都没有，靠同花顺 / 通达信客户端本地计算

### 行为代理指标的局限性
本工具对"主力出货 / 缩量阴跌"的判断是**基于 K 线 + 量能**的行为代理，**不等于**直接的 LHB（龙虎榜）/ 北向资金 / 大宗交易数据。要确认主力行为，仍需付费 API 或券商 APP。

### 数据时效性
- 价格 K 线：T+1 实时（最近 1 个交易日的数据可能延迟）
- 财务：每季度更新一次（一季报 4 月底、半年报 8 月底、三季报 10 月底、年报 4 月底）
- 股东：每季度更新（同上时间）
- 公告：实时

---

## 如何扩展

### 添加新同业组（PEER_GROUPS）
编辑 `fetch_stock_data.py` 中的 `PEER_GROUPS` dict：

```python
PEER_GROUPS = {
    "600415": {  # 义乌小商品城
        "industry": "商业贸易 · 专业市场",
        "tagline": "...",
        "upstream_downstream": "...",
        "peers": [
            ("600655", "豫园股份"),
            ("600790", "轻纺城"),
        ],
    },
    # === 加新的 ===
    "000858": {  # 五粮液
        "industry": "白酒",
        "tagline": "...",
        "upstream_downstream": "上游粮食 + 包装...",
        "peers": [
            ("600519", "贵州茅台"),
            ("000568", "泸州老窖"),
            ("002304", "洋河股份"),
        ],
    },
}
```

加完后 `analyze_any.py 000858` 立即支持同业对比 + 上下游。

### 添加新数据源
在 `fetch_stock_data.py` 加新函数，遵守命名约定（`fetch_xxx` / `compute_xxx`），然后在 `analyze_any.py` 调用并塞进 `data['xxx']`。

### 改评分模型
编辑 `analyze_stock.py::score_*` 函数（如 `score_financials`、`score_technical`），每个返回 `(score, detail_dict)`。

---

## 数据源查询表（已验证）

| 数据 | curl 端点 | Notes |
|---|---|---|
| K 线 daily | `https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sh\|sz}{code},day,,,640,qfq` | 必须带 `Referer: https://gu.qq.com/{symbol}` |
| 实时报价 | `http://qt.gtimg.cn/q={sh\|sz}{code}` | 中文名 GBK 编码，Python 端解码 |
| 财务（多期） | `https://datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPT_F10_FINANCE_MAINFINADATA&...` | 带 Referer；columns=ALL + pageSize=20 拿 5 年季报 |
| 股东结构 | `https://emweb.eastmoney.com/PC_HSF10/ShareholderResearch/PageAjax?code={SH\|SZ}{code}` | 28 KB，唯一公共股东 ajax |
| 公告 | `http://vip.stock.finance.sina.com.cn/corp/go.php/vCB_AllBulletin/stockid/{code}/Page/{n}.phtml` | GBK，多页拿 |
| 大盘指数 | 腾讯 K 线接口（指数代码 sh000001 / sh000300 / sz399001 / sz399006）| |

完整的"为什么这样设计 + 试错的 endpoint 列表"在 `~/.qwen/memories/feedback/quant-env-network-blocked.md`。

---

## 用法 cheat sheet

```bash
# 激活环境
conda activate qwen-data-video

# 单只分析（最常用）
cd ~/Desktop/《量化策略学习》/
python analyze_any.py 600415

# 批量
python analyze_any.py 600415 002344 000001 000858

# 通过包装调用
./run.sh analyze 600415
./run.sh 600415
./run.sh test
./run.sh help

# 跑合成数据测试（离线）
python test_analyze_stock.py
```

输出文件：`~/Desktop/《量化策略学习》/reports/{code}_{YYYYMMDD}_v12.html`

---

## 风险声明 & License

本工具生成的报告**仅供参考**，**不构成投资建议**。
所有数据基于公开 API 自动抓取，可能存在延迟 / 缺失 / 错误。
投资决策需要：
- 多源交叉验证
- 严格止损纪律
- 个人风险承受能力评估
- 必要时咨询持牌投资顾问

License：MIT（自己用 + 分享均可）

---

## 版本

**v12** (2026-07-11) — 已集成：
- 5 维度评分
- 4 张独立图 + 新手详解
- 5 维进阶（波动率 / 回撤 / 趋势 / 关键位 / 估值）
- 财务季度趋势 + 滚动 4 季均值（防季节性误判）
- 下钻 #1（60 日相似情景 + 大盘对比）
- 下钻 #2（公告 + 量能扩展 + 行业代理 + 综合判定）
- 通用化 `analyze_any.py` CLI

文件命名后缀 `_v12.html` 对应这个版本。后续升级 → `_v13.html`。
