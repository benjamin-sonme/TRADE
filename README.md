# U.S. Equity Trading Strategy Backtesting, Financials & Signal Preview System (美股量化回测、财报分析与信号预览系统 v2.4)

专为美股交易者设计的**量化策略回测、SEC 官方财报分析与前瞻性信号预览系统**。集“历史回测验证 + 下一交易日触发条件预演 + 美国证监会 SEC EDGAR 官方 XBRL 财报透明拆解”于一体，帮助建立基于真实数据、财务基本面与交易纪律的系统化投资决策体系。

---

## 🌟 最新版本 v2.4 核心升级 (Key Updates)

### 1. 📑 公司财报结构化分析系统（SEC EDGAR 官方 XBRL + yfinance）
- **官方权威数据源（免 API Key、无需下载整份年报 PDF）**：
  - 主源直连美国证监会 **SEC EDGAR 官方 XBRL Company Facts API**（与上市公司 10-K/10-Q 官方年报/季报完全同源），提取 ~20 项核心会计科目后立即在内存释放原始大 JSON。
  - 自动对美股 10-Q 累积现金流（YTD 3M/6M/9M/12M）执行**同财年差分还原**，精准重建近 16 个单季及滚动 TTM 经营现金流、资本开支与自由现金流（FCF）。
  - 通过 `yfinance` 补充最新实时市值与板块信息，并对非 US-GAAP 外企（20-F）或次新股自动兜底，同时提供**一键直达 SEC 官方 10-K/10-Q 备案原件的核验链接**。
- **五大维度透明公式拆解 & 0~100 健康体检卡**：
  - 每一项财务比率均明文展示**计算公式、分子/分母原值与专业解读**，覆盖：**成长能力**（营收/净利润 YoY、3 年 CAGR）、**盈利质量**（毛利率、营业利润率、净利率、ROIC、ROE）、**现金流排雷**（FCF、FCF/净利润含金量、FCF Margin）、**财务安全**（Net Debt/EBITDA、流动比率、产权比率）及**动态估值**（FCF Yield、PE、EV/EBITDA、PB）。
  - 内置 **ECharts 年度/季度复合趋势图**（营收/净利润/FCF 柱状图 + 毛利率/净利率双轴折线）及 CSV 一键导出。
- **单文件极简覆写缓存（不占内存、不堆垃圾文件）**：
  - 财报缓存：每只股票仅落盘 **1 份约 8–23 KB 的精简 JSON**（`data_cache/fundamentals/{TICKER}_financials.json`），手动刷新或 7 天过期时原子覆盖，磁盘 LRU 上限 40 家公司，Streamlit 内存缓存上限 10 家公司（`@st.cache_data(ttl=3600, max_entries=10)`）。
  - 行情缓存升级：[data_loader.py](backtester/data_loader.py) 每次同步下载某标的的新行情 CSV 后，自动删除同标的旧日期 CSV，仅保留最新一份。
- **S08 质量与价值因子策略全面升级（Point-in-Time 无前视偏差）**：
  - 彻底替代旧版 20 只硬编码静态字典，接入真实 SEC EDGAR 财报并严格按**官方披露日 `filed_date ≤ 历史调仓日`** 过滤，消除基本面回测前视偏差，覆盖全美股市场（包括 `TSLA` 及纳斯达克 50 强），静态字典仅保留作断网兜底。

### 2. 🔮 Next-Day Signal Preview（下一交易日信号预览系统，v2.3）
- **单一真相源（Single Source of Truth）**：历史回测与下一日信号预览调用完全一致的策略逻辑，杜绝双套条件漂移。
- **双层级信号体系（防未来函数）**：严格区分 **Confirmed Signal（`T` 日收盘确认 → 最早 `T+1` 执行）** 与 **Conditional Signal（`T+1` 日收盘满足条件后确认 → 最早 `T+2` 执行）**。
- **9 大策略三分级建模**：
  - 精确/状态条件反推（`S01 / S02 / S03 / S06`）：前置条件未就绪或互斥时明确显示“当前无法触发”，绝不强行编造价格。
  - 动态指标与多资产情景（`S05 / S04 / S07 / S09`）：动态模拟布林带上轨变化，或输出多资产排名、容忍带偏移表与下一调仓检验日。
  - 基本面边界约束（`S08`）：实时展示 SEC PIT 因子横截面明细与季频调仓倒计时，不编造虚假的纯股价触发点。
- **两大深度验证与推演工具**：
  - **🎚️ 价格敏感性分析**：自定义假设明日收盘价（如 `160, 170, 180, 190`），实时查看单策略动态指标曲线及 `S01 / S02 / S03 / S05 / S06` 跨策略信号对比矩阵。
  - **🧪 历史重放验证（Historical Replay Validation）**：逐日截断历史严格无前视重放，审计情景引擎与阈值求解器与原始回测引擎的一致率。

### 3. 🕯️ 交互式 ECharts K 线与基础回测能力（v2.1~v2.2 延续）
- **实时行情同步与系统代理自动识别**：自动检测系统代理抓取 Yahoo Finance 最新美股交易日数据（支持离线容错回退）。
- **触控板双指缩放 + 底部滑动条 + 全屏展开**：支持在 K 线预览图与策略诊断图上精细缩放浏览。
- **7 档时间周期 + 指标充分预热**：支持 `5y / 3y / 1y / 6m / 1m / 1w / 3d`，超短周期先用完整历史预热均线/RSI/布林带后再切片。
- **纳斯达克市值前 50 强标的池 & R1~R4 投资风险评级卡**：内置 50 家龙头标的（含 `SPCX`、`NVDA`、`TSLA`、`AAPL` 等），自动给出综合风险评分、仓位上限与防守止损红线。

---

## 🌟 完整 9 大经典交易策略矩阵 (S01 - S09)

系统现已完整内置从**单股技术择时**、**多资产动量轮动**到**SEC 真实财报多因子**的 9 大策略：

| 编号 | 策略名称 | 所属流派 | 核心逻辑与交易规则 | 下一日触发计算类别 |
| :--- | :--- | :--- | :--- | :--- |
| **S01** | **Dual MA Crossover** | 趋势跟踪 | 20 SMA 金叉 50 SMA 买入，死叉清仓避险 | 数学反推精确阈值 |
| **S02** | **RSI Mean Reversion** | 均值回归 | RSI ≤ 30 超卖且位于 200 日线上买入，RSI ≥ 70 止盈 | 递推公式反推阈值（含趋势交集） |
| **S03** | **Donchian Breakout** | 突破交易 | 突破过去 20 日最高价买入，跌破过去 10 日最低价卖出（海龟收盘确认版） | 历史已知阈值 |
| **S04** | **Relative Momentum** | 相对动量 | 每月末按 $M_t = \frac{P_{t-21}}{P_{t-252}} - 1$ 排序候选池，Top 4 正动量各配 20%，保留 ≥20% 现金 | 多资产排名与调仓日情景 |
| **S05** | **Bollinger Band Squeeze** | 波动率突破 | 带宽处于过去 126 日最低 10% 挤压区，5 日内向上突破上轨买入，跌破 20 日中轨卖出 | 动态指标模型模拟 |
| **S06** | **Trend Pullback** | 趋势回撤 | 50日>200日线；5日内最低价触及50日线；今日收盘重回20日线上买入；连续两日跌破50日线卖出 | 均线与状态条件反推 |
| **S07** | **Threshold Rebalancing** | 组合再平衡 | 容忍带 $Threshold_i = \max(2\%, 25\% \times TW_i)$，月末检查超标止盈、低配补仓，守住现金底线 | 组合权重容忍带与调仓日 |
| **S08** | **Quality & Value Factor** | 基本面因子 | 基于 SEC EDGAR Point-in-Time 财报季频筛选：ROIC ≥ 10%、FCF > 0、Net Debt/EBITDA ≤ 3，按 FCF Yield 取 Top 5（各 15%，留 25% 现金） | 基本面财报主导（非纯价格触发） |
| **S09** | **Dual Momentum** | 全球股债轮动 | 月末比较 12 个月收益：SPY vs VEU 选胜者，胜者跑赢 BIL 则全仓持有，否则 100% 切入 BIL 避险 | 多 ETF 相对/绝对动量情景 |

---

## 🚀 快速上手与运行

### 1. 现代化 Web 可视化控制台（推荐，支持在 VS Code 内置终端一键启动）
在终端或 VS Code 中执行以下任意一条命令，浏览器会自动打开 `http://localhost:8501`：
```bash
./run_ui.sh
# 或
.venv/bin/streamlit run app.py
# 或
.venv/bin/python main.py --ui
```
- **工作区三大模式一键切换**：
  - **📊 历史回测分析**：风险评级卡 (R1~R4)、核心收益指标、交易触发原因诊断、ECharts 诊断 K 线、全景回测报告与下一日信号速览卡。
  - **🔮 下一交易日信号预览 (Next-Day Signal)**：Confirmed vs Conditional 双层级卡片、无截断核心触发条件、距离进度条、`Why This Signal?`、风控校验器、价格敏感性矩阵与历史无前视重放验证。
  - **📑 公司财报分析 (Financials)**：SEC EDGAR 官方 XBRL 结构化财报体检、S08 四项因子实测、年度/季度营收-利润-FCF 复合趋势图、五大维度透明公式拆解与 SEC 官方原件直链。

---

### 2. 终端交互式向导与命令行直测
```bash
# 交互式向导模式
.venv/bin/python main.py

# 单股技术指标策略
.venv/bin/python main.py --strategy s01 --ticker NVDA
.venv/bin/python main.py --strategy s03 --ticker TSLA -p 6m
.venv/bin/python main.py --strategy s05 --ticker NVDA -p 1m --no-chart
.venv/bin/python main.py --strategy s06 --ticker SPCX -p 3d

# 多资产组合与纳指 50 强轮动策略
.venv/bin/python main.py --strategy s04 --nasdaq-top50 -p 6m
.venv/bin/python main.py --strategy s07 -p 1y
.venv/bin/python main.py --strategy s08 --nasdaq-top50
.venv/bin/python main.py --strategy s09
```

---

## 📌 标的特别说明（关于 SpaceX、特斯拉与英伟达）

* **SpaceX (纳斯达克代码: `SPCX`)**：支持直接输入 `SPCX` 或 `SPACEX`，系统自动识别并获取真实日 K 线数据。
* **特斯拉 (`TSLA`) & 英伟达 (`NVDA`)**：核心科技龙头，已全面支持实时行情同步与 SEC EDGAR 官方 XBRL 财报深度拆解。
* **衍生关联标的**：支持 `DXYZ (Destiny Tech100)` 等美股公开上市代码自定义输入。

---

## 📂 项目架构

```
TRADE/
├── backtester/
│   ├── data_loader.py               # 行情加载、自动代理检测、实时刷新与单标的旧 CSV 自动清理
│   ├── engine.py                    # 单资产回测引擎（严格 T+1 滞后、滑点、手续费、周期切片）
│   ├── portfolio_engine.py          # 多资产组合与动态再平衡回测引擎
│   ├── universe.py                  # 纳斯达克市值前 50 强标的池映射
│   ├── risk_analyzer.py             # 投资风险评级模型 (R1~R4) 与初学者风控指南
│   ├── metrics.py                   # 收益率、CAGR、夏普比率、最大回撤、波动率等指标
│   ├── trade_diagnosis.py           # 交易触发次数与拦截原因诊断引擎
│   ├── chart_ui.py                  # ECharts 交互式 K 线与策略诊断图构建器（支持缩放与滑块）
│   ├── visualizer.py                # 单股全景回测图表渲染（支持内存 PNG 与本地保存）
│   ├── portfolio_visualizer.py      # 组合净值与动态资产配置堆叠图渲染
│   ├── fundamentals_ui.py           # 公司财报分析 Streamlit 交互仪表盘组件
│   ├── fundamentals/                # SEC EDGAR 官方 XBRL + yfinance 财报引擎 (v2.4)
│   │   ├── __init__.py              # 统一入口 load_and_analyze_company
│   │   ├── models.py                # FinancialPeriod / CompanyFinancials / MetricItem 数据模型
│   │   ├── fetcher.py               # SEC CIK 映射、XBRL 解析、10-Q YTD 差分、yfinance 兜底与单文件 LRU 缓存
│   │   └── analyzer.py              # 五大维度透明公式引擎、健康评分与 S08 Point-in-Time 因子提取
│   ├── forward_signal_ui.py         # 下一交易日信号预览 Streamlit 交互仪表盘组件
│   ├── forward_signal/              # 下一交易日信号预览核心引擎（Forward Signal Analysis）
│   │   ├── __init__.py              # 统一入口 analyze_next_day_signal 与导出接口
│   │   ├── models.py                # TriggerCondition / ForwardSignalReport 等数据模型
│   │   ├── scenario_engine.py       # 单一真相源策略工厂与 ForwardScenarioEngine
│   │   ├── threshold_solver.py      # 单股策略精确/状态/动态临界阈值求解器 (S01/S02/S03/S05/S06)
│   │   ├── portfolio_solver.py      # 多资产情景、容忍带与基本面边界求解器 (S04/S07/S08/S09)
│   │   ├── risk_validator.py        # 风控与防未来函数执行校验器 (Risk & Execution Validator)
│   │   └── analysis_tools.py        # 价格敏感性分析（含跨策略矩阵）与无前视历史重放验证
│   └── strategies/
│       ├── base.py                  # 策略抽象基类
│       ├── ma_crossover.py          # [S01] 双均线交叉策略
│       ├── rsi_strategy.py          # [S02] RSI 均值回归策略
│       ├── donchian_breakout.py     # [S03] 唐奇安通道突破策略
│       ├── relative_momentum.py     # [S04] 相对动量轮动策略
│       ├── bollinger_squeeze.py     # [S05] 布林带挤压突破策略
│       ├── trend_pullback.py        # [S06] 趋势回撤买入策略
│       ├── threshold_rebalancing.py # [S07] 阈值再平衡策略
│       ├── quality_value_factor.py  # [S08] 质量与价值因子策略（已接入 SEC PIT 真实财报）
│       └── dual_momentum.py         # [S09] 双重动量资产轮动策略
├── data_cache/                      # 行情 CSV 与精简财报 JSON 本地缓存目录（自动删旧）
├── reports/                         # 用户按需保存的回测图表目录
├── app.py                           # Streamlit 交互式 Web UI 主程序 (v2.4)
├── run_ui.sh                        # 一键启动 Web UI 脚本
├── main.py                          # 交互式 CLI 与命令行入口
└── requirements.txt                 # 依赖清单
```
