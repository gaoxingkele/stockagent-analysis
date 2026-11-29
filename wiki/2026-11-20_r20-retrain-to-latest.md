# 生产 R20 模型训练到最新：用户决定、宪法修订与可行性（2026-11-20）

- **性质**: 决定记录 + 可行性核查。**没有训练出新模型**，没有改 `output/production/*` 和池 A 合约。
- **关联**: [[2026-10-31_naming-registry]]（`R20-M-V16` 现行）、`train_v16_full.py`（仓库根目录）、`scripts/rebuild_r20_labels_from_cache.py`（新）。

## 对话

用户：生产模型能否训练到最新的数据。→ 我答：技术上可以，但会用掉保留窗口，且需你明确决定；并（错误地）说训练脚本不在仓库里。
用户：我建议训练到最新。→ 我答：做不了，且需要你明确说接受保留窗口作废。
用户：你为什么不训练到昨天。→ 我答：缺东西 + 门槛。
用户：训练到最新，接受保留窗口作废，修改宪法，由我负责。

## 已做

1. **宪法修订**（用户明确指示，署用户名）：`.metarsi/constitution.json` 里保留窗口那条不变量末尾加了一句 2026-11-20 的修订说明：生产 R20 模型改为训练到最新已成熟标签日，对保留窗口作废；S20 冻结模型未变，S20 相关影子规则仍按该窗口计分，直到用户另行决定。只改了这一行文字，其它条款、受保护面清单没动。`verify-ledger` 仍是 intact。窗口状态（reserved）暂未改：模型还没真正训练，窗口此刻仍没被用过。
2. **纠正**：我之前说"训练脚本不在仓库里"是错的。`train_v16_full.py` 在仓库根目录（我只查了 `scripts/`），训练 `r20_v16_all_nost` 时 `TRAIN_START=20230101`、`TRAIN_END=20260413`，写入 `output/production/`。
3. **标签重建**：生产标签（entry_open、max_gain_20、max_dd_20、r20_close、is_clean）原本从 `D:/tdx` 读取，本机没有。`scripts/rebuild_r20_labels_from_cache.py` 用日线缓存（未复权原价）按同一定义重算，与现有 `max_gain_labels.parquet` 在 2025-01-02～2026-01-26 的 1,312,433 行逐位一致（四列相关 1.0，差异 0，is_clean 一致率 100%）。已写出 2026-01-27～2026-09-22 的 880,480 行到 `output/labels/max_gain_labels_ext_cache.parquet`（20 日标签最迟只到 09-22，因为日线缓存到 10-29）。训练加载器按 `max_gain_labels_ext*.parquet` 通配读取，会自动收进来。

## 为什么还是没能训练

训练表由 `train_v15_refresh.load_window` 拼成，它需要这些文件，本机缺 2023 年起到 2026-01-26 的主表：

| 输入 | 本机状态 |
|---|---|
| `output/factor_lab_3y/factor_groups` + `_extension` | 有（2023-01-03～2026-10-29） |
| `output/labels/max_gain_labels*.parquet` | 有（本次补到 09-22） |
| `output/amount_features/amount_features.parquet`、`moneyflow/features.parquet`、`pyramid_v2/features.parquet`、`v7_extras/features.parquet`、`mfk_features/features.parquet`（主表，2023～2026-01-26） | **目录不存在**，只有 2026-01-27 起的 `*_ext_*` 日文件 |
| `output/cogalpha_features/`（`features.parquet`、`labels_10d*.parquet`） | **目录不存在**，ext 也没有 |

只用本机有的数据（因子表加 2026 年的扩展）训出来的会是另一个模型（缺 5 组特征的 2023～2025 样本），不是 `R20-M-V16` 的延长，不能当作"生产模型训练到最新"。

## 下一步（需要用户在生产机器上做或提供数据）

- 在生产机器上把 `train_v16_full.py` 的 `TRAIN_END` 改成 2026-09-22，并先把上面三类缺口的 ext 标签补齐（`max_gain_labels_ext_cache.parquet` 拷过去即可；`labels_10d_ext*` 要用同样办法补）；训练 `r20_v16_all_nost` 的同时还要重训 `regressor_gain`、`regressor_dd`（池 A 用它们），输出放非受保护目录，比较后再由用户决定是否替换 `output/production/`。
- 或者把缺失的主表拷到本机，我再接手训练、对比。
- 训练完成并使用了保留窗口之后，再把窗口状态改成 consumed 并登记在这里。

## 局限

- 对"训练到最新"，最新可用标签日是 2026-09-22（日线缓存到 10-29，标签要 20 个交易日）。
- 标签重建只验证了 2025-01-02 至 2026-01-26，2026-01-27 之后没有对照基准。

## 交接（2026-11-25，用户要求写入）

### 后续对话

用户：把缺的主表拷到本机，你来训练。→ 我答：本机还没有这些表，请拷过来。
用户：表已拷好，开始训练。→ 我核查：`output/` 下五个特征目录仍只有 `*_ext_*` 分片（目录时间戳 10-29 没变），`output/cogalpha_features/` 不存在；`D:\aicoding\stockagent-analysis` 内容与 C 盘一致；全盘搜索 `features.parquet`、`amount_features.parquet`、`labels_10d.parquet` 无结果。**没训练。**
用户：拷贝的文件应该在哪里？是在我原来的电脑里吗？→ 我答：是，在跑生产模型的原电脑上，路径见下表。
用户：写入交接文档，并备注下一步应该是在当前电脑重新训练；回顾一下最后，缺失了什么。→ 本节。

### 当前状态（截至 2026-11-25）

- 已完成：宪法一行修订、标签重建与延长（见上，commit `917228cfe`）。
- **未完成：没有训练任何模型。** `output/production/*`、`config/pool_a_r20_target_v1.json` 未动。保留窗口状态仍是 reserved（训练真正用到后再改 consumed）。
- 阻塞原因：训练输入没有到位。本机核查时，以下文件都不存在。

### 缺失清单（本机 `C:\aicoding\stockagent-analysis\output\` 下）

| 路径 | 缺的文件 | 说明 |
|---|---|---|
| `amount_features\` | `amount_features.parquet` | 主表，2023～2026-01-26；本机只有 `_ext_*` |
| `moneyflow\` | `features.parquet` | 同上 |
| `pyramid_v2\` | `features.parquet` | 同上 |
| `v7_extras\` | `features.parquet` | 同上 |
| `mfk_features\` | `features.parquet` | 同上 |
| `cogalpha_features\`（整个目录） | `features.parquet`、`labels_10d.parquet`，如有 `labels_10d_ext*.parquet` | 目录不存在；`train_v15_refresh.load_window` 会读 |

这些在原电脑（生产机）上，不是本机。拷到本机同名目录即可，`cogalpha_features` 需新建。如果原电脑上也没有 `labels_10d_ext*`，用日线缓存按同样定义重建，重建后先和旧标签核对是否一致。

### 备注：下一步

**下一步应该是在当前电脑（这台笔记本）重新训练**，前提是上表的文件已拷到位。步骤：

1. 先核对文件齐全（上表六项）和日期覆盖（主表到 2026-01-26 或更晚，`_ext` 接续）。
2. `train_v16_full.py`（仓库根目录）：`TRAIN_END` 改为 `20260922`；`OUT_BASE` 改到非受保护目录，不要写入 `output/production/`。
3. 训练 `r20_v16_all_nost`，并重训 `regressor_gain`、`regressor_dd`（池 A 用）；`r10` 是否需要重训另议。
4. 和旧 `R20-M-V16` 逐项对比；训练到最新之后保留窗口已作废，对比不再是样本外，只能报 in_sample / reused_holdout。
5. 训练用到保留窗口后，把窗口状态改成 consumed 并写入 wiki。
6. 替换 `output/production/` 需要用户明确指示后再 `propose` / `decide`，署用户名。

### 未核实的事

- 主表的列和训练代码期望的是否一致，要等文件到位后才能看。
- 2026-01-27 之后的重建标签没有对照基准。

## 2026-11-29：在本机重训完成

用户：你是不是缺了很多数据表/训练输入？要不然你就自己重新训练吧。→ 本机重算缺失主表并训练。**上面的"缺失清单"和"为什么没能训练"到此作废**：不需要从原电脑拷表。

### 为什么能在本机做

现有主标签本来就从 2024-01-02 开始，本机日线、资金流原始缓存也从这天开始；236 个特征都能找到来源。
`scripts/rebuild_main_features.py` 复用生产特征函数，写到 `output/rebuilt_main/`（860MB，不入库，可重建）。

- 52 个特征（amount、moneyflow、mfk、pyramid、v7）：和 36 个生产日分片（2026-07-01～09-28，按 `rebuild_manifest.json` 的 kept_production）匹配上的行逐列 100% 一致（容差 1e-3）；约 4% 的生产行没匹配上。证据 `output/experiments/r20_latest_20261129/fidelity_aux.txt`。
- cogalpha 8 个：没有生产分片可对照。第一次重算量级偏大约 100 倍（成交量单位），按"股"重算后和旧模型记录的取值范围同一量级（`amihud` 最大值仍差数倍）。不是逐位核对。
- 局限：缓存从 2024-01 起，2024 年初滚动特征的窗口不完整。

### 结果（`scripts/train_r20_latest.py`，输出 `output/r20_latest/`）

| 版本 | 训练到 | 树数 | 验证 IC / RankIC |
|---|---|---|---|
| 旧 R20-M-V16 | 04-13 | 144 | 0.3313 / 0.3946 |
| A 对照（复刻） | 04-13 | 94 | 0.3298 / 0.3902（验证起点 01-16） |
| B 原流程 | 09-22 | **4** | 0.2476 / 0.2473（验证起点 06-22，不可和上两行比） |
| C 按 B 树数全量拟合 | 09-22 | 4 | 无验证 |
| D 沿用生产树数全量拟合 | 09-22 | 144 | 无验证 |

- B、C 退化：每天只有 10～15 个不同预测值，不能用。原流程的早停在 06-22～09-22 这段上第 4 棵就停了。
- D 是在看到 B 退化之后加的版本；树数取自旧模型，没有在新数据上挑。
- gain/dd：B 版 5 / 8 棵（验证起点 06-30，秩 IC 0.255 / 0.366）；D 版用生产树数 21 / 6。三版在 `maxgain_{B,C,D}/`。

预测对比（`scripts/compare_r20_latest.py`，08-06～09-22 共 34 天，只比预测，没用收益结果）：

| 对比 | 日均秩相关 | 日 Top100 平均重合 |
|---|---|---|
| 旧(按股) vs A 对照 | 0.744 | 49.8 |
| 旧(按股) vs D | 0.223 | 10.2 |
| 旧(按股) vs B | 0.189 | 5.6 |
| 旧(按股) vs 旧(按手) | 0.918 | 79.2 |

- 对照版指标几乎复现，但 Top100 只和旧模型重合一半：同一流程换成重算数据，名单本身就有这么大波动（另有树数 94 对 144 的差别）。
- D 和旧模型 Top100 只重合约 10 只，是实质上不同的模型。D 在这 34 天上是样本内。**没有任何样本外数据能说明 D 比旧模型好还是差。**
- 池 A 阈值（gain≥25、dd≥−15）和排序是按旧模型的预测尺度定的；新模型下的入池数量和表现没有评估。

### 发现：成交额特征训练/打分单位不一致

旧模型的切分阈值（`amount_log` 4.0～5.4、`amount_1d` 中位约 130）对应成交量按"股"；`daily_review.py` 用 Tushare"手"，生产打分器读它写出的分片。涉及 amount_1d、amount_5d_avg、amount_20d_avg、amount_log。按上表，两种输入下日 Top100 平均差约 21 只。生产机实际运行情况没有核实；生产代码没改。metaRSI 记为故障信号 `r20_amount_unit_skew`。另：打分器取不到当日 cogalpha 时会退回主表最新一天（旧值）或缺失。
B/C/D 的成交额特征按"手"训练（和每日更新一致）；cogalpha 按"股"（唯一生成脚本的单位），目前没有每日更新脚本，**D 上线前必须先解决 cogalpha 的每日生成**。

### 保留窗口与授权

`check --read 20240102..20260922` 返回违规（与保留窗口重叠），依据是用户 2026-11-20 的明确决定和宪法修订继续。窗口状态**仍是 reserved**（S20 影子规则按宪法仍在此计分），只加了备注：对 R20 系列不再是样本外。此前写的"训练后改 consumed"不采用。
`output/production/*`、`output/lgbm_maxgain/*`、池 A 配置未改。替换需用户明确指示后 propose / decide。
