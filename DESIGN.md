# 可测量推荐控制面实验台 · 项目设计文档

| 项 | 内容 |
|---|---|
| 项目代号 | `rec-control-lab` |
| 文档状态 | 设计定稿（可用于开工） |
| 一句话定位 | 不是在做一个推荐系统，而是在给一条最小推荐链路装**可测量的控制面**：用同一份数据、同一套口径，量化"规则层、实时特征、在线学习、LLM 偏好指令"各自贡献了多少、多快生效、误伤了什么。 |
| 价值判据 | 可复现 > 可测量 > 能讲清每层贡献。**不以"首创"为目标。** |
| 硬约束 | 单机 32GB 内存、`docker compose up` 一键可跑、GPU 非必需、全部结论可复算 |

---

## 0. 阅读路径

- 只想判断"值不值得做"：读 **§2 调研结论** + **§13 诚实性边界**
- 要开工：读 **§3 需求规格** → **§4 架构** → **§5 数据契约** → **§6 模块** → **§10 仓库结构**
- 要写实验/论文式报告：读 **§7 实验设计** + **§8 指标协议**
- 要部署/复现别人的环境：读 **§9 部署** + **附录 C**

---

## 1. 项目定位

### 1.1 问题陈述

推荐系统的开源生态里，"怎么把模型跑准"和"怎么把链路接通"已经被做透了；但**"策略改动怎么被测量"几乎没有对应物**。具体表现为三个缺口：

1. 用户点"不感兴趣"后到底第几刷不再出现同类，没人把 TTL、相似扩散 TopK、相似度阈值、排序惩罚因子参数化成可画的权衡曲线；
2. 规则层秒级止血 / 实时特征 / 在线学习 / LLM 偏好翻译，四条机制散落在不同项目、不同数据、不同指标里，无法比较；
3. 训练时看到的特征和推理时用上的特征是否一致，缺轻量、可量化、可自动跑的验证工具。

本项目的产出不是"更准的推荐"，而是**一套能回答上述三个问题的实验台与一组可复算的结论**。

### 1.2 目标与非目标

**目标（Goals）**

- G1：把「反馈生效延迟 / 生效刷数 / 误伤率」做成一等公民指标，产出可复算的参数权衡曲线。
- G2：在同一数据、同一时间切分、同一排序底座、同一指标口径下，完成四层机制消融，给出"哪层负责快、哪层负责准"的量化表。
- G3：把训练-推理特征一致性做成自动化验证工具（snapshot 重放 + 逐字段不一致率 + point-in-time join 对照）。
- G4（增量）：实现"自然语言指令 → 结构化偏好 delta → 在线生效 → 版本化回放"，严格区别于聊天式推荐。
- G5：任何第三方 `git clone` 后一条命令起环境、一条命令复算报告里每个数字。

**非目标（Non-Goals，明确不做）**

| 不做 | 原因 |
|---|---|
| 自研推荐模型（DIN/DIEN/双塔/LightGBM 之外的新结构） | 算法层饱和，用现成底座即可 |
| 生成式推荐 / 语义 ID / OneRec 复现 | 方向饱和、需 4–8 卡 A100、与"测量反馈控制"目标不同轴 |
| 对话式 / 多轮聊天推荐 | 饱和；且本项目做的是"编辑可读画像变量"，输入输出协议不同物 |
| 照抄工业全链路（Flink + Kafka + Feast + 参数服务器） | 与 32GB 单机可复现冲突；运维成本会吃掉核心价值 |
| TB 级数据（Criteo）、Amazon 全量 | 单机约束 + 无显式负反馈/曝光信号 |
| 宣称线上 A/B 结论、宣称真实用户投诉率 | 无真实流量；只有日志回放 + 反事实估计 |

### 1.3 名词表

| 术语 | 定义 |
|---|---|
| 数据面 | 召回 → 排序 → 重排 → 曝光 → 日志回流 → 训练样本 → 模型发布 的主链路 |
| 控制面 | 黑名单、扩散降权、惩罚因子、偏好 delta、版本链、下发开关等"不改模型即可拨动的开关" |
| 生效延迟 `L_effect` | 负反馈事件发生后，推荐列表中目标物品及扩散集合曝光率下降达到阈值所需的时间（严格定义见 §8.3） |
| 生效刷数 `Sweep(T)` | 观测窗内因负反馈被实际压制的曝光槽位数（分直接/扩散） |
| 误伤率 `CDR` | 被压制物品中"用户并未表达负反馈"的比例及由此造成的正反馈损失（代理 + 反事实双定义） |
| 偏好 delta | 结构化、可 diff、可审计、可回放的画像变量变更，非自然语言画像文本 |
| snapshot | 在线推理时落盘的原始特征现场，训练样本从它派生而非重新拼 KV |

---

## 2. 调研结论（设计依据）

### 2.1 生态饱和度地图

| 层次 | 代表项目 | 拥挤度 | 本项目态度 |
|---|---|---|---|
| 推荐算法框架 | RecBole（100+ 模型 / 44 数据集）、Microsoft Recommenders、Torch-RecHub、FuxiCTR、DeepCTR、EasyRec | 极高 | **只当基线依赖**，不自研 |
| 中文教学向工业链路 | Datawhale fun-rec / FunRec、王树森《小红书推荐系统公开课》配套仓库 | 极高 | **只做术语对齐与协议参照** |
| 实时链路 demo | Flink+Kafka+Redis 类、spark-recommender-system、Spotify Recommender 大数据版 | 高但同质化 | 链路不重做，**在其上叠可观测控制面** |
| 特征平台 | Feast | 成熟工具 | 协议参照 + 可选黄金对照，不常驻 |
| LLM 内容表征 | 小红书官方 NoteLLM / NoteLLM-2 | 官方开源 | 借鉴"生成任务增强表征"，数据不公开故不依赖 |
| 生成式推荐 | MiniOneRec、TIGER、LC-Rec | 高 | 明确不投入 |
| 对话式推荐 | CRSLab、LLM-REDIAL、Agentic-RecSys、SnipRec | 高 | 明确不投入（易踩"同名不同物"陷阱） |
| 端到端闭环 | Qilin 搜推一体化个人项目、RecGym | 低但有参照物 | 不重做仿真器；差异点＝**真实日志回放 + 控制面干预** |
| **可测量控制面 / 闭环实验台评测** | 基本空白 | **低** | **本项目主战场** |

**结论**：算法层、教学层、生成式层、对话层是红海；实时链路层拥挤但缺测量面；低拥挤空位集中在"控制面可测量化"。

### 2.2 真实空位与优先级

| 编号 | 空位 | 空位性质 | 风险 | 优先级 |
|---|---|---|---|---|
| E1 (a) | 反馈生效延迟 / 生效刷数 / 误伤率的参数化权衡 | 已有"响应性"研究只测"下一步推荐与 dislike 物品的相似度"，无参数曲线 | 误伤率无 ground truth；`W`/`δ` 敏感；dislike 稀疏 | **P0** |
| E3 (c) | 训练-推理一致性自动验证 | Feast 给了正确语义，缺轻量量化工具 | 易做成"跑一次 Feast 对比一下" | **P0**（可信度压舱石） |
| E2 (b) | 四层机制同口径消融 | 工业全景有，可复现消融没有 | 最易做成"堆料"；层间耦合 | **P1** |
| E4 (d) | LLM 偏好指令 → delta → 生效 → 回放 | 概念区分度最高、开源基本无对应物 | 极易滑回聊天式推荐；版本链工程量大 | **P2（时间允许再做）** |

优先级依据：E1/E3 最符合"可复现、可测量"且不易翻车；E2 需严控消融协议；E4 不作项目骨架。

### 2.3 数据集结论

能否做生效延迟实验，取决于同时具备 **①曝光（含未点击）②显式负反馈③高精度时间戳**。按此硬筛：

| 数据集 | 曝光/负反馈 | 时间戳 | 32GB 单机 | 角色 |
|---|---|---|---|---|
| **KuaiRand-1K** | 随机曝光干预 + 12 种反馈含 dislike/hate | 有 | 极轻 | **主数据源**：唯一能同时支撑生效延迟、误伤率、消融 |
| Qilin | 交互历史 + 候选池，中文类目 | session | 极轻（推荐集 83,437/11,115） | **中文语义贴合度**：LLM 指令解析、5 分钟同类目 context |
| MovieLens-25M / MIND-small | ML 无曝光；MIND 有 impression log 但无显式 dislike | 有 | 轻松 | **排序基线校准**：证明四层消融里排序层没退化 |
| Amazon Reviews '23 / 天池新闻 / Criteo | 无曝光或 TB 级 | — | 不适合 | 不采用 |

**三层数据策略**：KuaiRand-1K 主实验 → Qilin 中文语义 → MovieLens/MIND-small 排序基线校准。

**必须承认的数据局限**：KuaiRand 的 dislike 相比 skip 稀疏得多；"误伤率"无人工标注 ground truth，只能定义为代理指标 + 小样本人工抽检 + 随机曝光反事实估计。这是结论外推的硬边界（见 §13）。

### 2.4 技术选型结论

硬约束（单机一键、32GB、GPU 非必需）下，"标准工业栈"是错配：

| 组件 | 首选 | 关键理由 | 降级 |
|---|---|---|---|
| 消息队列 | **Redpanda**（单二进制、无 JVM/ZooKeeper、Kafka 兼容 API） | 单机占用远低于 Kafka | Redis Streams / 进程内 asyncio 队列 / Parquet 追加写 |
| 流处理 | **单进程 Python 流式**（asyncio + 定时窗口） | 事件量十万~百万级；Flink 的 JobManager/TaskManager/checkpoint 会让一键启动变脆弱 | Flink 仅作 `--profile flink` 协议对照 |
| 在线 KV | **Redis** | 黑名单 TTL 天然契合 `expire`；含 Streams | 进程内 dict + 定期落盘 |
| 向量检索 | **Faiss**（Flat/IP，量大换 HNSW） | 相似扩散 TopK 需 ANN | sklearn 余弦 + numpy |
| 特征一致性 | **自研 point-in-time join（Parquet + DuckDB/pandas）** | Feast 双栈重、offline store 对 created_timestamp 支持不齐 | Feast 作黄金对照 |
| 排序底座 | **LightGBM（CPU）** 出分，RecBole/Torch-RecHub 可选出 baseline | 避免自研模型 | 有卡再上浅层 DL |
| 本地 LLM | **Qwen 0.5B/1.7B-Instruct**，仅做受限 JSON 抽取 | 指令→delta 是受限输出任务 | 正则/槽位填充；离线预生成 delta 字典 |
| 编排 | `docker compose` + `--profile` 三档 | 硬约束 | — |

**GPU 非必需落地**：排序走 CPU；LLM 层置 `llm` profile，无 GPU 自动切规则解析/预生成 delta 表，保证 `docker compose up` 后核心实验完整可跑。

### 2.5 工业架构可裁剪的三条原则

来源：B 站《B站推荐模型数据流的一致性架构》（官方技术公众号，可信度高）与小红书技术大会分享的二次整理（半官方口径）。**取原则，不取组件。**

1. **快照即真值**：在线推理把原始特征现场 dump 成 snapshot，训练样本从 snapshot 派生，根除"训练值 ≠ 推理值"。裁剪：落本地 Parquet，字段裁剪到模型所需（B 站单条 250KB+/上千字段，用 protobuf partial decode 才把解析从 14ms 压到 1.5ms；本项目用 Parquet 按需列读，避开该性能坑）。
2. **事件驱动 + 时间驱动双下发**：纯固定时间窗下发牺牲时效；B 站加事件驱动后自述时效提升 60%。裁剪：实现"超时下发 + 会话结束下发"两条路径，并把**下发延迟分布**本身做成可测指标（直接支撑 `L_effect`）。
3. **特征计算单点定义**：B 站用 fealib（C++ lib + JNI）保证在线/近线/离线三处一致。裁剪：写成**一个纯 Python 模块** `features/`，在线推理、离线样本、回放三处只 import 这一份，禁止复制逻辑。

小红书侧可裁剪：**秒级行为回流 + 过去 5 分钟同类目交互 context 特征**（作为 E2 的"实时特征层"实验单元，且可测回流延迟/特征新鲜度）；**分层训练节奏**降级为"base 日训 + 小时级增量续训 + 分钟级规则/KV 更新"，并诚实标注"分钟级是规则层生效，不是模型参数分钟级更新"；**推理与训练解耦**（模型文件版本化、worker 热加载），让四层可独立开关与回滚。

### 2.6 来源可信度分级

| 级别 | 内容 | 使用方式 |
|---|---|---|
| A（官方原文） | B 站一致性架构；KuaiRand 论文/数据集页；Feast 文档；各 GitHub README | 可作设计依据，数字保留出处 |
| B（半官方/二次整理） | 小红书秒级回流、5 分钟 context、ODL 分钟级、base+增量+worker-ps | 作方向参照，**具体数字不作普适结论** |
| C（第三方解读/推测） | 各排序因子权重、流量池阈值、自媒体算法拆解 | **不进入设计文档结论** |

---

## 3. 需求规格

### 3.1 功能需求

| ID | 需求 | 优先级 |
|---|---|---|
| FR-01 | 数据适配层：KuaiRand-1K 为主，Qilin / MovieLens / MIND-small 为可插拔 adapter，统一输出内部事件 schema | P0 |
| FR-02 | 最小数据面：多路召回（ItemCF + 向量 + 热门）→ LightGBM 精排 → 重排 → 曝光日志 | P0 |
| FR-03 | 控制面：Redis 黑名单（TTL）+ Faiss 相似扩散（TopK/θ）+ 排序惩罚因子 λ，全部参数注册表化 | P0 |
| FR-04 | 事件总线：Redpanda 接行为/反馈/指令事件，Python 流式消费，双驱动下发 | P0 |
| FR-05 | 单一特征模块 `features/`：在线、离线、回放共用；point-in-time join 实现 | P0 |
| FR-06 | snapshot dump + 一致性校验器：逐字段不一致率、分数漂移分布、穿越检测 | P0 |
| FR-07 | 指标引擎：离线排序指标 + 在线工程指标 + 自创主指标（`L_effect`/`Sweep`/`CDR`） | P0 |
| FR-08 | 实验编排器：参数网格、固定种子/时间切分、超参随结果落盘、一键复算 | P0 |
| FR-09 | 四层机制开关 `rule_block` / `realtime_feat` / `periodic_retrain` / `llm_delta` 与消融矩阵 | P1 |
| FR-10 | LLM 指令层：单轮自然语言 → JSON delta（schema 约束 + 校验重试）+ 版本链 + 回放接口 | P2 |
| FR-11 | 轻量可视化：参数权衡曲线、消融表、一致性报告、下发延迟分布 | P1 |
| FR-12 | 降级与复现：三档 profile、降级矩阵、`make reproduce` 复算全部结论 | P0 |

### 3.2 非功能约束

| ID | 约束 |
|---|---|
| NFR-01 | 单机 32GB 内存可跑 core 档；不要求 GPU |
| NFR-02 | `docker compose up` 后无需手工装 Kafka/Flink/HBase；首次启动 ≤ 5 分钟出可交互界面 |
| NFR-03 | 推荐接口 P99 ≤ 200ms（core 档、单机、KuaiRand-1K 规模）；控制面下发 P99 单独报 |
| NFR-04 | 固定随机种子 + 固定时间切分；所有超参 `TTL/TopK/θ/λ/W/δ` 随结果落盘 |
| NFR-05 | 报告里每条结论可指向一个可重跑实验与一个明确数据口径 |
| NFR-06 | 所有组件可降级；任一可选组件缺失时核心实验（E1/E3）仍完整可跑 |
| NFR-07 | 特征计算逻辑只有一份实现，禁止在在线/离线/回放三处复制 |

### 3.3 验收标准（Definition of Done）

| # | 验收项 | 判据 |
|---|---|---|
| 1 | 一键复现 | 干净环境 `docker compose up` + `make reproduce` 产出与文档一致的 4 张核心图表与 1 张消融表 |
| 2 | E1 曲线 | 网格扫 ≥ 3 组参数，输出「生效刷数 vs 误伤率」曲线，附 `W`/`δ` 敏感性分析 |
| 3 | E2 消融 | 7 行消融表（base + 4 单层 + 2 关键组合），报 ΔGAUC / Δ`L_effect` / ΔCDR / ΔP99 与交互项 |
| 4 | E3 一致性 | 输出逐字段不一致率、分数漂移分布、point-in-time join 与 random join 的指标差 |
| 5 | E4（若做） | 单轮指令→delta→生效→回放闭环可演示，且明确不含多轮对话 |
| 6 | 指标纪律 | 同时报 AUC 与 GAUC；报 Calibration；用 TP99 而非均值；时间序切分而非随机切分 |
| 7 | 诚实性 | 报告含"仿真非线上 A/B""误伤率为代理指标""分钟级为规则生效非 ODL"三条声明 |
| 8 | 排序不退化 | MovieLens/MIND-small 基线证明控制面收益未被排序退化污染 |

---

## 4. 总体架构

### 4.1 分层图

```mermaid
flowchart TB
  subgraph SRC["数据源层"]
    A1["KuaiRand-1K（主）"]
    A2["Qilin（中文语义）"]
    A3["MovieLens / MIND-small（基线校准）"]
  end

  subgraph CTRL["控制面 · Control Plane"]
    C1["参数注册表<br/>TTL / TopK / θ / λ / W / δ"]
    C2["Redis 黑名单 + 扩散降权表"]
    C3["偏好 delta 版本链"]
    C4["机制开关<br/>rule_block / realtime_feat /<br/>periodic_retrain / llm_delta"]
    C5["LLM 指令解析（可选）"]
  end

  subgraph BUS["事件与流层"]
    B1["Redpanda / Redis Streams"]
    B2["Python 流式消费<br/>超时下发 + 会话结束下发"]
  end

  subgraph DATA["数据面 · Data Plane"]
    D1["多路召回 ItemCF / Faiss / 热门"]
    D2["LightGBM 精排"]
    D3["重排：去重 / 频控 / 打散 / 黑名单 / 扩散降权"]
    D4["snapshot dump（Parquet）"]
    D5["单一特征模块 features/"]
    D6["point-in-time join → 样本 → 训练 → 版本化发布"]
  end

  subgraph MEAS["测量面 · Measurement Plane"]
    M1["指标引擎<br/>GAUC/NDCG/Calibration<br/>L_effect / Sweep / CDR / P99"]
    M2["一致性校验器"]
    M3["实验编排器 + 复算脚本"]
    M4["图表 / 报告"]
  end

  SRC --> D1
  C1 --> C2 & C3 & C4 & D3
  C5 --> C3
  C2 & C3 --> D3
  D1 --> D2 --> D3
  D3 --> D4 --> D5 --> D6
  D6 -.模型版本热加载.-> D2
  D3 -->|曝光/行为/反馈/指令事件| B1 --> B2
  B2 --> C2 & C3 & M1
  D4 & D5 --> M2
  C1 & C4 & M1 & M2 --> M3 --> M4
```

**关键设计：控制面与数据面解耦。** 四层消融只需拨 `C4` 的开关，不改数据面代码；参数扫描只改 `C1`，不改逻辑。这是"同口径消融"能成立的结构性前提。

### 4.2 三条请求时序

**① 推荐请求（同步，P99 目标 ≤ 200ms）**
```
GET /rec?user_id=u&n=20
  → 读控制面快照（黑名单、delta 版本、机制开关）        [Redis, <2ms]
  → 多路召回（各路 Top-200，合并去重）                  [Faiss/内存]
  → features/ 组装特征（含实时 context）                 [单一模块]
  → LightGBM 精排打分 → 多目标融合
  → 重排 Pipeline：过滤去重 → 混排配额 → 多样性 → 黑名单/扩散降权 → 校验
  → dump snapshot（异步落 Parquet，不阻塞响应）
  → 返回 20 条 + 埋点元数据（request_id / model_ver / feat_ver / delta_ver / exp_id）
```

**② 反馈事件（异步，控制面核心）**
```
POST /feedback {user_id, item_id, type: dislike|hate|skip, ts, request_id}
  → 事件入 Redpanda（带 event_time 与 ingest_time）
  → 流式消费：
      · 写黑名单 key=blk:{u}:{i} TTL=TTL
      · Faiss 取 item embedding 的 TopK 近邻，按 θ 过滤写 demote 表（TTL 短于黑名单）
      · 更新用户"过去 N 分钟同类目交互计数"
  → 控制面版本号 +1，记录生效起点 t₀
  → 测量面开始按 W/δ 判定 L_effect
```

**③ 指令事件（可选 E4）**
```
POST /instruction {user_id, text: "别推美妆了，想看无糖食谱"}
  → Qwen 0.5B/1.7B + JSON schema + 校验重试
  → 结构化 delta {category_down, tag_up, strength, ttl, scope, version}
  → 冲突检测 → 写 C3 版本链 + Redis（带版本号与 TTL）
  → 重排层读取当前 delta 版本做规则调整
  → 回放接口：给定历史 request + delta_version，重放当时排序结果
```

### 4.3 时间与一致性模型

- **双时间**：所有事件带 `event_time`（发生）与 `ingest_time`（到达）；指标以 `event_time` 为准，延迟以 `ingest_time - event_time` 报"回流延迟"。
- **水位与乱序**：流式侧设水位线（允许迟到 `late_tolerance`），超时下发与会话结束下发双触发；重复事件按 `event_id` 幂等。
- **版本链**：`model_ver` / `feat_ver` / `delta_ver` / `exp_id` 四元组随每次曝光埋点落盘，使任意历史结果可归因、可回放。
- **一致性纪律**：训练样本从 snapshot 派生；特征计算只经 `features/`；point-in-time join 强制 `created_timestamp <= event_timestamp`。

---

## 5. 数据契约

### 5.1 统一事件 schema（`Event`）

```jsonc
{
  "event_id": "uuid",              // 幂等键
  "event_time": 1710000000123,     // ms，业务发生时间
  "ingest_time": 1710000000180,    // ms，到达流式层时间
  "user_id": "u_123",
  "item_id": "i_456",
  "request_id": "r_abc",           // 关联曝光
  "type": "exposure|click|dislike|hate|skip|play|instruction",
  "value": 0.83,                   // 播放完成率 / 停留时长等，可空
  "context": { "category": "美妆", "session_id": "s_1", "pos": 3 },
  "model_ver": "lgb-0007",
  "feat_ver": "feat-0003",
  "delta_ver": "delta-0012",
  "exp_id": "E1_ttl7_topk50"       // 实验编号，贯穿全链路
}
```

**Adapter 责任**：把 KuaiRand 的 12 种反馈映射到 `type`；把随机曝光槽位标记 `context.is_random_exposure=true`（供反事实估计）；Qilin / MovieLens / MIND 各写一个 `adapters/<name>.py`，输出必须通过上述 schema 校验。

### 5.2 特征 schema 与单一模块

`features/` 输出 `FeatureVector`，字段分组：

| 组 | 字段示例 | 来源 | 时效 |
|---|---|---|---|
| 用户长期 | `u_cat_affinity_*`、`u_total_clicks` | 离线批（日） | T+1 |
| 用户实时 | `u_cat_interact_5min`、`u_recent_items` | 流式（Redis） | 秒级 |
| 物品 | `i_popularity`、`i_embedding`（Faiss 同源） | 离线/批 | 日 |
| 上下文 | `hour`、`device`、`request_pos` | 请求 | 实时 |
| 控制面 | `blk_hit`、`demote_weight`、`delta_strength` | Redis | 秒级 |

> **NFR-07 硬规则**：`features/compute.py` 是唯一实现；在线推理、离线样本生成、回放三处 `from features import compute`，代码审查时以"是否存在第二份特征拼接逻辑"为检查项。

### 5.3 snapshot schema

在线推理时异步落 Parquet，字段裁剪到模型所需 + 版本四元组 + `event_time` + `created_timestamp`。**不落全量原始字段**（避开 B 站 250KB/条的 IO 坑）。用途：训练样本派生、一致性重放、穿越检测。

### 5.4 偏好 delta schema

```jsonc
{
  "version": "delta-0012",
  "user_id": "u_123",
  "source_text": "别推美妆了，想看无糖食谱",
  "parsed_at": 1710000000200,
  "ops": [
    {"field": "category", "value": "美妆", "op": "down", "strength": 0.8},
    {"field": "tag",      "value": "无糖",  "op": "up",   "strength": 0.6}
  ],
  "ttl": "7d",
  "scope": "homefeed",
  "parent_version": "delta-0011",   // 版本链，支持 diff 与回滚
  "parser": "qwen-0.5b|rule|pregen"
}
```

校验规则：op 白名单、strength ∈ [0,1]、ttl 可解析、与 parent 冲突检测（同 field+value 反向 op 需显式覆盖）。**不做多轮对话、不生成推荐话术。**

### 5.5 参数注册表（`config/params.yaml`）

| 参数 | 含义 | 默认 | 实验范围 |
|---|---|---|---|
| `blk_ttl` | 黑名单 TTL | 7d | 1h / 1d / 7d |
| `demote_ttl` | 扩散降权 TTL | 3d | 6h / 1d / 3d |
| `diff_topk` | 相似扩散 TopK | 50 | 10 / 50 / 200 |
| `diff_theta` | 相似度阈值 θ | 0.85 | 0.70 / 0.85 / 0.95 |
| `penalty_lambda` | 排序惩罚因子 λ | 0.1 | 0.01 / 0.1 / 0.5 |
| `W` | 生效确认窗口（请求数） | 3 | 2 / 3 / 5 |
| `delta` | 曝光率下降阈值 δ | 0.5 | 0.3 / 0.5 / 0.7 |
| `T` | Sweep 观测窗 | 20 刷 | 10 / 20 / 50 |
| `context_window` | 同类目交互计数窗口 | 5min | 1 / 5 / 30min |
| `W_late` | 允许迟到水位 | 30s | — |

**规则**：任何实验运行都把完整参数快照写入 `runs/<exp_id>/params.json`；图表标题必须带上当次参数。

### 5.6 数据集适配层接口

```python
class Adapter(Protocol):
    name: str
    def load(self, path: Path) -> Iterator[Event]: ...
    def item_embeddings(self) -> np.ndarray: ...      # 供 Faiss
    def ground_truth_positive(self, e: Event) -> bool: ...
    def split(self, by: Literal["time"]) -> tuple[list, list]: ...
```

---

## 6. 模块详细设计

| 模块 | 路径 | 职责 |
|---|---|---|
| M1 数据适配 | `adapters/` | 四个数据集 → 统一 Event；随机曝光标记 |
| M2 事件总线 | `bus/` | Redpanda 生产/消费；幂等；水位；双驱动下发 |
| M3 控制面 | `control/` | 黑名单、扩散表、delta 版本链、机制开关、参数注册表 |
| M4 召回/排序 | `serving/` | 多路召回、LightGBM 精排、模型热加载 |
| M5 重排 | `serving/rerank.py` | 策略 Pipeline（见下） |
| M6 特征 | `features/` | 唯一特征实现 + point-in-time join |
| M7 一致性 | `verify/` | snapshot dump/重放、逐字段 diff、穿越检测 |
| M8 指标 | `metrics/` | 三类指标实现 |
| M9 实验编排 | `experiments/` | 网格、消融、复算、出图 |
| M10 LLM 指令 | `llm/`（可选） | 单轮指令 → delta |
| M11 可视化 | `web/` | FastAPI + 轻前端 |

### M5 重排 Pipeline（控制面核心，顺序不可乱）

```
1 过滤去重：已读/通用过滤 → **负反馈过滤（黑名单、拉黑作者）**
2 混排与配额：内容形态、质量配额
3 多样性重排：MMR 类贪心 + 四维打散（λ 控制强度）
4 控制面降权：demote 表命中 → score *= (1 - λ·weight)；delta ops 调整
5 校验与修复：全量硬约束校验 + 局部修正
6 输出：最终 20 条 + FeatureLog（过滤原因、位置变化、惩罚分数）
```

> FeatureLog 与召回/精排日志合并入 snapshot 链路，供离线训练与分析——这是"策略层贡献可测量"的数据来源。

### M3 关键伪代码（对齐公开负反馈骨架，但参数化 + 可测）

```python
def handle_dislike(e: Event, p: Params):
    # 1. 直接屏蔽（TTL 可配）
    redis.set(f"blk:{e.user_id}:{e.item_id}", 1, ex=p.blk_ttl)

    # 2. 相似扩散（TopK / θ 可配）
    emb = index.get(e.item_id)
    ids, sims = index.search(emb, p.diff_topk)
    for j, s in zip(ids, sims):
        if s >= p.diff_theta:
            redis.set(f"demote:{e.user_id}:{j}", s, ex=p.demote_ttl)

    # 3. 测量面登记生效起点
    metrics.register_effect_probe(e, params=p)   # 记录 t₀、W、δ、exp_id
    control.bump_version()
```

### M6 point-in-time join（自研最小版）

```python
def pit_join(events: DataFrame, features: DataFrame) -> DataFrame:
    # 强制 created_timestamp <= event_timestamp，排除回填/修正值泄漏
    return duckdb.sql("""
      SELECT e.*, f.*
      FROM events e
      ASOF LEFT JOIN features f
        ON e.user_id = f.user_id
       AND f.created_timestamp <= e.event_timestamp
    """).df()
```

> Feast 的 `filter_by_created_timestamp=True` 是同一语义的黄金参照（`--profile feast` 下跑一次做对照），但不常驻依赖：并非所有 offline store 都支持该标志。

### M7 一致性校验器三项输出

1. **逐字段不一致率**：在线 snapshot 与离线重放逐字段 diff，按字段组聚合；
2. **分数漂移分布**：同一请求用两份特征过同一模型，报 `Δscore` 分布与 P99；
3. **穿越检测**：把候选特征 `event_time` 整体后移 `Δ`，若指标异常上升 → 含未来信息；同时报「point-in-time join 与 random join 的指标差」，量化随机切分虚高多少。

### M9 实验编排器

```
experiments/
  E0_baseline.yaml       # 排序底座 + 无控制面
  E1_effect_latency.yaml # 参数网格
  E2_ablation.yaml       # 7 行开关矩阵
  E3_consistency.yaml    # 一致性验证
  E4_llm_delta.yaml      # 可选
  run.py                 # 读 yaml → 生成 exp_id → 落 params.json → 跑 → 出图
```

复算保证：固定 `seed=42` + 固定时间切分；`make reproduce` 依次跑 E0→E4 并产出 `report/` 下全部图表与表格。

---

## 7. 实验设计

### 通用纪律（适用于全部实验）

- 同一数据（KuaiRand-1K）、同一时间切分、同一排序底座（LightGBM `lgb-0007`）、同一指标口径；
- 只切换机制开关或控制面参数，其余不变；
- 每次运行落 `runs/<exp_id>/{params.json, metrics.json, logs.parquet, figures/}`；
- 所有指标提供 `metrics.recompute(exp_id)` 复算入口。

### E0 基线

| 项 | 内容 |
|---|---|
| 假设 | 排序底座本身不退化 |
| 配置 | 四层开关全关；MovieLens-25M / MIND-small 额外跑一次校准 |
| 输出 | AUC、GAUC、NDCG@10/20、Recall@K、Calibration(ECE)、P99、QPS 分段 |

### E1：反馈生效延迟与权衡曲线（P0）

| 项 | 内容 |
|---|---|
| 假设 | `blk_ttl / diff_topk / diff_theta / λ` 对「生效刷数 vs 误伤率」存在可测的权衡前沿；规则层贡献了大部分即时改善 |
| 自变量 | 参数网格：TTL × TopK × θ × λ（先做单因素扫描，再取关键 3×3 组合）；`W`、`δ` 做敏感性分析 |
| 因变量 | `L_effect`、`Sweep(T)`（直接/扩散分开）、`CDR_content`、`CDR_experience`、推荐 P99、控制面下发 P99 |
| 控制变量 | 排序模型、召回通道、切分、随机种子 |
| 复算脚本 | `python experiments/run.py E1 && python metrics/recompute.py E1` |
| 产出 | ① 生效刷数 vs 误伤率权衡曲线 ② `L_effect` 随 θ/TopK 变化 ③ 下发延迟分布 ④ W/δ 敏感性表 |
| 翻车点 | 误伤率无 ground truth → 代理 + 200 条小样本人工给置信区间；dislike 稀疏 → 合并 skip/短停留为低权重负信号；`W`/`δ` 敏感 → 必须报敏感性 |

> **反事实估计（关键）**：KuaiRand 的随机曝光槽位提供无偏反事实。用"随机曝光物品在未受压制情况下的正反馈率"估计 `CDR_experience`，比"相似度代理"更可信。这是选 KuaiRand 而非 MIND 的核心理由。

### E2：四层机制同口径消融（P1）

| 行 | `rule_block` | `realtime_feat` | `periodic_retrain` | `llm_delta` |
|---|---|---|---|---|
| base | 0 | 0 | 0 | 0 |
| +规则 | 1 | 0 | 0 | 0 |
| +实时特征 | 0 | 1 | 0 | 0 |
| +在线学习 | 0 | 0 | 1 | 0 |
| +LLM delta | 0 | 0 | 0 | 1 |
| 规则+在线学习 | 1 | 0 | 1 | 0 |
| 全开 | 1 | 1 | 1 | 1 |

**只做 7 行，不做 2⁴=16。** 报告格式：每行相对 base 的 `ΔGAUC / ΔL_effect / ΔCDR / ΔP99`，外加两个交互项（规则+在线学习 是否显著优于单独叠加）。

**必须处理的耦合**：规则层挡掉的样本会改变在线学习的输入分布 → 明确消融顺序与交互项，否则贡献无法归因；机制时间尺度不同（秒级规则 / 分钟级特征 / 小时级训练）→ 统一到"同一观测窗 T"比较；单机"分钟级在线更新"须诚实标注为**周期性增量续训**，不冒充 ODL。

### E3：训练-推理一致性验证（P0）

| 项 | 内容 |
|---|---|
| 假设 | 自研 point-in-time join 与单一特征模块可把不一致率压到可量化水平；random join 会显著虚高指标 |
| 输出 | 逐字段不一致率表、分数漂移分布、`pit_join vs random_join` 指标差、时间扰动检验结果 |
| 对照 | `--profile feast` 跑一次 Feast point-in-time join 作为黄金参照 |
| 翻车点 | 避免做成"跑一次 Feast 对比一下"了事；snapshot 字段已按 §5.3 裁剪以控 IO；"不一致率→分数漂移"的因果只报相关性，不宣称完全隔离 |

### E4：LLM 偏好 delta 可回放（P2，时间允许）

| 项 | 内容 |
|---|---|
| 严格边界 | **单轮指令 → JSON delta**，不做多轮对话、不生成推荐话术、不输出推荐列表文本 |
| 配置 | Qwen 0.5B/1.7B-Instruct + JSON schema + 校验重试；降级为规则解析 / 预生成 delta 表 |
| 验证语料 | Qilin 中文类目做贴合度验证 |
| 输出 | delta 解析准确率（对照人工 100 条）、冲突检测命中率、delta 生效延迟、回放结果与原结果一致性 |
| 翻车点 | 极易滑回聊天式推荐；输出不稳定需 schema+重试；"可回放"要求 delta/model/feat 三版本齐备；局部改画像可能引发副作用需冲突检测 |

---

## 8. 指标与评测协议

### 8.1 离线排序指标（口径先锁死）

| 指标 | 口径纪律 |
|---|---|
| Recall@K | 命中正样本数/全部正样本数；与 HR@K=命中用户数/全部用户数 区分；候选集需明确 |
| NDCG@K | 声明增益是 0/1 还是分级（评分/时长）；位置敏感 |
| AUC / **GAUC** | GAUC = Σ wᵤ·AUCᵤ / Σ wᵤ，权重为曝光数或点击数，仅统计同时含正负样本的用户；**必须同时报 AUC 与 GAUC** |
| Calibration | ECE / 校准曲线 / LogLoss；**关键**：惩罚因子 λ 若破坏标定，多目标融合会失真 |

**切分纪律**：固定"训练集已交互物品 mask"与用户采样逻辑；**时间序切分**（按时间戳留一或按天切），随机切分会让指标虚高。Microsoft Recommenders 把这两件事固化进公共组件，照抄该工程纪律。

### 8.2 在线工程指标

- **TP99/P99**（不用均值）：推荐接口端到端、控制面策略下发接口、特征读取（Redis）三条链路**分别报**；
- **QPS** 分"召回/排序/重排/控制面"四段报；
- **控制面特有**：黑名单写入到全网生效的传播时延、下发延迟分布、特征新鲜度。

### 8.3 自创主指标形式化定义

**① 生效延迟 `L_effect`**

对一次负反馈事件 `e=(u,i,t₀)`：

```
L_effect = inf{ Δ > 0 : 在 t₀+Δ 之后连续 W 个请求窗口内，
                物品 i 及扩散集合 S(i) 在 u 的曝光列表中
                的出现率相对基线下降 ≥ δ }
```

`W`（确认窗口）、`δ`（下降阈值）为超参，**必须与报告一起公布并做敏感性分析**。

**② 生效刷数 `Sweep(T)`**：观测窗 T 内因负反馈被实际压制（移除或降权）的曝光槽位数，分「直接刷数」（物品 i）与「扩散刷数」（S(i)）。

> `L_effect` 与 `Sweep(T)` **必须同时报**：延迟低但只挡一条，与延迟高但挡一片，是不同策略品质。

**③ 误伤率 `CDR`**

- `CDR_content` = 被扩散压制、但用户从未表达负反馈、且与种子相似度低于阈值的物品数 / 全部被压制物品数；配合 200 条小样本人工标注给置信区间；
- `CDR_experience` = 压制后用户后续正反馈（点击/停留/收藏）损失量，用 KuaiRand 随机曝光槽位做**无偏反事实估计**，比相似度代理更可信。

**`CDR` 只能称代理指标，不得称真实用户投诉率。**

**④ 四层消融协议**：见 §7 E2，报告 ΔGAUC / Δ`L_effect` / ΔCDR / ΔP99 与交互项。

### 8.4 一致性验证协议

见 §6 M7 三项输出；point-in-time join 强制 `created_timestamp <= event_timestamp`；穿越检测用时间扰动检验。

### 8.5 统计与可信度

- dislike 稀疏导致统计功效不足：合并 skip/短停留为低权重负信号，并报告样本量与置信区间；
- 所有曲线附样本数；人工标注给 kappa 或置信区间；
- 固定 `seed=42`；参数网格每格重复 3 次取均值与方差。

### 8.6 离线指标与 A/B 的关系（必须承认）

离线 GAUC/NDCG 提升 ≠ 线上收益，尤其控制面改动：规则层秒级止血会牺牲一部分曝光多样性，离线指标测不出这种"体验税"。本项目定位：**离线指标用于机制快速筛选，`L_effect`/误伤率/P99 用于机制可信度论证**。无真实流量，用"历史日志回放 + 反事实估计"替代 A/B，并在报告中明确**这是仿真而非线上结论**。

---

## 9. 技术选型与部署

### 9.1 三档 profile

| Profile | 起什么 | 适用 |
|---|---|---|
| `core`（默认） | FastAPI + Redis + Faiss + 自研 pit_join + 轻前端 + 指标引擎 | 无 GPU、32GB 单机；**E1/E3 完整可跑** |
| `streaming` | core + Redpanda（+ 可选 Flink 协议对照） | 跑 E2 实时特征层、下发延迟分布 |
| `llm` | streaming + Qwen 0.5B/1.7B（本地） | 跑 E4；无 GPU 自动降级规则解析 |

```bash
docker compose up                          # core
docker compose --profile streaming up      # + 事件总线
docker compose --profile llm up            # + 指令层
make reproduce                             # 复算 E0~E3 全部图表与表格
```

### 9.2 降级矩阵

| 组件失效 | 降级 | 影响 |
|---|---|---|
| Redpanda 不可用 | Redis Streams → 进程内 asyncio 队列 → Parquet 追加写 | 丢失跨进程一致性，核心实验仍成立 |
| Redis 不可用 | 进程内 dict + 定期落盘 | 多进程一致性下降 |
| Faiss 不可用 | sklearn 余弦 + numpy | 万级物品足够 |
| Feast 未启 | 自研 pit_join（本来就是主实现） | 无影响 |
| 无 GPU / LLM 未启 | 规则解析或预生成 delta 字典 | E4 降级，E1~E3 不受影响 |
| 实时特征服务异常 | 用离线快照 / 默认值 | 在报告中标记为降级轮次，不计入主结论 |
| 重排复杂策略超时 | 跳过复杂重排，保留基础过滤与安全规则 | 先保证可用 |

### 9.3 环境要求

- CPU 8 核 / 内存 32GB（**内存是最关键项**）/ SSD ~100GB
- Docker + Docker Compose v2；Python 3.11
- 无 GPU 要求；有卡可选 `llm` profile
- 数据首次装入：KuaiRand-1K（Zenodo，带 md5 校验）、Qilin（MIT，HF）、MovieLens-25M / MIND-small

---

## 10. 仓库结构

```
rec-control-lab/
├── README.md                    # 一键启动 + 结论速览 + 诚实性声明
├── DESIGN.md                    # 本文档
├── docker-compose.yml           # core / streaming / llm 三档
├── Makefile                     # up / reproduce / verify / clean
├── config/
│   ├── params.yaml              # 参数注册表（§5.5）
│   └── profiles.yaml            # 机制开关与降级配置
├── adapters/                    # M1
│   ├── base.py                  # Adapter Protocol
│   ├── kuairand_1k.py           # 主数据源（含随机曝光标记）
│   ├── qilin.py / movielens.py / mind_small.py
│   └── schema.py                # Event 校验
├── bus/                         # M2 事件总线、幂等、水位、双驱动下发
├── control/                     # M3 黑名单、扩散表、delta 版本链、开关
├── serving/                     # M4/M5 召回、精排、重排 Pipeline、模型热加载
│   └── rerank.py
├── features/                    # M6 唯一特征实现（NFR-07）
│   ├── compute.py               # 单点定义，三处共用
│   └── pit_join.py
├── verify/                      # M7 snapshot dump / 重放 / 穿越检测
├── metrics/                     # M8 三类指标 + recompute.py
├── experiments/                 # M9
│   ├── E0_baseline.yaml ... E4_llm_delta.yaml
│   └── run.py
├── llm/                         # M10（可选）schema 约束、校验重试、冲突检测
├── web/                         # M11 FastAPI + 轻前端
├── data/                        # 数据集（gitignore，脚本下载 + md5）
├── runs/                        # 每次实验的 params/metrics/logs/figures（可复算）
└── report/                      # 由 make reproduce 生成，不手改
```

---

## 11. 实施计划

| 里程碑 | 内容 | 交付判据 |
|---|---|---|
| M0 骨架 | docker-compose core 档、Event schema、KuaiRand adapter、参数注册表 | `docker compose up` 出界面，能回放一条日志 |
| M1 最小闭环 | 召回→LightGBM 精排→重排→曝光→snapshot 落盘 | E0 基线指标跑通，P99 达标 |
| M2 控制面 | 黑名单 TTL + Faiss 扩散 + λ + 事件总线双驱动下发 | 点一下 dislike，下一刷可见变化，下发延迟可测 |
| M3 测量面 | 指标引擎 + `L_effect`/`Sweep`/`CDR` + 实验编排 + 出图 | **E1 曲线产出**（第一个可对外讲的结论） |
| M4 一致性 | snapshot 重放、逐字段 diff、pit_join、穿越检测 | **E3 三张表产出** |
| M5 消融 | 四层开关 + 7 行消融矩阵 + 交互项 | **E2 消融表产出** |
| M6 增量 | LLM 指令→delta→版本链→回放 | E4 可演示（若时间允许） |
| M7 收口 | `make reproduce`、报告、诚实性声明、README | 干净环境一键复算全部结论 |

**建议节奏**：M0→M3 是项目骨架，必须先完整跑通再往后加；M6 明确是"若时间允许"，不得让它阻塞 M3/M4 的交付。

---

## 12. 风险登记册

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| 误伤率无 ground truth 被过度解读 | 高 | 结论不可信 | 代理 + 200 条人工置信区间 + 随机曝光反事实；§13 明确声明 |
| `W`/`δ` 敏感性导致延迟结论不稳 | 高 | E1 曲线不可复现 | 敏感性分析成必交项；超参随结果落盘 |
| dislike 稀疏、统计功效不足 | 中高 | 曲线噪声大 | 合并 skip/短停留为低权重负信号；每格重复 3 次报方差 |
| 四层耦合导致归因错误 | 中 | E2 表无意义 | 固定消融顺序 + 强制报交互项 + 统一观测窗 T |
| 把规则层秒级生效冒充 ODL | 中 | 学术不诚实 | §13 强制声明；命名上区分 `periodic_retrain` 与规则生效 |
| 全家桶化（忍不住上 Flink/Feast/Spark） | 中 | 一键复现崩掉 | 非目标清单 + NFR-01/02 + 降级矩阵；重组件只在可选 profile |
| E4 滑向聊天式推荐 | 中 | 变成又一个饱和 demo | 契约级限制：单轮、只输出 delta、不输出话术 |
| snapshot IO 拖垮单机 | 低 | P99 恶化 | 字段裁剪 + 异步落盘 + Parquet 按需列读 |
| 时间序切分被误用随机切分 | 中 | 指标虚高 | 写进 M9 编排器校验，random join 仅作"虚高多少"的对照 |

---

## 13. 诚实性边界与报告规范

**报告必须包含以下三条声明**（缺一不可）：

1. 本项目结论来自**历史日志回放 + 反事实估计的仿真**，不是线上 A/B 实验结论；
2. 「误伤率」为**代理指标**（相似度代理 + 小样本人工 + 随机曝光反事实），不是真实用户投诉率；
3. 所谓"分钟级生效"指**规则层/KV 更新**，不是模型参数分钟级在线更新（ODL）；`periodic_retrain` 是周期性增量续训。

**不许出现的表述**：

- "全球首个 / 首创 / 业界领先"；
- "线上收益提升 X%"（无真实流量）；
- "复刻 B 站 / 小红书线上系统"（只裁剪了三条设计原则）；
- 把第三方解读的排序权重、流量池阈值当作事实；
- 把工业公开口径里的具体数字（时效提升 60%、250KB/千字段、14ms→1.5ms）当作普适结论——均为原出处自述，未经独立复现，引用须保留出处。

**口径纪律**：AUC 与 GAUC 同报；用 TP99 不用均值；时间序切分；所有超参随结果落盘；每条结论指向一个可重跑实验与一个明确数据口径。

---

## 14. 交付物清单

| # | 交付物 | 来源实验 |
|---|---|---|
| 1 | 「生效刷数 vs 误伤率」权衡曲线 + `W`/`δ` 敏感性表 | E1 |
| 2 | `L_effect` 随 θ/TopK 变化图 + 下发延迟分布 | E1 |
| 3 | 7 行四层消融表（含交互项） | E2 |
| 4 | 逐字段不一致率表 / 分数漂移分布 / pit-vs-random 指标差 | E3 |
| 5 | E4 演示（若做）：指令→delta→生效→回放 | E4 |
| 6 | `make reproduce` 一键复算脚本与 `runs/` 完整参数快照 | 全部 |
| 7 | README：一键启动、结论速览、三条诚实性声明 | 全部 |

---

## 附录 A 来源清单与可信度

| 类别 | 来源 | 级别 |
|---|---|---|
| 工业架构 | B 站技术《B站推荐模型数据流的一致性架构》（snapshot dump、Flink latency join Label Join、事件+时间双驱动、fealib 算子化） | A |
| 工业架构 | 小红书技术大会分享二次整理（秒级回流、5 分钟同类目 context、ODL 分钟级、base+增量、worker-ps） | B |
| 数据集 | KuaiRand 论文/数据集页（随机曝光干预、12 种反馈含 dislike、1K/27K/Pure，Zenodo 带 md5） | A |
| 数据集 | Qilin（SIGIR 2025 相关，MIT，推荐集 83,437/11,115）、MIND、Amazon Reviews '23、MovieLens、天池新闻 | A |
| 特征一致性 | Feast 文档 point-in-time joins（`filter_by_created_timestamp`、并非所有 offline store 支持） | A |
| 指标口径 | RecBole、Microsoft Recommenders、Torch-RecHub 的 GAUC/评测协议说明、FuxiCTR | A |
| 负反馈骨架 | 腾讯云开发者社区《推荐系统中的负反馈》（blacklist + 相似 TopK 降权伪代码） | B |
| 响应性研究 | 关于"下一步推荐与 dislike 物品相似度"的推荐系统响应性工作 | A/B |
| 生态盘点 | RecBole / Recommenders / fun-rec / Torch-RecHub / MiniOneRec / NoteLLM / CRSLab / RecGym 等仓库 README 与官方文档 | A |
| 生成式推荐算力 | MiniOneRec 相关报道（4–8 卡 A100）、仓库自述的约束解码/SID 对齐问题 | A/B |

> 级别 C（自媒体算法拆解、排序权重推测、流量池阈值）**未进入本设计文档的任何结论**。

## 附录 B 参数默认值速查

见 §5.5 参数注册表；默认值落在 `config/params.yaml`，任何运行以 `runs/<exp_id>/params.json` 为准。

## 附录 C 复算命令速查

```bash
docker compose up                          # core 档
make reproduce                             # E0~E3 全部图表与表格
python experiments/run.py E1                # 单跑生效延迟网格
python metrics/recompute.py E1              # 单复算 E1 指标
docker compose --profile streaming up      # 加事件总线跑 E2
docker compose --profile llm up            # 加指令层跑 E4
python verify/consistency_check.py          # 一致性三张表
python verify/leakage_probe.py             # 时间扰动穿越检测
```


---

## 附录 D 前端风格约束（Developer minimal）

本项目的 Web 端不是产品官网，是一块仪表盘。风格在开工前定死，后续不得漂移。

- **骨架**：单列或双列等宽网格，表格优先。先给数字和状态，再给图。
- **字体**：等宽字体栈 `ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`，正文 13px，标题 14px 加粗，不使用展示型大标题。
- **颜色**：纸白底 `#fafafa`，正文 `#1a1a1a`，边界 `#d8d8d8`，单一强调色 `#0b5cad`，警示 `#a12a1f`。不使用渐变、不使用彩色大面积填充。
- **边角**：`border-radius: 0`。禁止阴影、禁止悬浮卡片、禁止胶囊按钮。
- **分隔**：1px 实线，靠留白和线分区，不用卡片分区。
- **交互**：原生按钮（1px 边框，直角），`:hover` 只改背景色。不使用动画、不使用骨架屏、不使用 toast。
- **文本**：全英文。不用营销句式，不写形容词，用「名词 + 数值 + 单位」。
- **图表**：Matplotlib 静态 PNG，白底、无网格、无图例框，坐标轴细线，配色取上面灰度 + 强调色。
- **禁止**：hero 区、logo 墙、渐变大字、圆角卡片、emoji 图标、AI 生成插画、"Get started" 按钮。

---

## 附录 E 实现口径与偏离说明

以下偏离均为可测性让步，写在这里而不是藏在代码里。

1. **CDR_content 公式**：§8.3 原文要求「相似度低于阈值」的被压制物品，但扩散集合本身按 θ 过滤，该条件恒为空集。实现改为「被扩散压制、且用户从未对其表达负反馈」的比例，并额外输出被压制物品与种子的相似度分布，读者可自行按任意阈值重算。
2. **回放的候选池**：为保证标签有效，回放时每刷的候选池固定为日志中该刷的真实候选池，系统只负责池内排序与重排；召回层质量在 E0 单独用全库召回的 Recall@K 诊断，不混入控制面结论。
3. **L_effect 的删失**：目标集合在观测窗内未再进入候选池时，延迟不可测，记为删失（censored）并单独报删失率，不用删失样本填充均值。
4. **延迟口径**：P99 为进程内实测（召回、精排、重排、控制面写入各自计时），不含网络与序列化；控制面下发延迟从事件 ingest 到下一次请求可见为止。
5. **E4 默认解析器**：无 GPU 时默认规则解析器，Qwen 路径只在 `llm` profile 下启用；解析准确率对照 `llm/eval_set.jsonl` 的人工标注计算，不用模型自评。
6. **E5 重训审计**：`retrain_label_mode` 与 `retrain_holdout_fraction` 是审计旋钮，默认分别为 `real` / `1.0`，不改变 E0-E4 的回放；审计中的前向 holdout 只 scoring、不再训练，标签打乱只作用于送入 LightGBM 的标签，时间切分与特征不变。
7. **E1 θ 几何审计**：默认合成数据的类簇过紧，θ 在 TopK=50 上不绑定；`synthetic_hard` 仅把类中心拉近、噪声收紧，使 θ 扫描可区分，headline 曲线仍用默认 `synthetic`。
8. **E0 排序校准**：真实数据集存在时，每个校准集跑 control-off / rule-on 两格并报 GAUC 差；缺失则记录 skipped，不外推为真实线上结论。
