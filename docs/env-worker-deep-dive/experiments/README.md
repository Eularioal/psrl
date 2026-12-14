# Env 实验与验证入口

[高压排队与共享决策](../milestones/05-调度研究_研究全景与证据详解.md#pressure-feedback)以自研 Command 为消融参照，RLinf 和 DynaRL 为外部基线。[五方对照和历史慢例](../milestones/05-调度研究_研究全景与证据详解.md#ready16)中，混合与语言十步 Env 比同池 Command 少用 2.33% 和 6.03%，混合两步多用 4.06%。Science 对照新增可选 `ready16`，所有组共用 BERT 预导入，完整组先用已就绪容器。

DynaRL Algorithm 1 与完整方案的两步、十步 GPU 对照已完成，结果与初始化拆分见[同后端策略比较](../milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。结果图由本轮 [summarize.py](../env-service-verification/results/vision-dynarl-policy-20261208/summarize.py) 从八组原始 JSON 生成，同时保留 PNG 与 SVG。

> **核心结论**：想了解结论，先读[实验结论简报](01-实验总览_调度收益与证据范围.md)；想选GPU研究题，读[任务与实验导览](gpu-benchmarks/README.md)。每份报告注明版本、工作量和计时范围，历史故障与原始证据在专门目录保留。

## 当前统一基线与完整训练

新增可选历史峰值借卡策略的CPU回放见[数据](history-peak-policy-replay.json)和[规则及证据范围](../milestones/05-调度研究_研究全景与证据详解.md#外部baseline怎样做才算公平)。独立RLinf工具路径的容器准备与请求到达对齐已修改，GPU验证待完成。

当前主基线为 Episode 静态池，固定加入 Command 静态消融，完整方案为 Command 借还＋推理余量共享＋整卡借用。实验按五个模块阅读：[跨任务、分卡、消融、初始化与压力](12-研究报告_PSRL环境GPU调度的设计与评估.md#5-实验结果按目的与批次组织)。每个模块说明目的、批次、完成状态及相对两个静态池的总时间收益。当前进度见[实时状态与协议](13-扩展对照_八卡单批次与多负载回放.md#十二月补测最新代码与十分钟观察)，论文待补证据与外部基线见[研究报告第六、七节](12-研究报告_PSRL环境GPU调度的设计与评估.md#64-论文证据是否充分)。

| 查什么 | 阅读入口 |
|---|---|
| 对外分享系统设计、优化后主结果与提速案例 | [论文式 PDF](psrl-env-gpu-scheduling-paper.pdf) · [Science 七轮五方法对照](14-论文稿_面向GPU工具的智能体强化学习调度.md#55-science-五方法对照) · [其他训练对照表](14-论文稿_面向GPU工具的智能体强化学习调度.md#附录-b-完整训练对照表) |
| 核对优化前数据、消融和失败记录 | [历史证据 PDF](psrl-env-gpu-scheduling-report.pdf) · [历史源稿](12-研究报告_PSRL环境GPU调度的设计与评估.md) |
| 当前设计为什么提供这些动作 | [架构能力对照](../knowledge/01-架构与执行/01-Env架构_现状与完整执行流程.md#先看结论现有能力与主基线) |
| 共享、静态并发和整卡借用的效果 | [当前训练结果表](01-实验总览_调度收益与证据范围.md#当前训练实验有哪些结果) |
| 历史慢启动是否已追平 | [六配置18组完成表：五组接近，普通AIME仍多45秒](13-扩展对照_八卡单批次与多负载回放.md#按历史慢例逐配置回放与下一步精简范围) |
| 每轮做了什么，条件和失败是什么 | [九轮实验总览](09-资源分区_静态卡池与推理余量共享.md#实验总览每一轮验证了什么) |
| Episode完整补测及旧超时尝试 | [后排等待与轨迹超时](09-资源分区_静态卡池与推理余量共享.md#实验九补测统一的episode静态基线) |
| 借卡决策遗漏与模型退场重叠 | [导入预检排障与配对](09-资源分区_静态卡池与推理余量共享.md#交接重叠配对验证) |
| 容器查询超时、直接 API 修复与实机 trace | [工程审查中的机制与验证](../knowledge/01-架构与执行/06-工程审查_待修复问题与优先级.md#容器查询修复与-trace-能回答的问题)；图 `container-lookup-trace.png`／SVG 由[绘图脚本](../env-service-verification/scripts/draw_container_lookup.py)生成 |
| Command、episode、auto 如何比较 | [模式与预测器现状](01-实验总览_调度收益与证据范围.md#持卡模式与预测器验证到了哪里)及[详细模式实验](08-模式选择_Command与Episode及等待预测.md) |

<details>
<summary>查看完整实验目录地图</summary>

<!-- figure:map-df457d24c5 -->
先按当前问题选择阅读入口，再在下方目录点击对应文档。

[![Env 实验与验证入口：阅读地图（1/2）](../../_static/img/document-figures/map-df457d24c5-screen.png)](../../_static/img/document-figures/map-df457d24c5.png)

[![Env 实验与验证入口：阅读地图（2/2）](../../_static/img/document-figures/map-df457d24c5-screen-02.png)](../../_static/img/document-figures/map-df457d24c5.png)

每张彩色书页列出对应入口中的实际章节，帮助按问题定位阅读内容。编号只用于图中定位，不要求顺序通读。 [查看矢量图](../../_static/img/document-figures/map-df457d24c5.svg)。
<!-- /figure:map-df457d24c5 -->

</details>

## 目录

- [当前统一基线与完整训练](#当前统一基线与完整训练)
- [历史固定基线性能对照](#历史固定基线性能对照)
- [功能验收与当前机制](#功能验收与当前机制)
- [研究探索](#研究探索)
- [历史与审计](#历史与审计)

## 历史固定基线性能对照

下表保留各报告原有基线。后续调度实验统一采用“静态环境池＋episode 持卡＋满池排队”，使用与改进组共同冻结的实现。历史 command 对照不改名，完整定义及已完成实验见[分区实验梳理](09-资源分区_静态卡池与推理余量共享.md#统一基线与读表方法)。

| 报告 | 有效结论与边界 |
|---|---|
| [Science 修复后三步训练](03-Science训练_三步对照与显存压力.md) | 人工高压力下减少显存不足重试，完成相同三步目标，完整时间少27.59% |
| [常驻模型整卡压力](gpu-benchmarks/06-显存压力_提前排队与失败重试.md) | 真实 Mistral 服务、相同 7 项任务 14 请求，完整时间少 10.6%，没有 PSRL 策略训练 |
| [低负载同期配对](02-基线对照_低负载EnvRouter修复验证.md) | 修复后两对总时间相差约 1.49%，未证明稳定提速，替代最早高开销参考 |

## 功能验收与当前机制

本目录还保存[Docker 基础与查询修复](../knowledge/01-架构与执行/03-容器后端_EnvWorker与Harbor统一实现.md#0-docker-基础一次会话怎样找到并使用容器)的九张教学图：`docker-objects-explained`、`docker-lookup-paths-explained`、`docker-state-lifetimes-explained`、`docker-web-roles`、`docker-web-network`、`docker-build-volume`、`docker-readiness-timeline`、`docker-network-admission`、`docker-subnet-capacity`（PNG与SVG）。它们是机制图解，由已有的[生成方法](../env-service-verification/scripts/README.md)与绘图脚本一起维护。

| 报告 | 验收范围 |
|---|---|
| [GPU任务验收证据](gpu-benchmarks/01-任务验收_结果与证据导航.md) | 按问题定位固定运行；[任务路线图](../milestones/02-Science现状_任务覆盖与接入路线.md)维护当前完整数量与缺口 |
| [MPS 修复后配对](04-MPS训练_并行执行与控制修复对照.md) | 真实计算并发与控制修复，两组都开 Router，为变量对照而非固定 OFF/ON |
| [原生后端 lifecycle 修复](05-容器后端_原生实现修复与Science验证.md) | 当时 CPU LAPS oracle 接线的有限对照，原生 GPU 进度见对应文档 |
| [Worker 重试与监督](../knowledge/01-架构与执行/05-EnvRouter_配置恢复与Worker重试.md#7-可运行验证与-results) | Ray worker 死亡、错误传播和所属容器回收 |
| [进程归属部署条件](10-进程归属_Procfs挂载障碍与处理.md) | procfs 条件与可选 eBPF 归属，适用范围随部署而定 |
| [AIRS GPU 接入](../knowledge/03-任务接入/03-AIRSBench_接入流程与有界验收.md)、[接入审计](../airs-bench-audit/01-AIRS审计_修复状态与验证范围.md)与[APPS 隔离](../airs-bench-audit/02-APPS判题_代码隔离与验证边界.md) | 19 个非 Kaggle 任务的有界 GPU 与代表闭环证据、当前 CPU 回归及剩余缺口，历史回放保留原条件 |

## 研究探索

- [自然协议持卡补测](08-模式选择_Command与Episode及等待预测.md#自然协议补测怎样安排)：PostTrain紧接训练评分、InferenceBench完整服务寿命，Episode／Command／Auto正反序各一轮。按用户要求暂停，等待两组baseline对比结束，尚无新GPU结果。解释图`episode-candidate-protocols.png`／SVG由[绘图源](../env-service-verification/results/episode-candidates-20261204/draw-protocol.py)生成。
- [Auto实际接线与bench改进](08-模式选择_Command与Episode及等待预测.md#完整方案能否自动识别episode任务)：11项CPU回归和当前决策函数核验。教学图`reservation-cost-boundary.png`／SVG由[绘图脚本](../env-service-verification/results/reservation-boundary-audit-20261204/draw.py)生成，使用报告Python环境，不启动训练。

- [12月4日最新完整回放](13-扩展对照_八卡单批次与多负载回放.md#最新工程版本的完整训练回放启动优化能否转化为总时间收益)：18组完成，新增`current-training-replays-20261204.png`／SVG与JSON由[绘图和核验脚本](../env-service-verification/results/morning-replay-status-20261204/report-current-replays.py)生成。使用报告Python环境执行，只读取原结果。

- [12月4日新增队列](13-扩展对照_八卡单批次与多负载回放.md#十二月四日追加高压力与八份预约回放)：高压力六组已完成，八份预约因训练侧CUDA异常待补。上午准备八份预约一次补测和高显存AIME，启动前观察一小时。
- [已接入bench的持卡边界](08-模式选择_Command与Episode及等待预测.md#已接入任务里哪些更适合episode)：区分长命令、独立命令、跨命令常驻服务及计时评分限制。解释图`benchmark-gpu-lifetime-boundaries.png`／SVG由[留档脚本](../env-service-verification/results/additional-studies-20261204/draw-benchmark-lifetime.py)生成，使用报告Python环境执行，不启动训练。
- [外部baseline源码核验与优先级](../milestones/05-调度研究_研究全景与证据详解.md#外部baseline怎样做才算公平)：RLinf固定作者版本的7项CPU策略案例及适配边界。当前是共同Env上的规则替换，尚无完整原系统GPU比较；新增30／20／10／6秒的16组CPU敏感性检查，10秒未缩短这两批收齐时间。随后完成独立计时真实先导：CIFAR两步完整用时多2.65%，COCO两组休眠失败；默认不开启独立计时，38项CPU回归通过。

- [八卡单批次与多负载回放](13-扩展对照_八卡单批次与多负载回放.md)汇总八卡十步、高显存 AIME 与视觉混合的 Episode 静态、Command 静态和动态方案对照，以及单组补跑状态。正式协议采用 2 步短档和 10 步长档，并包含[七页初始化图解PDF](psrl-startup-visual-guide.pdf)及[初始化分段与控制连接准备](13-扩展对照_八卡单批次与多负载回放.md#初始化为什么更久与怎样缩短)。
- [PSRL 环境 GPU 调度研究报告](12-研究报告_PSRL环境GPU调度的设计与评估.md)按五个实验模块组织证据，分别列出完整方案相对两个静态池的收益、退化及未完成清单。[图 5 所在章节](12-研究报告_PSRL环境GPU调度的设计与评估.md#58-历史模块重叠交接怎样减少等待)用完成相同工作量的两组画出借卡时间线。[附录 A.1](12-研究报告_PSRL环境GPU调度的设计与评估.md#a1-首次超时与完整补跑)记录命令超时的触发位置、已写入的产物和补跑设置。
- [未知时长下的公共准入试验](../research-proposals/07-并发准入_未知命令时长与反馈调度.md#小实验协议和结果)：六类参考任务、固定旧 runner，简单池化只改善两类返回时间，整批反而更慢。
- [六类 GPU 任务的运行依赖复用](../research-proposals/08-运行准备_重复准备成本与GPU就绪调度.md)：三组固定旧 runner 配对全部完成，六类代表任务均获益，解释依赖已准备好的条件与首次复制成本。

- [静态环境池与推理余量共享](09-资源分区_静态卡池与推理余量共享.md)：按九轮实验说明实际对照、结果和结论。先读[统一基线](09-资源分区_静态卡池与推理余量共享.md#统一基线与读表方法)和[实验总览](09-资源分区_静态卡池与推理余量共享.md#实验总览每一轮验证了什么)。Episode 主基线提高期限至 1200 秒后完成相同两步，保留 720 秒历史失败。两次重叠交接均成功。提高执行期限后完整补跑结束，交接用 3.62 秒。
- [自动持有模式与借卡等待预测](08-模式选择_Command与Episode及等待预测.md)：真实 PostTrain 命令的 episode、command、auto 对照，以及 vLLM 保存归还、借用和恢复的预测验证。
- [单卡 vLLM 并发曲线](07-vLLM并发_吞吐与请求延迟曲线.md)：短、长输入下吞吐与请求延迟的关系，解释延迟阈值、等待成本，以及 Roofline 和 PD 分离的适用边界。
- [常驻 vLLM 与环境共享计算](06-训推共享_常驻vLLM与环境并行实验.md)：同一报告保存短图像任务与长生成/4B 环境模型的三策略对照，串联暂停协议、完整实测例子、输出核验和清理证据。
- [热卡等待与冷卡加载的对照实验](gpu-benchmarks/04-动态放置_热卡等待与冷卡加载对照.md)：比较直接等待、优先复制与预测选择，用实测结果解释等待和加载的取舍。
- [等待或重建的代码阅读指南](../knowledge/02-资源与调度/09-动态放置_热卡等待与冷卡重建代码.md)：研究执行链、协程并发、类型化成本、准入与清理，附 CPU 教学实验。
- [热卡等待还是冷卡重建](gpu-benchmarks/02-状态复用_等待与重新加载的前期实验.md)：前期真实 PSRL 固定步数长命令的历史探索，保留其完成数量与计时边界。
- [PostTrain 候选评分准备复用](gpu-benchmarks/05-评分复用_PostTrain准备成本与整批耗时.md)：九次真实 GPU 评分，已加载模型的请求变快，但完整短批次未胜过普通进程复用。
- [GPU 性能反馈压力实验](gpu-benchmarks/08-性能反馈_高压力调度实验.md)：144 组矩阵与 15 组持续竞争，简单保护避免严重选优错误，自适应未胜过固定两轮。

- [同机 command 池](../research-proposals/03-动态放置_会话与GPU执行分离.md#14-results真实-ray-与相同工作量对照)：同版本机制验证与安全边界。
- [真实服务准备前移](../research-proposals/02-研究场景_非计时评分的GPU任务.md#results真实-score-服务题与准备前移对照)：减少预算持有，未测得整组加速。
- [FlashInfer 批量与分段](gpu-benchmarks/07-FlashInfer_进程复用与任务合批.md)：进程复用、候选筛选与分段可行性，尚无新联合调度收益。

## 历史与审计

- [历史实验索引](history/README.md)：旧整任务保留、旧整卡锁、容量不对称配置、修复前失败与完整时间线。
- [全量文档审查](../../tools/文档维护/02-文档时效_2026年11月历史巡检.md#7-2026-11-11-实验文档全量审查与重整)：逐文件清单、替代关系与核验边界。
- [脚本与原始证据](../env-service-verification/README.md)：重跑前必须重新预检，不能沿用历史空闲状态。
- [当前设计](../knowledge/01-架构与执行/01-Env架构_现状与完整执行流程.md)：查现在的代码能力。阶段报告和实验快照不能覆盖它。

## 目录补充导航

- [历史审阅：低负载配对与GateAB设计](11-历史审阅_低负载配对与GateAB设计.md)

[视觉任务计时修复图](vision-phase-timing.png)解释准备、计算、保存的计时边界，SVG 同名保存。正文与验证边界见[工程审查](../knowledge/01-架构与执行/06-工程审查_待修复问题与优先级.md#下一轮对照前的工程优先级)，生成方法见[脚本入口](../env-service-verification/scripts/README.md)。

[期限预检图](partition-budget-preflight.png)用配置上限情景区分错误拒绝与风险预警，SVG 同名保存。实现与 14 项 CPU 验证见[工程审查](../knowledge/01-架构与执行/06-工程审查_待修复问题与优先级.md#下一轮对照前的工程优先级)，图示不代表新的训练实验。

12 月 2 日压力六项完整配对图见[图与可编辑源](december-pressure-completed.png)，数据见[证据索引](december-pressure-completed.json)，通过 `../env-service-verification/scripts/report_december_pressure.py` 生成。完整解释维护在研究报告模块 E。

RLinf 四组十步对照的[轨迹计时数据](rlinf-vision-first-command-evidence.json)和[首条 GPU 命令等待图](../../_static/img/rlinf-vision-first-command.png)记录本地工具接入的耗时差异。 [工作量与分析](../milestones/05-调度研究_研究全景与证据详解.md#把-rlinf-工具后端加入-science-训练) · [复算入口](../env-service-verification/scripts/README.md#rlinf-作为第四组的-science-训练对照)

[vLLM子进程三段启动](13-扩展对照_八卡单批次与多负载回放.md#子进程的三段启动为什么进程已经存在却还不能推理)解释进程准备、GPU模型、KV缓存与真实权重到位的区别。`initialization-engine-three-stages`、`initialization-engine-in-pipeline`、`initialization-engine-generality`三图保存PNG及SVG，生成源与原始18组复核数据在[既有启动证据目录](../env-service-verification/results/initialization-replay-v3-summary-20261203/draw-engine-explanation.py)，使用报告Python运行该脚本即可重建。
