# 站点图片

[排队程度与收益](science-queue-feedback.png)、[首步和后九步](science-author-pool-audit.png)与[实际跨角色用卡](science-resident-wait-audit.png)使用[绘图脚本](../../env-worker-deep-dive/env-service-verification/results/ready16-20261214/plot.py)。在带 Pillow 和 DroidSansFallback 字体的项目环境中执行该脚本。

- `science-common-results.png/.svg`：同一冻结底座四组全程时间，以第一步训练完成的共同回调分段。图源 `../../env-worker-deep-dive/env-service-verification/scripts/plot_science_common_results.py`，输入为 r5 的 `common-comparison.json`。

- `science-common-backend.png/.svg`、`science-common-handoff.png/.svg`：共同训练底座、八卡分区和临时借卡的状态保存。图源 `../../env-worker-deep-dive/env-service-verification/scripts/plot_science_common_backend.py`。

[上级导航](../README.md) · [总导航](../../README.md)

本目录保存站点架构图与各专题的彩色解释图。PNG便于直接阅读，SVG便于放大，子目录README提供对应正文、图注来源和复现脚本。

<!-- figure:raster-vector-source -->
这张图沿同一个场景解释：PNG、SVG 与绘图脚本分别解决显示、编辑还是复现的问题？

[![配图资源：PNG负责直接看，SVG和脚本负责放大与维护（1/2）](document-figures/raster-vector-source-screen.png)](document-figures/raster-vector-source.png)

[![配图资源：PNG负责直接看，SVG和脚本负责放大与维护（2/2）](document-figures/raster-vector-source-screen-02.png)](document-figures/raster-vector-source.png)

同一幅解释图既要在 Markdown 里直接显示，也要能修改和追溯数字来源。 显示文件不是全部来源。保留源脚本与原始证据，才能避免下一轮只剩无法核对的截图。 SVG 内嵌原始栅格面板时，该面板不会自动变成矢量。本轮证据图明确保留这一来源。 [查看矢量图](document-figures/raster-vector-source.svg)。
<!-- /figure:raster-vector-source -->

## 文件与子目录

- [借卡完成前原池已接走等待者](science-borrow-use-window.png)解释真实 Science 四并发首次借卡的两条时间线。可编辑源为 [SVG](science-borrow-use-window.svg)，原始输入为 [借卡使用审计](../../env-worker-deep-dive/env-service-verification/results/science-borrow-use-audit-20261209-r1/audit.json)。使用[渲染脚本](../../env-worker-deep-dive/env-service-verification/scripts/render_borrow_use_window.py)并显式传入中文字体，调用方式见[脚本导航](../../env-worker-deep-dive/env-service-verification/scripts/README.md)。正文见[研究主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#老方案十步复跑与有界并发校准)。

- `env-code-*.png/.svg` 配合 [Env 源码导读](../../env-worker-deep-dive/knowledge/01-架构与执行/07-源码导读_从会话到GPU归还.md)，画出调用关系、两种资源寿命、显存准入、物理归还和推理卡角色转换。在有 Matplotlib 与中文字体的项目环境中，从仓库根目录运行 `python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_env_code_guide.py` 生成。 [绘图源码](../../env-worker-deep-dive/env-service-verification/scripts/plot_env_code_guide.py)

- [分布式检查点状态布局](distributed-checkpoint-layout.png)：两卡保存、四卡恢复同一份 Adam 状态的教学图，保留 [SVG](distributed-checkpoint-layout.svg)，生成脚本为 [plot_distributed_checkpoint.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_distributed_checkpoint.py)。

- [容器池容量图](environment-pool-capacity.png)：同一 unit 中预热数量、宿主会话上限与 GPU 命令并发的教学布局，PNG 为 800×560 像素。[图源与运行方式](../../env-worker-deep-dive/env-service-verification/scripts/README.md#有界容器池的验证与图解)。

`rlinf-backend-path-breakdown.png/.svg` 展示已完成十步对照的逐轨迹时间分账，数据与生成脚本见[RLinf 工具后端审计](../../env-worker-deep-dive/env-service-verification/scripts/README.md#rlinf-作为第四组的-science-训练对照)，解释见[研究主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#把-rlinf-工具后端加入-science-训练)。

[视觉十步末尾轨迹时间线](author-vision-step-tail.png) 展示第2步最后交付的COCO轨迹怎样等待容器、开始执行和推动整步结束。[可编辑 SVG](author-vision-step-tail.svg) · [生成方法](../../env-worker-deep-dive/env-service-verification/scripts/README.md#两步论文基线的离线阶段分析)。

[四任务十步末尾轨迹时间线](author-heterogeneous-step-tail.png) 展示第2步最后交付的MNLI轨迹、两条工具命令各自的排队和DynaRL训练扩卡时刻。[可编辑 SVG](author-heterogeneous-step-tail.svg) · [生成方法](../../env-worker-deep-dive/env-service-verification/scripts/README.md#两步论文基线的离线阶段分析)。

- [历史峰值借卡回放](history-peak-policy-replay.png)对比原规则、请求历史及请求数适配的收齐时间和命令排队。生成入口为 `plot_external_partition_policies.py --history-peak`，完整条件见[研究正文](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#外部baseline怎样做才算公平)。

- [第三张推理卡借还时间线](three-role-gpu-loan.png)配合三方借卡教学算例。修改 SVG 后，在装有 librsvg 和 Droid Sans 中文字体的环境运行 `rsvg-convert -o three-role-gpu-loan.png three-role-gpu-loan.svg`。 [可编辑 SVG](three-role-gpu-loan.svg) · [算例与适用条件](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#训推环境之间怎样分配可借-gpu)

- [论文原图与调度教学图集](literature-reviews/README.md)：作者原图、中文读图正文、来源清单与教学示意
- [全文档彩图：布局、时间线、曲线与阅读地图](document-figures/README.md)
- [RLinf 与 PSRL 的 GPU 工具耗时图](rlinf-science-gpu.png)分解工具初始化、整批命令和关闭时间。 [图的生成入口](../../env-worker-deep-dive/env-service-verification/scripts/README.md#rlinf-与-psrl-的实机工具对照)
- [Science 两步四组训练耗时图](rlinf-vision-four-arm-short.png)覆盖 RLinf 工具池、两条静态基线和 PSRL 完整方案。 [原始对照与绘图入口](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#把-rlinf-工具后端加入-science-训练)
- [Science 首条 GPU 命令等待图](rlinf-vision-first-command.png)分解十步对照中从模型首次回复到 GPU 放行的时间。 [原始对照与绘图入口](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#把-rlinf-工具后端加入-science-训练)
- [NIXL六图：权重位置、登记、完成与共卡等待](nixl/README.md)，含PNG、SVG、绘图脚本及可分享的六页PDF
- [PSRL_arch.svg](document-figures/explained-PSRL_arch-4d2b637.svg)
- [PSRL_character.png](PSRL_character.png)
- [PSRL_logo.png](PSRL_logo.png)
- [PSRL_logo_merge.png](PSRL_logo_merge.png)
- Ray 与 Science 轨迹的分工图为 800×554，根据项目调用关系绘制。修改 SVG 后，在安装 librsvg 命令行工具和 Droid Sans Fallback 中文字体的环境中，从本目录运行 `rsvg-convert -o psrl-ray-science-roles.png psrl-ray-science-roles.svg` 更新显示图。[PNG](psrl-ray-science-roles.png) · [可编辑 SVG](psrl-ray-science-roles.svg) · [对应正文](../../psrl/psrl-run-guide/01-PSRL运行_准备启动与监控.md#ray-角色与-rollout-流程)。
- [install_ffmpeg.sh](install_ffmpeg.sh)
- [overview.svg](document-figures/explained-overview-c46ca98.svg)
- [ps.svg](document-figures/explained-ps-d3858c3.svg)
- [rollout_techniques.svg](document-figures/explained-rollout_techniques-cf838b0.svg)
- [staleness_compatibility.svg](document-figures/explained-staleness_compatibility-ab32e0e.svg)
- [staleness_control.mp4](staleness_control.mp4)

- [RLinf Channel 与 ToolWorker](rlinf-channel-toolworker.png)和[五组对照边界](rlinf-aligned-bench-boundary.png)按固定作者源码和本地实验协议自绘，保留同名 SVG。生成脚本为 [plot_rlinf_integration.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_rlinf_integration.py)，对应[框架讲解](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#rlinf-的框架流程与本轮接入边界)。

- `science-native-dynamic.png/.svg`：Science 多轮轨迹状态与 RLinf 原生调度对照分区，生成脚本见 [plot_science_native_dynamic.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_science_native_dynamic.py)。

- `science-reward-contract.png/.svg` 与 `science-runtime-and-scaling.png/.svg`：奖励张量与工具反馈掩码、Ray 生命周期归属及 FP16 缩放教学图，见 [图源](../../env-worker-deep-dive/env-service-verification/scripts/plot_science_integration_failures.py) 和[故障复盘](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#science-接入故障复盘接口进程归属与训练数值)。

- `science-warm-overlap.png/.svg`：模型准备与 CPU 容器预热的同起点教学时间线，由 [plot_science_warm_overlap.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_science_warm_overlap.py) 生成，假设数字与当前实现状态在图内说明。

- `science-cpu-gpu-pipeline.png/.svg`：两条命令、一个 GPU 名额的准备重叠教学图，由 [plot_science_cpu_gpu_pipeline.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_science_cpu_gpu_pipeline.py) 生成，明确 CPU 准备、GPU 许可与等待期间的主存状态。

- `science-version-fence.png/.svg`：第 4 版权重交接时旧快照重开入口的竞态与关闭版本标记修复，图源 [plot_science_version_fence.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_science_version_fence.py)，实机日志与 CPU 回归在研究全景的三项优化章节。

- `science-preparation-batch.png/.svg`：十六份 CPU 准备的总工作量与八／十六并发上限，来自 `plot_science_preparation_batch.py`；说明 CPU 小实验与策略训练批次的区别。
- `science-cpu-attribution.png/.svg`：真实容器 CPU 配额干预与共享／本地 PyTorch 包文件对照；由 `analyze_science_cpu_attribution.py` 读取三项有界诊断生成，实际零 GPU 命令，历史整组训练归因单列。
- `rollout-feedback-decision.png/.svg`：同一子批评分和回复在不同借还决策下的时间线，展示更快和更慢两个场景。由 `replay_rollout_feedback.py` 从两步策略验收日志生成。
- `science-preparation-limits.png/.svg`：四条命令、相同准备／GPU 耗时与两份许可，比较整体准入与分阶段有界准备的时间线；来自 `plot_science_preparation_limits.py`，为教学设计示意。
- `science-capacity-repeats.png/.svg`、`science-capacity-tail.png/.svg`：八轨迹／十六命令的 2／4／8 三轮重复曲线，以及累计持卡和最长轨迹的事后下界。由 `analyze_science_capacity_repeats.py` 从已完成原始命令生成；各档容器相同，零策略训练步。
- `science-diversity-results.png/.svg`：两类任务、2／10 步四组的完成总时间，按本场景 RLinf 归一化，保留实际秒数。由 `plot_science_diversity_results.py` 读取四份完成审计生成。
- `science-diversity-protocol.png/.svg`：共同八卡预算、RLinf 原生动态训推与 Science 工具适配范围、两类多样任务场景。由 `plot_science_diversity_protocol.py` 生成，图示为实验协议。
- `science-capacity-model.png/.svg`、`science-capacity-pipeline.png/.svg`：单卡八命令批次的经验模型与两步整机验证。使用 `analyze_science_capacity.py <science-capacity-short-20261207-r2目录>` 读取原始点生成，曲线为已测范围的描述模型，整机图明确启动加首步、第二步与清理。
- `science-todo-results.png/.svg`：Science 三个 TODO 同轮两步对照，区分整组时间、命令 GPU 持卡与 PyTorch 导入。源数据 `science-common-todo-20261207-r1/todo-comparison.json`，生成脚本 `plot_science_todo_results.py`。

- `science-migration-result.png/.svg`：双副本长生成与 CIFAR 工具的真实对照；数据 `science-migration-20261207-r2/comparison.json`，脚本 `plot_science_migration_result.py`。

`native-dynarl-boundary.png`／`.svg` 解释原生模型分卡和跨轨迹容器复用的独立边界，属于教学示意。由 [plot_native_dynarl_boundary.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_native_dynarl_boundary.py) 生成，主文档为[原生 DynaRL 接入口径](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。已按 800 像素显示宽度检查文字与资源布局。

`paper-baseline-acceptance.png`／`.svg`：上半图为五卡工具瓶颈的教学分配，下半图为 DynaRL Algorithm 2 在单卡 vLLM 中的真实等待队列与缓存命中。生成脚本 [plot_paper_baseline_acceptance.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_paper_baseline_acceptance.py)，数据与实现边界见[论文基线主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

`paper-native-tool-migration.png`／`.svg`：原生工具跨卡实测的设备和状态布局，固定两个容器槽位，GPU 4 训练后在 GPU 5 评分，共享 checkpoint 哈希一致。由 [plot_paper_baseline_acceptance.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_paper_baseline_acceptance.py) 生成；证据与联合接线边界见[论文基线主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

`paper-placement-integration-gap.png`／`.svg`：用八卡分区说明“生成释放 GPU 1 给工具”必须同步更新训练与工具归属；红框是未完整接线的风险示例，非实测故障。由 [plot_paper_baseline_acceptance.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_paper_baseline_acceptance.py) 生成，配套[完整调度接入解释](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

- `rollout-resource-ownership.png/.svg`：八卡布局示意，展示环境转生成、RLinf均分及六生成上界下的训练召回。图中上界为可执行候选，尚非策略实测。调用 `plot_paper_baseline_acceptance.rollout_ownership()` 生成。
- `rollout-shared-host-admission.png/.svg`：用同一个容器A的CPU核心、主存及下一条GPU命令说明全共享池宿主准入修复。调用 `plot_paper_baseline_acceptance.shared_host_admission()` 生成。两图的状态和证据见[资源策略接入主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

- `rollout-local-rendezvous.png/.svg`：用副本A查询端口、竞争者占用、A监听失败的时间线，以及两个独立CPU进程组的文件会合解释初始化修复。调用 `plot_paper_baseline_acceptance.local_rendezvous()` 生成；故障和26项回归见[论文调度接入主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

- `rollout-preparation-host.png/.svg`：准备机本地作者仓库、GPU执行机本地依赖和共享快照的关系，解释已完成校准之后的CPU准备故障。调用 `plot_paper_baseline_acceptance.preparation_host()` 生成，原理与回归见[论文调度接入主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

- `rollout-policy-short-results.png/.svg`：修复后两步五组真实总时间和执行阶段分解。调用 `plot_paper_baseline_acceptance.rollout_comparison_results(receipt)`，输入本轮 `policy_acceptance-2/resource-acceptance.json`。条件、来源与贡献边界见[研究主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

- `rollout-short-overlap.png/.svg`、`rollout-short-command-stages.png/.svg`：两步DynaRL与完整方案的重叠时间线，以及五组逐命令准备／计算分解。输入为同轮五组原始结果，生成方式见[离线脚本说明](../../env-worker-deep-dive/env-service-verification/scripts/README.md#两步论文基线的离线阶段分析)。每方法一次，绿色召回后窗口包含等输入，逐命令均值不与整作业时间相加。

- `science-preparation-slot-cost.png/.svg`：历史同轮准备前移的执行槽占用分账，解释持卡缩短却整组退化的证据。生成方式见[负收益离线分析](../../env-worker-deep-dive/env-service-verification/scripts/README.md#准备前移负收益的离线复查)。蓝段在分阶段路径中包含激活等待，红段是尚未逐调用细分的余量。

- `rollout-monitor-lifecycle.png/svg`：实验控制器最终屏障与状态查询关闭顺序。生成：`python docs/env-worker-deep-dive/env-service-verification/scripts/plot_rollout_monitor_lifecycle.py`；图为机制示意，无实测时间比例。

- `experiment-batch-contract.png/svg`：题组消息包与奖励进程接收额度。生成脚本为 `docs/env-worker-deep-dive/env-service-verification/scripts/plot_experiment_batch_contract.py`，使用 `--output docs/_static/img`。旧配置有真实失败证据，新配置的CPU验证与真实链路验收分别报告。

`rollout-execution-evidence.png` / `.svg` 用教学时间线解释调卡请求的执行留痕与吞吐过滤。生成脚本为[plot_rollout_execution_evidence.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_rollout_execution_evidence.py)，仓库根目录运行该脚本并指定 `--output docs/_static/img`。图内时间为教学假设，实际证据见研究主文档。

- `science-token-contract.png/.svg`：当前模型151936输出行与151665实际token的关系，展示多轮上下文越界及合法集合屏蔽。生成：`python docs/env-worker-deep-dive/env-service-verification/scripts/plot_science_token_contract.py --output docs/_static/img`。分数为CPU回归构造，详细证据见[异质验证故障解释](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#异质任务怎样检验分卡策略)。

- `science-request-guards.png/.svg` 与 `science-request-guards-repair.png/.svg`：分别说明旧冻结版调用方超时/abort失败缺口，以及主目录补齐取消传播、共用收尾、失败隔离后的状态。图内时间线为顺序示意，未新增GPU实测。生成脚本为[plot_science_request_guards.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_science_request_guards.py)，指定 `--output docs/_static/img`。

- `rollout-heterogeneous-complete.png/.svg`：r7异质任务的两步、十步五方法完整结果，来源为对应study的两份验收JSON。`rollout-observer-isolation.png/.svg`：观察读取失败与任务控制分开的教学示意。均由[plot_rollout_heterogeneous_results.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_rollout_heterogeneous_results.py)通过 `--study <study目录> --output docs/_static/img` 生成，已按800像素显示宽度查看。

- [RLinf分卡与Command粒度](rlinf-command-allocation.png)：r7本地适配的八卡布局及四条命令教学时间线。[SVG](rlinf-command-allocation.svg) · [生成脚本](../../env-worker-deep-dive/env-service-verification/scripts/plot_rlinf_allocation_explanation.py)。

`author-gpu-backend-boundary.png`／SVG展示共同后端下RLinf时间复用与DynaRL迁移扩容的动作边界，宽度不表示实测时间。由[plot_author_gpu_boundary.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_author_gpu_boundary.py)用项目Python生成。正文见[作者基线接入](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#作者开源基线与本地重建的边界)。

工具迁移与Episode池化解释图：`science-portable-tools.png/.svg`，由`../../env-worker-deep-dive/env-service-verification/scripts/plot_science_portable_tools.py`生成。上段为20秒命令的教学算例，下段说明容器与GPU生命周期，均不作为实测性能。
