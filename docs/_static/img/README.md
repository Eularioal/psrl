# 站点图片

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

- `env-code-*.png/.svg` 配合 [Env 源码导读](../../env-worker-deep-dive/knowledge/01-架构与执行/07-源码导读_从会话到GPU归还.md)，画出调用关系、两种资源寿命、显存准入、物理归还和推理卡角色转换。在有 Matplotlib 与中文字体的项目环境中，从仓库根目录运行 `python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_env_code_guide.py` 生成。 [绘图源码](../../env-worker-deep-dive/env-service-verification/scripts/plot_env_code_guide.py)

- [分布式检查点状态布局](distributed-checkpoint-layout.png)：两卡保存、四卡恢复同一份 Adam 状态的教学图，保留 [SVG](distributed-checkpoint-layout.svg)，生成脚本为 [plot_distributed_checkpoint.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_distributed_checkpoint.py)。

- [容器池容量图](environment-pool-capacity.png)：同一 unit 中预热数量、宿主会话上限与 GPU 命令并发的教学布局，PNG 为 800×560 像素。[图源与运行方式](../../env-worker-deep-dive/env-service-verification/scripts/README.md#有界容器池的验证与图解)。

`rlinf-backend-path-breakdown.png/.svg` 展示已完成十步对照的逐轨迹时间分账，数据与生成脚本见[RLinf 工具后端审计](../../env-worker-deep-dive/env-service-verification/scripts/README.md#rlinf-作为第四组的-science-训练对照)，解释见[研究主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#把-rlinf-工具后端加入-science-训练)。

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

`native-dynarl-boundary.png`／`.svg` 解释原生模型分卡和跨轨迹容器复用的独立边界，属于教学示意。由 [plot_native_dynarl_boundary.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_native_dynarl_boundary.py) 生成，主文档为[原生 DynaRL 接入口径](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。已按 800 像素显示宽度检查文字与资源布局。

`paper-baseline-acceptance.png`／`.svg`：上半图为五卡工具瓶颈的教学分配，下半图为 DynaRL Algorithm 2 在单卡 vLLM 中的真实等待队列与缓存命中。生成脚本 [plot_paper_baseline_acceptance.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_paper_baseline_acceptance.py)，数据与实现边界见[论文基线主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

`paper-native-tool-migration.png`／`.svg`：原生工具跨卡实测的设备和状态布局，固定两个容器槽位，GPU 4 训练后在 GPU 5 评分，共享 checkpoint 哈希一致。由 [plot_paper_baseline_acceptance.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_paper_baseline_acceptance.py) 生成；证据与联合接线边界见[论文基线主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

`paper-placement-integration-gap.png`／`.svg`：用八卡分区说明“生成释放 GPU 1 给工具”必须同步更新训练与工具归属；红框是未完整接线的风险示例，非实测故障。由 [plot_paper_baseline_acceptance.py](../../env-worker-deep-dive/env-service-verification/scripts/plot_paper_baseline_acceptance.py) 生成，配套[完整调度接入解释](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

- `rollout-resource-ownership.png/.svg`：八卡布局示意，展示环境转生成、RLinf均分及六生成上界下的训练召回。图中上界为可执行候选，尚非策略实测。调用 `plot_paper_baseline_acceptance.rollout_ownership()` 生成。
- `rollout-shared-host-admission.png/.svg`：用同一个容器A的CPU核心、主存及下一条GPU命令说明全共享池宿主准入修复。调用 `plot_paper_baseline_acceptance.shared_host_admission()` 生成。两图的状态和证据见[资源策略接入主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

- `rollout-local-rendezvous.png/.svg`：用副本A查询端口、竞争者占用、A监听失败的时间线，以及两个独立CPU进程组的文件会合解释初始化修复。调用 `plot_paper_baseline_acceptance.local_rendezvous()` 生成；故障和26项回归见[论文调度接入主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

- `rollout-preparation-host.png/.svg`：准备机本地作者仓库、GPU执行机本地依赖和共享快照的关系，解释已完成校准之后的CPU准备故障。调用 `plot_paper_baseline_acceptance.preparation_host()` 生成，原理与回归见[论文调度接入主文档](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。
