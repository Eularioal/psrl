# 辅助脚本

<a id="science-startup"></a>

**Science 启动开关。** [配置定义](science_tool_profiles.py)同时供 [prepare_author_gpu_comparison.py](prepare_author_gpu_comparison.py) 和 [run_author_gpu_validation.py](run_author_gpu_validation.py) 使用。校准和对照传入相同的公共参数，避免误混不同容量或容器分配方式。

| 参数 | 哪些组生效 | 作用 |
|---|---|---|
| `--tool-profile ready16` | 语言与混合任务的校准及对照 | 16 容器上限，全组预导入 BERT，外部工具按序找容量，完整组先就绪先用、按压力选卡。保留公开动态调度，关闭论文补充排序。见[结果和适用范围](../../milestones/05-调度研究_研究全景与证据详解.md#ready16) |
| 默认 classic | 全部 | 8 个容器，每环境卡并发 1，不启动常驻的 Python 导入进程 |
| `--tool-profile capacity16` | 全部 | 最多 16 个容器，独立环境卡按显存准入。静态池依次检查，作者外接工具轮转，Env 优先独立卡并比较压力 |
| `--late-bind-containers` | 全部 | 等到创建名额可用再绑定新容器。若已有容器完成重置，优先复用。保持最多同时创建两个 |
| `--env-binding default / late / first_ready` | 完整方案 | 选一个值。默认沿用公共规则，late 有启动名额再绑定，first_ready 由池启动，命令可以取先重置好的容器。见[实测](../../milestones/05-调度研究_研究全景与证据详解.md#first-ready) |
| `--env-preload-bert` | 完整方案 | [父进程](science_import_parent.py)在 CUDA 隐藏时导入 BERT 定义，子进程独立构建模型 |
| `--env-local-transformers` | 完整方案 | [节点临时副本](science_tf_local.py)依据安装清单复制，每组校验与清理，容器只读挂载 |

ready16 校准和正式组都指定相同档位，已包含共同预导入和容器策略，单独指定 `--env-preload-bert` 或 `--late-bind-containers` 会被拒绝。账本模拟压力留在实验快照。节点本地依赖仍可单独启用。独立预导入要求 capacity16 和语言或混合任务，默认关闭，限可信 Science 工具。

[共享反馈回放](replay_science_sharing.py)仅使用标准库，在本目录执行 `python replay_science_sharing.py ../results/ready16-20261214/pressure_steps.json`，比较不同等待阈值和折扣的模式切换数。[实验说明](../../milestones/05-调度研究_研究全景与证据详解.md#pressure-feedback)。

- [render_borrow_use_window.py](render_borrow_use_window.py)将借卡使用时间线的可编辑 SVG 生成为 PNG。激活有 CairoSVG 和 Pillow 的项目环境，在仓库根目录运行 `python docs/env-worker-deep-dive/env-service-verification/scripts/render_borrow_use_window.py --font <中文字体文件路径>`。字体须含中文字符，显式加载可避免 SVG 渲染器选中同名字体的西文版本而出现方框字。脚本只生成图片，证据与方案解释见[借卡使用审计正文](../../milestones/05-调度研究_研究全景与证据详解.md#老方案十步复跑与有界并发校准)。

[上级导航](../README.md) · [总导航](../../../README.md)

作者GPU策略验证使用[prepare_author_gpu_comparison.py](prepare_author_gpu_comparison.py)冻结共同后端，[author_gpu_policy.py](author_gpu_policy.py)校验作者源码并执行放置搜索，[author_cost_probe.py](author_cost_probe.py)记录作者原有计时器，[finish_author_profile.py](finish_author_profile.py)从已完成的独立校准生成计划。[observe_author_gpu_validation.py](observe_author_gpu_validation.py)独立记录各阶段轨迹／命令数及控制错误，读取失败只记录、不停止训练。[run_author_gpu_validation.py](run_author_gpu_validation.py)串联可选的一步接口验收、一步独立校准与五组正式比较，`--steps 2`为默认短档，`--steps 10`为长档，自动重试为0，支持结果目录`STOP`。如需改变环境工具训练压力，在准备校准及启动监督器时同时指定`--tool-epochs <轮数>`，默认32，范围1至1024。正式比较继承相同轮数，RLinf搜索画像也按该条件匹配。前提是已固定作者源码、隔离依赖、空闲节点、模型与任务资源。`--reuse-completed-calibration`只复用通过工作量与物理清理审计的既有校准，运行文件须匹配，离线验收器的变化单独记录。原理、能力边界和实际结果见[作者基线接入](../../milestones/05-调度研究_研究全景与证据详解.md#作者开源基线与本地重建的边界)。[science_native_generation.py](science_native_generation.py)保留原生生成的词表、上下文与版本保护。[plot_author_gpu_boundary.py](plot_author_gpu_boundary.py)生成该节资源图，只用CPU。[author_common_backend.py](author_common_backend.py)安装分离的作者／Env入口并检查共同配置；[science_tool_jobs.py](science_tool_jobs.py)保留在途工具请求和结果；[science_episode_pool.py](science_episode_pool.py)分开容器复用和Episode持卡。[plot_science_portable_tools.py](plot_science_portable_tools.py)只用CPU生成工具迁移时间线。

作者五组后台比较支持 `--workload heterogeneous --nlp-assets <数据目录> --fineweb-source <任务源码>`，校准与评估使用同一任务组合及独立样本。监督器在启动前检查校准工作负载，避免异质校准后误准备视觉评估。先在实际节点激活环境并显式设置项目 `PYTHONPATH`，再执行准备器。

已有空闲私有节点时，为独立场景分别准备对应节点的校准并直接启动监督器，保留每场景同节点五方法对照。节点变化后重新核验实际依赖、CUDA、Docker与数据并测量校准成本，无需等待另一场景结束。

长档用准备器 `--stage comparison --steps 10 --plan <已完成的独立校准计划>` 生成五组协议，默认短档仍为2步。[run_author_followups.py](run_author_followups.py) 接收含 `plan.json` 的新结果目录，等待前置短档通过，核对对应短档与长档的源码和条件，现场确认八卡与启动锁空闲后串行执行准备好的队列。计划显式列出等待、每套及总预算，自动重试为0，目录内 `STOP` 触发本次任务收尾。已有运行证据的目录会被拒绝。独立观察器可用 `--stages <队列一> <队列二> --budget-s <秒数>` 观察任意已声明阶段。[三项CPU启动保护测试](../../../../tests/env_service/test_author_followups.py)覆盖前置失败、清理与源码检查、损坏进度和STOP。[长档协议与当前状态](../../milestones/05-调度研究_研究全景与证据详解.md#统一执行基础与工具迁移解耦)。

配套正文说明研究问题、运行条件和证据边界：

- [按问题找实验报告](../../experiments/README.md)
- [查机制与 CPU 教学示例](../../knowledge/README.md)

下方列出脚本与产物。运行含 GPU、容器或训练的脚本前，按正文限定资源与时间预算。

<!-- figure:evidence-levels -->
这张图沿同一个场景解释：一次检查通过，究竟能支持多大的结论？

[![验证证据：不同实验分别回答不同问题（1/2）](../../../_static/img/document-figures/evidence-levels-screen.png)](../../../_static/img/document-figures/evidence-levels.png)

[![验证证据：不同实验分别回答不同问题（2/2）](../../../_static/img/document-figures/evidence-levels-screen-02.png)](../../../_static/img/document-figures/evidence-levels.png)

同一套调度代码可能通过 CPU 回归，但容器 CUDA、真实评分和训练仍各有条件。 验证是结论与证据的对应关系，不是每次必须爬完的一整套阶梯。 证据类别示意，不把进程存活、历史成功或测试替身写成本次完整训练。 [查看矢量图](../../../_static/img/document-figures/evidence-levels.svg)。
<!-- /figure:evidence-levels -->

## 文件与子目录

- [prepare_initialization_diagnostic.py](prepare_initialization_diagnostic.py) 准备相同零压力视觉配置的初始化诊断，冻结当前应用源码，为三策略加入相同的派发前退出补丁。准备参数为 `--output <新目录> --node <节点IP> --local-python-site <隔离依赖目录>`；不自动启动队列，并写入防止训练队列使用的 STOP。节点全部空闲、专用Docker和依赖预检通过后，在目标节点用同一环境执行 `--run-arm <策略目录>`，一次只运行该组，1200秒上限、无自动重试。通过条件是就绪标记、零训练和环境工作、物理释放均满足。配置仍为两步，实际完成零步，不能写入正式两步对照表。若准备后应用源码有变化，应重新准备新目录。机制和状态见[初始化专门调查](../../experiments/13-扩展对照_八卡单批次与多负载回放.md#零压力两步的182秒实测分账原因边界与进一步优化)。

- [analyze_initialization_diagnostic.py](analyze_initialization_diagnostic.py) 在三组初始化均正常退出、零工作量且物理清理通过后，核验共同源码并生成11段连续计时、完整组相对两个静态池的差值。传入结果根目录，`--figure <图名前缀>`可输出PNG／SVG。不同边界或未完成组不能生成完整收益比较。

- [plot_initialization_focus.py](plot_initialization_focus.py) 默认从历史 `control-runtime-matched-probe.json` 生成提前导入对照；`--manager-order` 画管理器前移教学图，`--control-rpc` 画真实Ray句柄与轻量控制接口的进程布局及局部测量。`--semantic-boundary` 画真实负载来源、控制接口和训练语义边界。当前 [probe_gpu_control_startup.py](probe_gpu_control_startup.py) 用 `--output <JSON>` 比较两种连接，不加载GPU模型。需激活项目环境、固定隔离依赖及正式bootstrap，外部加600秒总预算；旧 `--arms` 模拟探针保存在对应结果快照，不使用当前入口复现旧参数。局部测量不代表整个训练作业收益。

- [report_experiment_modules.py](report_experiment_modules.py) 将已有结果按五个研究问题生成表格与四张 PNG／SVG，不启动 GPU 任务。前提是结果目录可读，Python 环境包含 matplotlib、Markdown、WeasyPrint 和 PyMuPDF。在仓库根目录运行 `python docs/env-worker-deep-dive/env-service-verification/scripts/update_vision_report.py --force`，重建研究报告、详细账本及 PDF。三策略完成量核验来自现有发布器，历史正式表从指定 comparison.json 读取。新增图名以 `report-module-` 开头，正文见[模块化报告](../../experiments/12-研究报告_PSRL环境GPU调度的设计与评估.md#5-实验结果按目的与批次组织)。

- [audit_startup_step_order.py](audit_startup_step_order.py) 核验两步／十步四组的源码清单，读取现有启动日志并生成 `startup-step-order` PNG／SVG；不启动训练。使用项目 Python 执行，分段与适用边界见[初始化顺序审计](../../experiments/13-扩展对照_八卡单批次与多负载回放.md#为什么两步慢很多十步却没有同样的初始化差值)。

- [prepare_vision_fleet.py](prepare_vision_fleet.py) 从当前工作区冻结同版本对照。`--steps 10` 只准备缺失长档，默认仍为两步与十步。启动前核对源码审计、原始数据、同档全部策略及资源预算。准备不等于获准占用 GPU，后台队列仍执行本轮空闲观察与预检。 专用Docker首次探活超时会在60秒总预算内继续检查，并在进程命令行稳定后记录归属；超过预算仍停止，不操作其他Docker实例。

- [guarded_partition_queue.py](guarded_partition_queue.py) 为已冻结的八卡对照提供有界空闲轮询、成功组跳过和中断留证。先准备包含节点GPU UUID、等待预算、独立Docker准备与清理命令的配置，再运行 `python guarded_partition_queue.py --config <配置JSON>`。在结果根目录创建 `STOP` 文件可请求退出。运行前确认配置中的冻结协议、完成量、模型和数据，不能用此脚本替代平台GPU配额。具体机制和本轮边界见[共同修复验证](../../experiments/13-扩展对照_八卡单批次与多负载回放.md#初始化为什么更久与怎样缩短)。

- [plot_ps_host_memory.py](plot_ps_host_memory.py) 绘制当前单机PS所在位置、CPU文件缓存与权重张量、GPU显存及在线同步路径。运行`python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_ps_host_memory.py`输出`experiments/ps-host-memory.png`和SVG，不使用GPU。

- [plot_startup_walkthrough.py](plot_startup_walkthrough.py) 生成五个初始化阶段、总图和修改回顾共七张PNG／SVG，以及七页`psrl-startup-visual-guide.pdf`。在仓库根目录执行`python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_startup_walkthrough.py`，不使用GPU。正文见[初始化图解](../../experiments/13-扩展对照_八卡单批次与多负载回放.md#初始化为什么更久与怎样缩短)。

- [plot_startup_weight_terms.py](plot_startup_weight_terms.py) 绘制检查点、参数服务、训练与推理GPU之间的初始权重流向，解释广播完成与初始拉取的区别。执行`python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_startup_weight_terms.py`输出PNG与SVG，不使用GPU。

- [audit_gpu_control_startup.py](audit_gpu_control_startup.py) 读取视觉两步的历史启动事件，保存日志证据并生成初始化分段和重叠准备图。执行`python -I docs/env-worker-deep-dive/env-service-verification/scripts/audit_gpu_control_startup.py`，已有证据可离线重绘，不启动训练。
- [probe_gpu_control_startup.py](probe_gpu_control_startup.py) 在独立Ray中检验真实服务类句柄的导入成本与准备阶段的准入阻塞。需项目依赖、`CUDA_VISIBLE_DEVICES=""`、两颗CPU、零GPU、外层480秒时限及独立`--output`。其中权重准备使用30秒教学等待，不能当作真实PSRL提速。

- [verify_container_lookup.py](verify_container_lookup.py)：在本机 Docker 创建一个无 GPU 的有界容器，验证直接 API 与 Compose ID 一致、重建与停止后的身份变化，并采集自建查询的 strace。需要项目环境、已有镜像与 strace；参数、预算和结果见[查询修复](../../knowledge/01-架构与执行/06-工程审查_待修复问题与优先级.md#容器查询修复与-trace-能回答的问题)。
- [draw_container_lookup.py](draw_container_lookup.py)：从 `container-query-20261126/result.json` 绘制查询耗时与 trace 边界。在仓库根目录运行 `python docs/env-worker-deep-dive/env-service-verification/scripts/draw_container_lookup.py`，生成 experiments 下的 `container-lookup-trace.png` 与 SVG；需要 Matplotlib 和 DroidSansFallback 字体，不启动实验。
- [draw_docker_mechanisms.py](draw_docker_mechanisms.py)：为[容器后端第 0 节](../../knowledge/01-架构与执行/03-容器后端_EnvWorker与Harbor统一实现.md#0-docker-基础一次会话怎样找到并使用容器)绘制 Docker 对象、查询路径、状态生命周期与普通网站及子网池耗尽的九张教学图。激活项目环境后，在仓库根目录运行 `python -I docs/env-worker-deep-dive/env-service-verification/scripts/draw_docker_mechanisms.py`，生成 experiments 下的 `docker-objects-explained`、`docker-lookup-paths-explained`、`docker-state-lifetimes-explained`、`docker-web-roles`、`docker-web-network`、`docker-build-volume`、`docker-readiness-timeline`、`docker-network-admission`、`docker-subnet-capacity` PNG与SVG。仅生成新增网络图可加`--network-failure`；依赖 Matplotlib 和 DroidSansFallback 字体，不启动容器或训练。

- [plot_reservation_dependency.py](plot_reservation_dependency.py) 绘制[自适应持卡研究切口](../../milestones/05-调度研究_研究全景与证据详解.md#论文还缺什么自适应持卡的研究切口)中的固定两批教学时间线。在仓库根目录运行 `python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_reservation_dependency.py`，生成 experiments 下的 `reservation-batch-dependency.png` 与 SVG；需要 Matplotlib 和 DroidSansFallback 字体，不使用 GPU，也不把教学数字作为实测结果。

- 新增实测图从已核验的比较 JSON 读取数据。在仓库根目录运行 python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_partition_latest.py，生成十步、多场景及四场景相对用时合并图的 PNG 和 SVG。合并图以各场景自己的 Command 静态为100，同时显示训练与完整时间。十步 Command 静态采用独立补跑，原失败记录保留。 [绘图脚本](plot_partition_latest.py) · [研究报告](../../experiments/12-研究报告_PSRL环境GPU调度的设计与评估.md)

- [plot_vision_slowdown_stages.py](plot_vision_slowdown_stages.py) 从五轮已核验视觉对照生成时间差分图。用文档 Python 环境直接执行，输出报告目录中的 PNG 与 SVG。 [退化阶段与验收](../../experiments/13-扩展对照_八卡单批次与多负载回放.md#视觉退化的原因与验收边界)

- [update_vision_report.py](update_vision_report.py) 使用同一文档 Python 环境读取已登记视觉实验队列的核验结果并更新研究报告及 PDF。传入 `--watch` 每 45 秒检查，队列全部终止后退出，最长 12 小时。不占用 GPU。使用对应文档环境中的 Markdown、WeasyPrint 和 PyMuPDF。 [结果表与逐组诊断](../../experiments/13-扩展对照_八卡单批次与多负载回放.md#视觉对照最新核验结果)

- [build_env_scheduling_report.py](build_env_scheduling_report.py) 生成历史证据卷和当前实现的 A4 论文。使用安装了 Markdown、WeasyPrint 和中文字体的文档环境，在仓库根目录运行 `python -I docs/env-worker-deep-dive/env-service-verification/scripts/build_env_scheduling_report.py --edition history` 或 `python -I docs/env-worker-deep-dive/env-service-verification/scripts/build_env_scheduling_report.py --edition paper`。各卷有独立源稿及 PDF 路径。可用 `--font` 指定中文 TrueType 字体。[双卷入口](../../experiments/README.md)
- [plot_paper_training_results.py](plot_paper_training_results.py) 读取论文稿三策略对照的本地原始结果，校验完成量一致，再生成初始化、训练与清理的叠加时间图。用安装 Matplotlib 的环境运行此脚本，然后重新导出论文。[论文源稿](../../experiments/14-论文稿_面向GPU工具的智能体强化学习调度.md)
- 八卡对照默认每组运行三个策略各 2 个 PSRL step，长档显式传入 `--steps 10` 并采用同档预算。`--arms` 用于单组补测。每组收尾后写入 `comparison.json`，包含逐步用时、累计时间和设备策略核验。 [expanded_partition_batch.py](expanded_partition_batch.py) · [八卡两档与单组补测协议](../../experiments/13-扩展对照_八卡单批次与多负载回放.md#单批次补测与十步对照)
- [replay_partition_batches.py](replay_partition_batches.py) 用已完成的轨迹日志回放不同卡数、推理服务时间与工具耗时。每个随机种子向三种策略提供相同的阶段耗时。在项目环境运行 `--help` 查看三个实测输入入口和 JSON 输出路径。
- [replay_vision_traces.py](replay_vision_traces.py) 使用两组已完成的视觉轨迹做配对回放并检查容量变化。传入包含协议和结果的 `--case` 目录以及 `--output` JSON 路径。`--figure` 可同时生成 PNG 和 SVG。在仓库根目录用 `PYTHONPATH="$PWD" python docs/env-worker-deep-dive/env-service-verification/scripts/replay_vision_traces.py --help` 查看参数。[运行结果与使用范围](../../experiments/13-扩展对照_八卡单批次与多负载回放.md#真实视觉轨迹的容量回放)
- [plot_partition_diversity.py](plot_partition_diversity.py) 从 `replay_partition_batches.py --suite diverse` 的 JSON 绘制 Episode 静态、Command 静态和动态组的耗时对照。
- [partition_vision_worker.py](partition_vision_worker.py) 由八卡实验启动器冻结进 MLGym 场景，复用分类与图像描述任务的 CUDA 训练和独立评分。
- [plot_expanded_partition_batch.py](plot_expanded_partition_batch.py) 审计两个实机组的完成量、持卡模式和释放状态，从实机与回放结果分别生成彩图。
- [plot_ray_startup_review.py](plot_ray_startup_review.py)：从`results/ray-startup-review-20261125/evidence.json`读取已有失败时间戳，绘制进程创建、注册与actor就绪的彩色时间线。在仓库根目录执行`python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_ray_startup_review.py`，输出experiments下的`ray-startup-stages.png`与同名SVG，不启动Ray或GPU任务。

- [未知时长准入实验脚本](admission_study/README.md)
- [性能测量干扰实验脚本](feedback_pressure/README.md)
- [联合 GPU 放置实验脚本](joint_gpu_study/README.md)
- [PostTrain 裁判复用实验脚本](posttrain_reuse_study/README.md)
- [常驻模型计算共享实验脚本](resident_sharing_study/README.md)
- [状态复用实验脚本](state_reuse_study/README.md)
- [热状态放置实验脚本](warm_router_study/README.md)
- [agent_scheduler_brain_demo.py](agent_scheduler_brain_demo.py)
- [analyze_async_gpu_wait.py](analyze_async_gpu_wait.py)
- [analyze_capacity_validation.py](analyze_capacity_validation.py)
- [analyze_elastic_feedback.py](analyze_elastic_feedback.py)
- [analyze_elastic_partition.py](analyze_elastic_partition.py)
- [analyze_environment_capacity.py](analyze_environment_capacity.py)
- [analyze_flashinfer_racing.py](analyze_flashinfer_racing.py)
- [analyze_gpu_capacity.py](analyze_gpu_capacity.py)
- [analyze_gpu_control.py](analyze_gpu_control.py)
- [analyze_handover_overlap.py](analyze_handover_overlap.py) 从存档或本次运行读取采样与交接时间。
- [analyze_integrated_partition.py](analyze_integrated_partition.py)
- [analyze_low_load_path.py](analyze_low_load_path.py)
- [analyze_native_training.py](analyze_native_training.py)
- [analyze_natural_gpu.py](analyze_natural_gpu.py)
- [analyze_natural_gpu_fix.py](analyze_natural_gpu_fix.py)
- [analyze_paired_router.py](analyze_paired_router.py)
- [analyze_resident_matrix.py](analyze_resident_matrix.py)
- [analyze_roofline_sweep.py](analyze_roofline_sweep.py)
- [analyze_router_low_overhead.py](analyze_router_low_overhead.py)
- [analyze_science_tail.py](analyze_science_tail.py)
- [analyze_single_gpu_training.py](analyze_single_gpu_training.py)
- [architecture_walkthrough.py](architecture_walkthrough.py)
- [async_gpu_planning_demo.py](async_gpu_planning_demo.py)
- [async_return_gpu_probe.py](async_return_gpu_probe.py)
- [audit_baseline_state.py](audit_baseline_state.py)
- [audit_gate_contracts.py](audit_gate_contracts.py)
- [audit_remaining_env_design.py](audit_remaining_env_design.py)
- [audit_router_baseline.py](audit_router_baseline.py)
- [audit_science_command_readiness.py](audit_science_command_readiness.py)
- [audit_score_service_assets.py](audit_score_service_assets.py)
- [audit_swe_serve_candidates.py](audit_swe_serve_candidates.py)
- [auto_reservation_study.py](auto_reservation_study.py)
- [episode_candidate_study.py](episode_candidate_study.py)与[resident_lifecycle_probe.py](resident_lifecycle_probe.py)：已有PostTrain及常驻推理协议的固定卡池三模式对照，准备条件、计数及预算见[自然协议补测](../../experiments/08-模式选择_Command与Episode及等待预测.md#自然协议补测怎样安排)。
- [bpf_backend_workload.py](bpf_backend_workload.py)
- [bpf_cuda_identity.py](bpf_cuda_identity.py)
- [bpf_process_identity.c](bpf_process_identity.c)
- [calibrate_environment_capacity.py](calibrate_environment_capacity.py)
- [calibrate_roofline_bounds.py](calibrate_roofline_bounds.py)
- [candidate_source_version_probe.py](candidate_source_version_probe.py)
- [capacity_validation_pipeline.py](capacity_validation_pipeline.py)
- [check_cleanup.py](check_cleanup.py)
- [check_fixed_work_retry.py](check_fixed_work_retry.py)
- [check_imports.py](check_imports.py)
- [collect_training_evidence.py](collect_training_evidence.py)
- [command_context_probe.py](command_context_probe.py)
- [command_gap_cost_demo.py](command_gap_cost_demo.py)
- [command_group_objective_demo.py](command_group_objective_demo.py)
- [command_predictability_demo.py](command_predictability_demo.py)
- [compose_merge_check.py](compose_merge_check.py)
- [cross_pool_admission_demo.py](cross_pool_admission_demo.py)
- [cuda_driver_probe.py](cuda_driver_probe.py)
- [cuda_job_workload.py](cuda_job_workload.py)
- [cuda_pressure.py](cuda_pressure.py)
- [cuda_timing_probe.py](cuda_timing_probe.py)
- [dynamic_command_placement_demo.py](dynamic_command_placement_demo.py)
- [elastic_feedback_study.py](elastic_feedback_study.py)
- [elastic_partition_study.py](elastic_partition_study.py)
- [env_admission_attribution_demo.py](env_admission_attribution_demo.py)
- [env_reclaim_contract_demo.py](env_reclaim_contract_demo.py)
- [episode_offload_cost_demo.py](episode_offload_cost_demo.py)
- [explain_flashinfer_results.py](explain_flashinfer_results.py)
- [explain_gpu_policy_axes.py](explain_gpu_policy_axes.py)
- [explain_idle_window.py](explain_idle_window.py)
- [explain_inferencebench_score.py](explain_inferencebench_score.py)
- [explain_resident_admission_window.py](explain_resident_admission_window.py)
- [explain_resident_command_lifetime.py](explain_resident_command_lifetime.py)
- [explain_same_container_lock.py](explain_same_container_lock.py)
- [explain_unit_capacity.py](explain_unit_capacity.py)
- [fit_decode_capacity.py](fit_decode_capacity.py)
- [flashinfer_batch_experiment.py](flashinfer_batch_experiment.py)
- [flashinfer_batch_worker.py](flashinfer_batch_worker.py)
- [flashinfer_env_probe.py](flashinfer_env_probe.py)
- [flashinfer_official_eval.py](flashinfer_official_eval.py)
- [flashinfer_racing_probe.py](flashinfer_racing_probe.py)
- [flashinfer_split_experiment.py](flashinfer_split_experiment.py)
- [flashinfer_split_worker.py](flashinfer_split_worker.py)
- [gate_b_experiment.py](gate_b_experiment.py)
- [gpu_busy.py](gpu_busy.py)
- [gpu_command_handoff.py](gpu_command_handoff.py)
- [gpu_command_trace.py](gpu_command_trace.py)
- [gpu_conflict_experiment.py](gpu_conflict_experiment.py)
- [gpu_episode.py](gpu_episode.py)
- [gpu_job_probe.py](gpu_job_probe.py)
- [handover_overlap_followup.py](handover_overlap_followup.py)：固定任务与实时负载查询，仅切换交接重叠；每组 2 step、2700 秒上限，失败不自动重跑。
- [handover_timeout_followup.py](handover_timeout_followup.py) 复制首次重叠组快照并核验哈希，使用 285 秒单命令和 1200 秒轨迹期限补跑两步。
- [gpu_lending_demo.py](gpu_lending_demo.py)
- [harbor_gpu_check.py](harbor_gpu_check.py)
- [harbor_gpu_command_probe.py](harbor_gpu_command_probe.py)
- [harbor_shell_contract.py](harbor_shell_contract.py)
- [hold_gpu_capacity.py](hold_gpu_capacity.py)
- [host_proc_diagnostic.py](host_proc_diagnostic.py)
- [integrated_partition_agent.py](integrated_partition_agent.py)
- [integrated_partition_training.py](integrated_partition_training.py)
- [isolated_training.py](isolated_training.py)
- [joint_schedule_demo.py](joint_schedule_demo.py)
- [krex_measurement_demo.py](krex_measurement_demo.py)
- [local_command_placement_probe.py](local_command_placement_probe.py)
- [make_patched_tests.py](make_patched_tests.py)
- [mlgym_dapo_layers_demo.py](mlgym_dapo_layers_demo.py)
- [model_concurrent_gpu_jobs.py](model_concurrent_gpu_jobs.py)
- [model_engineering_backlog.py](model_engineering_backlog.py)
- [model_gpu_hold_scope.py](model_gpu_hold_scope.py)
- [model_gpu_suspend_cost.py](model_gpu_suspend_cost.py)
- [model_rollout_env_flow.py](model_rollout_env_flow.py)
- [model_router_recovery.py](model_router_recovery.py)
- [mps_capacity_demo.py](mps_capacity_demo.py)
- [mps_control_check.py](mps_control_check.py)
- [mps_cuda_client.py](mps_cuda_client.py)
- [mps_docker_probe.py](mps_docker_probe.py)
- [mps_parallel_check.py](mps_parallel_check.py)
- [mps_train_workload.py](mps_train_workload.py)
- [mps_training_analyze.py](mps_training_analyze.py)
- [mps_training_compare.py](mps_training_compare.py)
- [multinode_check.py](multinode_check.py)
- [node_prewarm_demo.py](node_prewarm_demo.py)
- [observe_science_containers.py](observe_science_containers.py)
- [one_step_science.sh](one_step_science.sh)
- [partition_followup.py](partition_followup.py)
- [partition_worker.py](partition_worker.py)
- [phase_backfill_demo.py](phase_backfill_demo.py)
- [placement_baseline_probe.py](placement_baseline_probe.py)
- [plot_async_return.py](plot_async_return.py)
- [plot_command_work.py](plot_command_work.py)
- [plot_gpu_capacity.py](plot_gpu_capacity.py)
- [plot_gpu_job_results.py](plot_gpu_job_results.py)
- [plot_router_control_ab.py](plot_router_control_ab.py)
- [plot_router_prewarm_ab.py](plot_router_prewarm_ab.py)
- [plot_science_budget_ab.py](plot_science_budget_ab.py)
- [plot_science_fixed_work.py](plot_science_fixed_work.py)
- [plot_science_pressure.py](plot_science_pressure.py)
- [plot_science_training_ab.py](plot_science_training_ab.py)
- [plot_startup_offload.py](plot_startup_offload.py)
- [plot_sync_choices.py](plot_sync_choices.py)
- [preparation_critical_path_demo.py](preparation_critical_path_demo.py)
- [prepare_flashinfer_batching.py](prepare_flashinfer_batching.py)
- [prepare_flashinfer_probe.py](prepare_flashinfer_probe.py)
- [prepare_flashinfer_racing.py](prepare_flashinfer_racing.py)
- [prepare_science_natural_gpu.py](prepare_science_natural_gpu.py)
- [prepare_verification_dependencies.py](prepare_verification_dependencies.py)
- [prepared_correctness_probe.py](prepared_correctness_probe.py)
- [prepared_score_probe.py](prepared_score_probe.py)
- [probe_subprocess_path.py](probe_subprocess_path.py)
- [process_identity_without_proc.py](process_identity_without_proc.py)
- [profile_nvml_sessions.py](profile_nvml_sessions.py)
- [profile_science_tail.py](profile_science_tail.py)
- [ray_actor_checks.py](ray_actor_checks.py)
- [ray_command_placement_probe.py](ray_command_placement_probe.py)
- [ray_score_preparation_probe.py](ray_score_preparation_probe.py)
- [real_admission_boundaries.py](real_admission_boundaries.py)
- [real_crash_recovery.py](real_crash_recovery.py)
- [real_env_worker.py](real_env_worker.py)
- [real_env_worker_gpu.py](real_env_worker_gpu.py)
- [real_env_worker_harbor.py](real_env_worker_harbor.py)
- [real_gateway_lifetime.py](real_gateway_lifetime.py)
- [real_gpu_containers.py](real_gpu_containers.py)
- [real_gpu_lending.py](real_gpu_lending.py)
- [real_gpu_preference.py](real_gpu_preference.py)
- [real_gpu_sharing.py](real_gpu_sharing.py)
- [real_harbor_check.py](real_harbor_check.py)
- [real_native_lifecycle.py](real_native_lifecycle.py)
- [real_resource_recovery.py](real_resource_recovery.py)
- [real_worker_supervision.py](real_worker_supervision.py)
- [resident_gpu_pressure.py](resident_gpu_pressure.py)
- [resume_capacity_validation.py](resume_capacity_validation.py)
- [review_native_harbor_lifecycle.py](review_native_harbor_lifecycle.py)
- [rollart_dynarl_reading_demo.py](rollart_dynarl_reading_demo.py)
- [rollout_command_verifier_demo.py](rollout_command_verifier_demo.py)
- [roofline_sweep.py](roofline_sweep.py)
- [router_live_recovery_check.py](router_live_recovery_check.py)
- [rsi_generation_handoff_demo.py](rsi_generation_handoff_demo.py)
- [run_command_context_probe.py](run_command_context_probe.py)
- [run_natural_gpu_capacity.py](run_natural_gpu_capacity.py)
- [run_science_command_work.sh](run_science_command_work.sh)
- [run_science_fixed_work.sh](run_science_fixed_work.sh)
- [run_science_pressure.sh](run_science_pressure.sh)
- [run_science_resident_matrix.sh](run_science_resident_matrix.sh)
- [scheduling_cost_demo.py](scheduling_cost_demo.py)
- [science_budget_ab.py](science_budget_ab.py)
- [science_budget_agent.py](science_budget_agent.py)
- [science_cuda_ab.py](science_cuda_ab.py)
- [science_fixed_work_agent.py](science_fixed_work_agent.py)
- [science_fixed_work_training.py](science_fixed_work_training.py)
- [science_native_backend_check.py](science_native_backend_check.py)
- [science_native_workload.py](science_native_workload.py)
- [science_natural_gpu_ab.py](science_natural_gpu_ab.py)
- [science_natural_gpu_agent.py](science_natural_gpu_agent.py)
- [science_natural_gpu_train.py](science_natural_gpu_train.py)
- [science_pressure_agent.py](science_pressure_agent.py)
- [science_pressure_audit.py](science_pressure_audit.py)
- [science_pressure_preflight.py](science_pressure_preflight.py)
- [science_pressure_training.py](science_pressure_training.py)
- [science_probe_agent.py](science_probe_agent.py)
- [science_router_control_ab.py](science_router_control_ab.py)
- [science_router_control_agent.py](science_router_control_agent.py)
- [science_training_ab.py](science_training_ab.py)
- [score_service_probe.py](score_service_probe.py)
- [shared_execution_check.py](shared_execution_check.py)
- [simulate_gate_b_composition.py](simulate_gate_b_composition.py)
- [summarize_command_placement.py](summarize_command_placement.py)
- [summarize_flashinfer_batching.py](summarize_flashinfer_batching.py)
- [summarize_preparation_windows.py](summarize_preparation_windows.py)
- [summarize_score_preparation.py](summarize_score_preparation.py)
- [swe_state_audit.py](swe_state_audit.py)
- [trainer_integration_check.py](trainer_integration_check.py)
- [unified_gpu_agent.py](unified_gpu_agent.py)
- [unit_budget_demo.py](unit_budget_demo.py)
- [unit_fragmentation_demo.py](unit_fragmentation_demo.py)
- [verifier_calibration_demo.py](verifier_calibration_demo.py)
- [verify_bpf_backend.py](verify_bpf_backend.py)
- [verify_bpf_gpu_identity.py](verify_bpf_gpu_identity.py)
- [verify_resident_admission.py](verify_resident_admission.py)
- [verify_unified_gpu.py](verify_unified_gpu.py)
- [versioned_placement_demo.py](versioned_placement_demo.py)
- [versioned_state_probe.py](versioned_state_probe.py)
- [vllm_env_sharing_demo.py](vllm_env_sharing_demo.py)
- [weight_copy_overlap.py](weight_copy_overlap.py)
- [yarn_feedback_contract_demo.py](yarn_feedback_contract_demo.py)

- [sync_overlap_study.py](sync_overlap_study.py)：冻结源码中的 NIXL 常驻同步对照，运行协议和边界见[同步实验](../../experiments/09-资源分区_静态卡池与推理余量共享.md#实验六权重同步能否提前完成)。
- [plot_static_partition_followup.py](plot_static_partition_followup.py)：从已有三组原始结果生成静态分卡比较图，在仓库根目录运行。

- [partition_prelaunch.py](partition_prelaunch.py)：使用冻结阶段画像筛选分区和容量，预测不读取本轮训练成绩。
- [partition_matrix_study.py](partition_matrix_study.py)：离线运行预先登记的四组配比验证，每组有界、失败停止、物理释放后交接。
- [evaluate_partition_matrix.py](evaluate_partition_matrix.py)：只读汇总矩阵，核对工作量、物理释放、冻结源码及大额次要 GPU 进程样本，可有界等待后台完成。
- [audit_sync_overlap.py](audit_sync_overlap.py)：只读审计同步与命令生存期、环境产物哈希及推算阶段，不启动 GPU 作业。
- [plot_partition_sync_study.py](plot_partition_sync_study.py)：从已有证据生成同步结果、时间线与配比协议 PNG／SVG，脚本可从任意目录运行。

配比研究在已激活的项目环境中运行，参数使用本次独立输出目录：

```bash
python docs/env-worker-deep-dive/env-service-verification/scripts/partition_matrix_study.py \
  --reference <已完成且物理清理通过的冻结对照目录> \
  --output <尚不存在的新实验目录>
```

执行前按集群运行指南核对私有节点、空闲 GPU、Docker、CUDA 与依赖来源。监督器只适用于本报告固定六卡任务，输出目录已存在时拒绝复用。`status.json` 记录进度，全部完成后输出 `analysis.json` 与 `prediction-validation.json`。具体四组、预算与已知预测误差见[实验报告](../../experiments/09-资源分区_静态卡池与推理余量共享.md#启动前预测选配比验证到了哪一步)。

- [plot_weight_storage_partition.py](plot_weight_storage_partition.py)：绘制运行时参数存储与静态分卡瓶颈解释图，只读取已有实验数据，不启动训练。

- [plot_partition_strategy_map.py](plot_partition_strategy_map.py)：从已完成证据绘制三类分区策略布局与新 3+1 配对的初始化／训练／清理时间图，在已激活项目环境中从仓库根目录运行；不启动 GPU 实验。

- [live_partition_study.py](live_partition_study.py)：冻结两步三组对照，待前序资源释放后离线执行；先用 `--repo --reference --output --wait-for` 准备，再用 `--run <输出目录>` 执行。仅在静态组训练已完成、内层物理释放通过、外层因已知探针导入错误停止且其余组从未启动时，可用 `--run <输出目录> --resume` 审计后续跑；它保存原始失败记录、复核冻结源码及当前 GPU，不重跑静态组，也不重试已启动的组。预算、分组与验收见[完整训练整卡验证](../../experiments/09-资源分区_静态卡池与推理余量共享.md#实验八训练途中把推理卡改给环境)。
- [plot_live_partition.py](plot_live_partition.py)：在项目环境运行，生成整卡调整、余量共享和版本恢复的 PNG／SVG，不启动训练。
- [plot_adaptive_admission_design.py](plot_adaptive_admission_design.py)：在仓库根目录运行，生成默认放满与暂缓第五条命令的教学时间线，输出到 experiments 的同名主题 PNG／SVG。数字为教学假设，不启动 GPU 任务，设计见[动态准入](../../knowledge/02-资源与调度/05-训推共享_vLLM余量与容量调度.md#默认放满并用完成时间反馈收紧准入)。

- [episode_partition_followup.py](episode_partition_followup.py) 从完成的 command 对照冻结源码准备 episode 静态池。参数为 `--reference <三组结果目录> --output <新组目录>`，保持工作量并审计基线策略差异，单组 2700 秒。`--trajectory-timeout-s 1200` 用于预先授权的延长单轨迹窗口，默认仍为 720 秒，旧结果不可覆盖。
- [audit_episode_partition.py](audit_episode_partition.py) 接收 episode 补测根目录，要求监督器已终止，核对完成工作量、持卡模式、快照和释放记录。失败或部分完成时不计算完整训练加速比。
- [audit_partition_startup.py](audit_partition_startup.py) 接收三组结果目录，读取历史日志、归档启动相关 Ray 摘录并生成 `startup-audit.json`。不启动实验，原始日志时区按本轮节点的 Asia/Shanghai 解析。
- [plot_handover_followup.py](plot_handover_followup.py) 绘制依赖导入、借卡窗口和首次交接对照。在有 Matplotlib 与中文字体的环境中，从仓库根目录运行 `python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_handover_followup.py --completed-only`，读取完整运行的工作量和交接记录，生成报告图 4 的 PNG 和 SVG。绘图只读取现存结果。
- [plot_live_partition_results.py](plot_live_partition_results.py) 读取两步训练记录，生成当前五组对照、Episode 补测，以及实验八的历史启动和训练分段图。PNG 与 SVG 输出到 experiments 目录。生成历史启动分段图前先运行只读启动审计。
- [plot_partition_baseline.py](plot_partition_baseline.py)：解释统一 episode 静态池的设备角色，以及同一 A、B 任务在 episode 与 command 下的预约时间线。激活项目环境后，在仓库根目录运行 `python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_partition_baseline.py`，生成 experiments 中的 `partition-episode-baseline.png` 和 SVG。图中时间是教学假设，不读取 GPU 或启动训练。
- [plot_env_reading_guide.py](plot_env_reading_guide.py)：生成 `env-reading-guide` 阅读导航和 `env-current-layout` 当前执行布局，PNG 与 SVG 保存在 experiments。激活项目环境后，在仓库根目录运行 `python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_env_reading_guide.py`。图解释文档职责和已配置路径，不报告现场利用率，不启动 GPU 服务或训练。
- [plot_env_code_guide.py](plot_env_code_guide.py) 用 Matplotlib 生成 Env 源码导读的五张教学图，PNG 与 SVG 输出到 `docs/_static/img/`。 [生成方法](../../../_static/img/README.md#文件与子目录)

维护中的 `integrated_partition_training.py` 将预检、Ray 初始化、导入预检、配置预检和 driver 启动时间点写入 `status.json` 的 `startup_events`，供后续冻结实验区分启动等待。已完成及正在运行的历史快照保留原状。

后续新建的隔离 Ray 使用 `--ray-worker-register-timeout-s 90`，也可显式选 30 秒用于对照，整体初始化预算不变。它只影响本 runner 自己创建的 Ray，不修改共享集群。注册窗口加大是慢启动容错，不等同于性能优化。

- [observe_ray_startup.py](observe_ray_startup.py)：给定实验结果根目录及 `--py-spy <可执行文件>`，仅从本组 supervisor 的子进程采样尚在启动的 Python worker。默认最多 1200 秒，使用非阻塞栈采样，不记录局部变量，不暂停或终止模型进程。
- [check_ray_registration.py](check_ray_registration.py)：接收输出 JSON 路径与 `--node-ip`，在独立零 GPU Ray 实例验证 90 秒注册窗口和真实 CPU worker 注册，必须在前序实验物理释放后执行，并给外层进程设置时间预算。
- [plot_borrow_preparation.py](plot_borrow_preparation.py)：生成提前准备借卡的同工作量教学时间线，比较排队、命令完成与整批完成时刻，不启动真实任务。

- [startup_partition_followup.py](startup_partition_followup.py)：接收 `--reference <已完成的 elastic 组目录> --output <新目录> --repo <仓库>`，只覆盖已审计的启动入口和启动器，保留两步工作量、command 调度、720 秒轨迹期限及数据。独立组预算 2700 秒、初始化 1200 秒、一次尝试，自动核对快照、退出和物理释放。不实现排空期间的并行准入。
- [plot_partition_overlap.py](plot_partition_overlap.py)：生成 `partition-overlap-proposal.png/.svg`，解释模型退出时按已确认余量逐步接纳环境命令的设计提案。运行 `python -I docs/env-worker-deep-dive/env-service-verification/scripts/plot_partition_overlap.py`，只绘制教学数据，不启动 GPU 工作。

- [十步完成结果图](plot_completed_long.py)：读取两场景三组原始计时，生成[初始化、训练与完整用时分解图](../../experiments/partition-long-completed.png)。

- [plot_vision_startup_audit.py](plot_vision_startup_audit.py) 从本地十步分段审计生成初始化对照图。需要 Matplotlib 和中文字体，输出位于 experiments 的 vision-startup-audit PNG／SVG。

### 外部调度策略的配对回放

从仓库根目录运行下列命令。脚本从通过工作量和清理审计的 Command 静态输出提取同一批命令、模型请求和会话开销。先得到结构化时间，再生成 PNG 与 SVG。绘图需要 Matplotlib 和 Droid Sans Fallback。

```bash
study=docs/env-worker-deep-dive/env-service-verification
PYTHONPATH="$PWD" python "$study/scripts/replay_external_partition_policies.py" \
  --vision "$study/results/current-training-replay-vision-20261203/g20-2" \
  --pressure "$study/results/current-training-pressure-20261204/g40-2" \
  --output "$study/results/external-policy-replay-20261204/comparison.json"
python "$study/scripts/plot_external_partition_policies.py" \
  "$study/results/external-policy-replay-20261204/comparison.json" \
  docs/_static/img/external-partition-policy-replay
```

`prepare_vision_fleet.py --study partition-policy-ablation --groups 20 --steps 2 10` 准备同一 Env 执行器的规则消融。每档包含两个静态池、完整方案及两个规则适配，训练审计核对 Hydra 生效配置与协调器实际选择的策略。原生系统的验证入口与测量边界见研究文档。 [规则回放结果](../../milestones/05-调度研究_研究全景与证据详解.md#外部baseline怎样做才算公平) · [RLinf 与 Firepool 的独立接入](../../milestones/05-调度研究_研究全景与证据详解.md#rlinf-与-firepool-的独立接入)

### 完整 Env 与 RLinf 的共同训练底座

`prepare_science_common_backend.py` 从当前工作树冻结 Env 与 Science 代码，保留作者原生动态调度目录，生成完整 Env、Episode 静态、Command 静态和原生 RLinf 四组。训练模型、任务、每步工作量及八卡预算共同固定；准备参数 `--steps 2` 为短档，`--steps 10` 为长档，数据行数和验收计数一起更新。`science_env_bridge.py` 连接原生引擎与正式 GPU 控制门，`science_env_service.py` 连接 EnvRouter、容器池和逐次生成分发；`science_episode_pool.py` 在复用容器上保留一个GPU阶段准入直到最后回复，再归还并重置。`science_episode_owners.py` 保留历史接口及实际准入记录校验。

[![共同底座与各组职责](../../../_static/img/science-common-backend.png)](../../../_static/img/science-common-backend.svg)

先在持有作者 Git 仓库的节点运行准备脚本，再在预检通过的目标节点执行冻结的 `run_rlinf_science_dynamic.py --root <结果目录> --arms env_full command_static episode_static rlinf_dynamic`。实际启动环境沿用本轮 `launch.sh`，包含原生 Python、Megatron 分片依赖、节点 IP 和隔离 Docker 地址。两步档每组 2850 秒，十步档每组 3600 秒，一次尝试、失败即停，结束核验所属容器和物理显存释放。必须等待准备进程退出成功、核对 `prepared.json`、每组配置和启动脚本齐备，再提交后台进程。图源 `plot_science_common_backend.py` 生成共同底座与借卡时序图。

四组完成后运行 `audit_science_common_backend.py <结果目录>` 审计工作量、持卡方式、作者调度哈希和清理，再运行 `plot_science_common_results.py <结果目录>` 生成同一训练边界的结果图。完整 r5 已通过审计；新共同底座队列在结束后自动执行冻结的审计脚本并校验源码。`protocol.json` 的 `comparison_conditions` 随结果保存共同条件和逐组容器／持卡／调度差异。

[接线原理与验证边界](../../milestones/05-调度研究_研究全景与证据详解.md#完整-env-接入共同底座接线补了什么) · [四组协议](../results/science-common-env-20261207-r5/protocol.json)

### Science 接入 RLinf 原生动态调度

`audit_science_native_dynamic.py <结果目录>` 只读日志和轨迹并生成 `native-comparison.json`，核对 64 条轨迹、128 条命令、192 次逻辑请求、8 次成功更新、工具反馈 mask、迁移状态及物理清理；完整两组通过后才输出时间差。该脚本不会启动训练。

`plot_science_integration_failures.py` 生成奖励数据契约与 Ray／梯度缩放两张教学图，PNG 为 800×560，SVG 保留可编辑图源。运行 `python docs/env-worker-deep-dive/env-service-verification/scripts/plot_science_integration_failures.py` 重新生成，完整原因与修复见[故障复盘](../../milestones/05-调度研究_研究全景与证据详解.md#science-接入故障复盘接口进程归属与训练数值)。

`prepare_rlinf_science_dynamic.py` 冻结当前 PSRL 与任务代码、固定作者提交，并核验动态调度目录逐文件哈希。`science_multiturn_state.py` 保存阶段、token、工具结果及任务身份，`science_rollout_result.py` 将评分封装为作者训练路径要求的张量。`rlinf_science_rollout.py` 连接原生 rollout，`run_rlinf_science_dynamic.py` 串行运行动态与静态两组，失败停止、物理释放通过后才允许后组启动。每组上限 2850 秒，目标为两步、64 轨迹、128 命令、192 次逻辑模型请求。当前 GPU 接线失败和修复状态见[研究主文档](../../milestones/05-调度研究_研究全景与证据详解.md#容器优化后与-rlinf-完整调度怎样比较)。

前提为已激活 PSRL 环境、固定作者 Git checkout、已核验八卡空闲及 Docker CUDA、独立的 RLinf Python 3.11／Megatron／重分片依赖。准备脚本复用本地历史数据资产，源码从当前工作树重新冻结；准备完成仅生成文件，启动须使用已核验节点与依赖的后台 launcher。节点地址、依赖来源、补丁、哈希与日志保存于结果目录。

```bash
study=docs/env-worker-deep-dive/env-service-verification
python "$study/scripts/prepare_rlinf_science_dynamic.py" \
  --output "<新的结果目录>" --author-repo "<固定作者Git仓库>" --node "<已预检节点IP>"
PYTHONPATH="<固定作者checkout>" python -m pytest -q \
  tests/env_service/test_science_multiturn_state.py \
  tests/env_service/test_science_rlinf_result.py \
  tests/env_service/test_science_training_audit.py
```

CPU 检查使用作者真实结果类，覆盖奖励类型、训练批次合并拆分、工具观察掩码、部分生成续跑及重复命令防护。梯度审计要求两步各四个训练小批次成功更新；候选 loss scale 调整的效果仍需 GPU 验证。图源 `plot_science_native_dynamic.py` 生成屏幕版 PNG 与 SVG，图解释当前接线与试验分区。

[![Science 原生动态接线](../../../_static/img/science-native-dynamic.png)](../../../_static/img/science-native-dynamic.svg)

### RLinf 与 PSRL 的实机工具对照

从仓库根目录激活 PSRL 环境。把作者仓库固定到提交 `0488c53be432f76233f83d6429bd4bd65a732138`，将 checkout 路径加入 `PYTHONPATH`。准备本地 Docker 中已缓存的 Science 镜像、容器内可挂载的 Python、只读 CIFAR-10 数据和冻结源码。源码目录至少包含 `partition_vision_worker.py`、配套的 `examples/mlgym_bench` 任务代码和待测的 PSRL 包。选择两张空闲卡，启动前确认主机 Docker 与容器 CUDA 可用。 [作者仓库](https://github.com/RLinf/RLinf/tree/0488c53be432f76233f83d6429bd4bd65a732138) · [集群预检](../../../psrl/psrl-run-guide/02-集群预检_依赖地址与GPU资源核验.md)

```bash
study=docs/env-worker-deep-dive/env-service-verification
export PYTHONPATH="<冻结源码目录>:<RLinf checkout路径>:$PWD:${PYTHONPATH:-}"
python "$study/scripts/compare_rlinf_science_tools.py" \
  --source "<冻结源码目录>" --data "<CIFAR-10数据目录>" \
  --node-ip "<本机的Ray节点IP>" --image "<Science镜像>" \
  --python "<可挂载的Python绝对路径>" --gpus 5 6 \
  --order psrl rlinf --output "<新结果目录>"
python "$study/scripts/plot_rlinf_science_tools.py" \
  "<新结果目录>/comparison.json" docs/_static/img/rlinf-science-gpu
```

两个后端依次在同两张卡上运行。每条轨迹生成独立 checkpoint，独立验证命令读取该文件。脚本核对 CUDA 读回、工作量和评分，记录运行时来源、工具计时和物理回收。绘图需要 Matplotlib 和 Droid Sans Fallback。 [工具执行器](rlinf_science_tool_worker.py) · [实测与计时范围](../../milestones/05-调度研究_研究全景与证据详解.md#rlinf-与-firepool-的独立接入)

### RLinf 作为第四组的 Science 训练对照

独立工具脚本 `compare_rlinf_science_tools.py` 已将全部轨迹在工具池就绪后同时提交，双方复用每卡一个容器，并记录提交到执行准入的等待。RLinf继续使用作者Channel和ToolWorker，PSRL使用Env准入。它覆盖固定卡池的工具阶段，运行新结果前仍须按集群指南预检，先前数据保持原始提交方式。

**DynaRL 论文分卡策略对照。** 用 [profile_dynarl_allocation.py](profile_dynarl_allocation.py) 读取同节点三种分卡、已验收的 Command 静态校准，传入各 `case` 目录和 `--output <新画像JSON>`。再用 [prepare_vision_fleet.py](prepare_vision_fleet.py) 的 `--study dynarl-policy --groups 20 --steps 2 10 --dynarl-profile <画像JSON>` 准备四策略两档。其余参数与八卡视觉队列相同。每组核对运行时画像哈希与工作量。图用 [draw_dynarl_policy.py](draw_dynarl_policy.py) 生成，需 Matplotlib 和 Droid Sans Fallback。 [策略与验证](../../milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)

作者的独立动态训练可用 [四卡探针](run_rlinf_author_dynamic.py) 复查。准备阶段使用 `<新结果目录> --author <作者仓库> --model <DeepSeek-R1-Distill-Qwen-1.5B目录> --data <32题数学JSONL> --patch <rlinf-author-h20-compat.patch绝对路径>`。脚本从固定提交生成快照、配置和哈希清单。运行阶段需要独立 Python 3.11、PyTorch 2.6.0 CUDA 12.4、vLLM 0.8.5、Megatron 0.11 和作者重分片包。将冻结的 `author`、重分片包和 Megatron 路径加入 `PYTHONPATH`，以 `<新结果目录> --node <执行节点IP> --timeout 480` 运行，设置 `CUDA_VISIBLE_DEVICES=0,1,2,3`、`PSRL_RLINF_NODE_GPU_BUDGET=4` 和 `CUDA_DEVICE_MAX_CONNECTIONS=1`。启动器会核对八卡空闲与 Ray 节点，退出后记录 GPU 和进程。 [兼容补丁](rlinf-author-h20-compat.patch) · [动态训练与 Science 接线状态](../../milestones/05-调度研究_研究全景与证据详解.md#rlinf-与-firepool-的独立接入)

CPU策略诊断可给 `replay_external_partition_policies.py` 增加 `--include-history-peak`，输出新增请求峰值规则。绘图脚本 `plot_external_partition_policies.py` 的 `--history-peak` 展示原规则、历史峰值及请求数适配，数据和解释见[研究正文](../../milestones/05-调度研究_研究全景与证据详解.md#外部baseline怎样做才算公平)。

[准备脚本](prepare_rlinf_training_comparison.py)复用 PDF 中每步 20 题的 CIFAR-10 和 COCO 协议。使用 `--aligned-lifecycle` 准备五组，包含 Episode、Command、原完整方案、历史峰值完整方案和 RLinf 独立工具路径。双方按轨迹创建、销毁普通 Harbor 容器，资源准入分别由 Env 和 RLinf 执行。`--steps 2 10` 准备两个档位，也可将两个档位分别准备在两个节点。同档五组使用相同冻结源码和初始分卡。省略生命周期选项可复现此前四组常驻工具池的接入条件。 [工具服务](rlinf_vision_pool.py) · [独立容器接入](native_science_container.py) · [框架与比较边界](../../milestones/05-调度研究_研究全景与证据详解.md#rlinf-的框架流程与本轮接入边界)

```bash
study=docs/env-worker-deep-dive/env-service-verification
python "$study/scripts/prepare_rlinf_training_comparison.py" \
  --output "<新结果目录>" --node "<经预检的执行节点>" \
  --local-python-site "<已核对的运行依赖目录>" --rlinf-repo "<作者Git仓库>" \
  --aligned-lifecycle --steps 2 10
```

运行生成的 `poll-launch-pinned.sh` 前按集群指南核对现场空闲、节点锁、镜像和运行依赖。当前用户允许现场空闲且预检通过后直接启动，可将该轮 `poll-config.json` 的 `initial_stable_idle_s` 和 `stable_idle_s` 设为 0，保留启动时遥测与组间物理清理检查。每档的 `comparison.json` 从通过工作量、容器回收和八卡物理归还审计的组读取耗时。组装过程从作者固定提交提取 RLinf 包，保留当前 PSRL 工作树的运行差异。 [集群预检](../../../psrl/psrl-run-guide/02-集群预检_依赖地址与GPU资源核验.md)

已完成的训练可用 [轨迹分账脚本](audit_rlinf_training_stages.py) 复算首条 GPU 命令的各段等待及最后一轮模型回复后的收尾时间。脚本读取原始轨迹和工作量审计，以秒记录均值及 P95。生成图片需要 Matplotlib 和 Droid Sans Fallback。

```bash
study=docs/env-worker-deep-dive/env-service-verification
run="$study/results/current-training-rlinf-native-vision-20261204/g20-10"
python "$study/scripts/audit_rlinf_training_stages.py" "$run" \
  --output docs/env-worker-deep-dive/experiments/rlinf-vision-first-command-evidence.json \
  --figure docs/_static/img/rlinf-vision-first-command
```

完整轨迹分账使用已完成十步结果中的 [audit-backend-paths.py](../results/current-training-rlinf-native-vision-20261204/audit-backend-paths.py)，检查每条轨迹的工作量、时间顺序与分段合计，输出容器数量、会话和命令峰值。随后运行同目录的 [draw-backend-paths.py](../results/current-training-rlinf-native-vision-20261204/draw-backend-paths.py)，生成 `rlinf-backend-path-breakdown.png/.svg`。两者仅处理保存的数据，原始轨迹所在目录须保留，绘图需要上文的字体及 Matplotlib。[分账解释](../../milestones/05-调度研究_研究全景与证据详解.md#把-rlinf-工具后端加入-science-训练)

### Firepool 独立执行器

Firepool 重建的独立温池在 [firepool_native_pool.py](firepool_native_pool.py)。CPU 烟测使用本机缓存的 `python:3.11-slim` 镜像，按运行标签清理实际启动的容器。运行环境需要可用的本地 Docker。

```bash
study=docs/env-worker-deep-dive/env-service-verification
python "$study/scripts/probe_firepool_native_pool.py" --output /tmp/firepool-docker-smoke.json
```

独立执行路径图的[生成脚本](../results/external-native-baselines-20261204/draw-native-comparison.py)从仓库根目录运行，使用 Matplotlib 和 Droid Sans Fallback。

逐次观察窗口复核可运行[explain-decisions.py](../results/external-policy-replay-20261204/explain-decisions.py)，只做CPU回放并输出`decision-window-audit.json`。随后用报告Python环境运行[draw-rule-explanation.py](../results/external-policy-replay-20261204/draw-rule-explanation.py)，生成`docs/_static/img/external-partition-rule-explanation.png`及SVG。上半为决策教学状态，下半为CPU回放观察窗，不能作为新GPU训练结果。

观察窗单参数检查使用[window-sweep.py](../results/external-policy-replay-20261204/window-sweep.py)，结果为`window-sweep.json`，共16次CPU回放，不修改GPU运行快照。比较范围图由[draw-comparison-scope.py](../results/external-policy-replay-20261204/draw-comparison-scope.py)生成，报告Python环境执行，输出`docs/_static/img/external-baseline-comparison-scope.png`及SVG。

观察窗计时示例：[window-clock-example.py](../results/external-policy-replay-20261204/window-clock-example.py)直接调用生产策略做CPU检查；[draw-window-clock.py](../results/external-policy-replay-20261204/draw-window-clock.py)用报告Python环境生成`docs/_static/img/env-borrow-observation-clock.png`及SVG。该图保存修改前的联合窗口与当时提案，不代表当前实现。

### 新实验的源码来源

`expanded_partition_batch.py` 默认用当前仓库工作树的 `psrl/` 和 `examples/mlgym_bench/` 准备应用源码，`--repo` 可以显式指定工作树。参考目录提供实验驱动、任务协议和隔离依赖。准备时保存 `source-input-audit.json` 和 `source-input.diff`，列出当前提交、未提交状态及相对参考实验的文件新增、删除和修改。实验专用改动在当前源码上应用，若旧补丁不适用则需要更新实验适配，避免退回旧应用代码。

每组启动前保存 `source-drift.json`，报告准备后工作树的变化。同轮保持冻结版本，重试或新一轮先说明差异及其对比较的影响。启动记录仍需核对依赖版本和实际导入路径。历史结果目录内的 runner 是当时执行证据，新的实验应通过本目录维护入口准备。

[源码快照与差异记录](experiment_source.py)由八卡实验入口调用。CPU验证覆盖最新内容、未提交编辑、新增和删除文件、实验驱动保留，以及准备后的源码变化。

- [draw_vision_timing.py](draw_vision_timing.py)：激活项目环境后运行 `python docs/env-worker-deep-dive/env-service-verification/scripts/draw_vision_timing.py`，生成 experiments 下的 `vision-phase-timing.png` 与 SVG。复用同目录 Docker 绘图辅助函数，需 Matplotlib 和 DroidSansFallback 字体。图示为教学数字，不启动实验。

- [partition_budget.py](partition_budget.py)：八卡入口使用的纯 CPU 期限校验与报告，读取冻结 agent 的静态命令期限，风险只预警，不自动改配置。
- [draw_partition_budget.py](draw_partition_budget.py)：激活项目环境后运行 `python docs/env-worker-deep-dive/env-service-verification/scripts/draw_partition_budget.py`，生成 experiments 下的 `partition-budget-preflight.png` 与 SVG。依赖同目录绘图辅助函数、Matplotlib 和 DroidSansFallback 字体，不启动实验。

- [prepare_vision_fleet.py](prepare_vision_fleet.py) 从当前源码准备分卡校准、五策略消融、启动前后对照和排队压力对照，仅冻结实验，不自行占卡。使用 `--help` 查看节点、输出、研究类型与预算，配合有界队列逐组执行。 默认优先两台节点，额外节点要求连续十分钟空闲。组间核验物理释放，每条队列累计资源等待预算两小时。
- [plot_service_startup_overlap.py](plot_service_startup_overlap.py) 生成参数服务与数据准备的教学时间线，输出 PNG 和 SVG，使用文档 Python 环境，不启动训练。

- [draw_failure_cleanup.py](draw_failure_cleanup.py)：在已具备 Matplotlib 与 DroidSansFallback 字体的项目环境中直接运行，生成 experiments 下的 `failure-cleanup-order.png` 与 SVG。图示对比同一训练异常下的关闭调用顺序，不启动训练。原理与验证边界见[训练异常收尾](../../knowledge/01-架构与执行/06-工程审查_待修复问题与优先级.md#训练异常收尾保留首因并尝试全部清理)。

- [plot_queue_pressure_evidence.py](plot_queue_pressure_evidence.py)：读取已完成的机制消融两步记录，生成命令等待／计算均值与作业分段时间图。运行文档 Python 环境即可，不启动 GPU 任务；输出 `experiments/queue-pressure-evidence.png` 与 SVG。

排队压力准备使用 `prepare_vision_fleet.py --study pressure --groups 20` 或 `--groups 40`，同时提供节点、独立输出目录、预算与 `--local-python-site <隔离依赖目录>`。该目录必须包含兼容的 `transformers`、`huggingface_hub` 及对应发行元数据，准备器将其复制到每个策略的冻结依赖目录并纳入文件哈希校验，运行时不再依赖原始临时目录。先用同一冻结路径执行配置解析与实际导入预检，不修改共享环境。默认固定三环境卡与三推理卡。使用 `--rollout-replicas 2` 可固定四环境卡与两推理卡。所有策略使用相同源码、相同初始分区和增加后的真实题目量。用 `--arm-order` 指定三个策略的顺序。用 `--gpu-wait-timeout-s`、`--episode-timeout-s`、`--arm-timeout-s` 给整轮三策略设置统一时限。

运行 `python report_december_pressure.py` 从 12 月 2 日六项完整配对生成压力收益图、SVG 和原始数据索引，输出在 `../../experiments/december-pressure-completed.*`。三策略工作量不一致时停止生成。

`prepare_vision_fleet.py --steps 30` 生成三十步累计工作量与超时协议，`--resident-pressure-gib 80` 或 `84` 可在独立环境卡注入有界常驻显存。默认值 0。压力随单组生命周期释放，三策略必须共用压力档位。设计图由 `report_memory_pressure_plan.py` 生成。

物理显存扫描使用 `--dedicated-gpu-budget-mib 92160`，同一轮各档和策略统一该值。Episode 的持卡数与 Command 的命令并发仍受四份上限约束。旧 16384 MiB 总预算与 80／84 GiB 常驻占用组合会使准入全阻塞，须使用新的输出目录重跑公平对照。

`ResidentPressure.stop()` 正常退出最多等待60秒，强制终止后最多等待15秒。二次超时返回 `release_pending`，调用方继续清理其他所属资源，并在物理释放核验通过前保持未完成状态。

运行 `python report_memory_pressure_results.py` 从已完成的三档显存压力矩阵生成初始化、训练与收尾的同图对照，输出 `memory-pressure-completed.png`、SVG 与原始数据索引。完整解释见[显存压力专题](../../experiments/13-扩展对照_八卡单批次与多负载回放.md#三十步与物理显存压力排队怎样转化为收益)。

运行 `python plot_scheduling_tradeoffs.py` 从已完成且工作量一致的配对结果生成 `scheduling-tradeoffs.png` 与 SVG，显示初始化、训练、其余与清理各阶段的用时差。脚本使用 Matplotlib 和系统中文字体。见[研究报告第 6.1 节](../../experiments/12-研究报告_PSRL环境GPU调度的设计与评估.md#61-完整方案的优势支持到哪里)。

`partition_followup.py` 收尾时按本组轨迹目录核对 Compose 项目，仅删除没有容器连接的所属网络，避免只删容器却逐轮耗尽网络地址池。未知归属或仍有连接的网络保留，清理失败留在监督记录中。

运行 `python audit_memory_startup.py` 重建九组压力作业的连续启动分段，并生成 `memory-startup-breakdown.*` 实测图与 `pipeline-manager-overlap.*` 教学时间线。后者是忽略并行干扰的理想上限，不是修复后提速实测。

- [draw_provider_cleanup.py](draw_provider_cleanup.py)：在已具备 Matplotlib 与 DroidSansFallback 字体的项目环境运行，生成 experiments 下的 `provider-stop-failure.png` 与 SVG。图示说明 GPU 归还确认报错后的容器删除路径，不启动实验。见[容器停止修复](../../knowledge/01-架构与执行/06-工程审查_待修复问题与优先级.md#容器停止归还确认失败也要尝试删除)。

- [prepare_historical_initialization.py](prepare_historical_initialization.py) 从刚冻结的当前实现建立历史配置启动回放，保留原任务字节并从遥测补核预算。只在模型与管理器就绪后退出，不派发轨迹。 通过当前准备器生成基底，以确保历史协议的冻结启动脚本带有当前真实路径校验；软链接可指向冻结目录，越界模块仍拒绝。 Hydra的运行配置与日志写入各组结果目录的`hydra/`，不能写入共享冻结源码，否则后续组的完整性检查会拒绝启动。
- [probe_registered_gpu_sleep.py](probe_registered_gpu_sleep.py) 在空闲设备用小张量比较NIXL登记撤销与vLLM睡眠顺序，两个恢复周期，不执行模型训练。
- [plot_initialization_replays.py](plot_initialization_replays.py) 生成历史慢例范围与CUDA睡眠故障边界图，历史差值不代表新优化净收益。

`prepare_vision_fleet.py` 的 `--dedicated-gpu-budget-mib` 现在必须显式指定，可选16384、32768或92160。重放须同时核对配置与输入，源码哈希一致不足以证明同一个实验。

历史初始化回放的 `--runtime-image` 只允许显式替换预检镜像，逐组记录与历史镜像的差异；该流程实际零派发，不能用来宣称旧容器内的任务执行已复现。

冻结源码的导入来源按真实路径核验，允许 `source` 指向本轮冻结目录的软链接，仍拒绝链接到目录外的模块。driver 与 worker 使用相同检查。

独立计时配对验证使用[compare.py](../results/independent-idle-clock-20261204/compare.py)，在项目Python环境下运行，读取同目录冻结的修改前后策略和现存真实轨迹，输出`comparison.json`，不启动GPU训练。新机制图用报告Python运行[draw-independent-clock.py](../results/independent-idle-clock-20261204/draw-independent-clock.py)，输出`docs/_static/img/env-borrow-independent-clock.png`与SVG。[结果解释](../../milestones/05-调度研究_研究全景与证据详解.md#外部baseline怎样做才算公平)。

历史长尾分账用[analyze-setup-boundary.py](../results/independent-idle-clock-20261204/analyze-setup-boundary.py)，读取既有episode与遥测，生成`setup-boundary-audit.json`；[draw-setup-boundary.py](../results/independent-idle-clock-20261204/draw-setup-boundary.py)在报告Python环境生成会话等待解释图。此检查不启动训练。

本轮真实GPU计时回归使用[汇总脚本](../results/independent-idle-clock-20261204/summarize-gpu.py)和[控制器故障监测](../results/independent-idle-clock-20261204/watch-controller.py)。汇总只对完成工作量、物理清理且无控制器错误的配对计算差值；监测只操作本轮两个目录的STOP，最长一小时。工作区默认关闭`elastic_partition.independent_idle_history`，独立计时需显式开启。

本轮回测与独立idle重复实验的冻结准备器、后台监督器、统计脚本及教学图源保存在[实验记录](../results/replay-idle-study-20261204/)。使用前阅读[计划和停止条件](../../milestones/05-调度研究_研究全景与证据详解.md#初始化回测与独立历史重复实验先排除工程差再识别并发代价)，不要直接复用旧快照启动新轮次。

[后续会话准入对照图源](../results/replay-idle-study-20261204/draw_next_admission_study.py)解释已核实的8／16会话上限差异，实验设计与适用边界见[下一轮控制变量](../../milestones/05-调度研究_研究全景与证据详解.md#下一轮先控制什么变量)。

框架图和五组接入图使用 `python docs/env-worker-deep-dive/env-service-verification/scripts/plot_rlinf_integration.py` 生成，依赖 Matplotlib 和 Droid Sans Fallback 字体，输出 PNG 与 SVG 到 `docs/_static/img/`。

五组对齐训练全部完成后，运行 `python docs/env-worker-deep-dive/env-service-verification/scripts/summarize_aligned_training.py "<该档目录>"`。脚本先检查工作量、独立 RLinf 路径、容器生命周期与物理清理，再生成总用时分解、GPU 等待、模型 P95、Entropy 和策略损失的 PNG、SVG 与 JSON。单次短档曲线用于核对训练行为，速度比较以同工作量的总用时为主。


## 有界容器池的验证与图解

[verify_environment_pool.py](verify_environment_pool.py) 在真实 Docker 与进程内 EnvRouterCore 上对比逐任务创建和按需复用。先激活项目环境，在仓库根目录设置 `PYTHONPATH="$PWD"`，执行 `CUDA_VISIBLE_DEVICES='' python docs/env-worker-deep-dive/env-service-verification/scripts/verify_environment_pool.py --image <已缓存且含Bash和Python3的镜像> --output <新输出目录>`。总预算 240 秒，同时最多两个 1 CPU／128 MiB 容器，零 GPU、零策略训练。每组六任务、十二条 CPU 任务命令，检查检查点身份、重置、准入上限及最终物理释放。

[最终证据与源码清单](../results/environment-pool-20261206-final/manifest.json) · [结果](../results/environment-pool-20261206-final/comparison.json) · [37 项回归记录](../results/environment-pool-20261206-final/cpu-regression.json) · [机制正文](../../knowledge/01-架构与执行/03-容器后端_EnvWorker与Harbor统一实现.md#61-从逐轨迹建容器到复用工具槽位)。真实 GPU 工具对照已完成，正式 PSRL 策略训练的复用接入待验收。

[draw_environment_pool.py](draw_environment_pool.py) 从固定教学配置绘制预热、扩容、主机容量与 GPU 命令限额。在仓库根目录运行 `python docs/env-worker-deep-dive/env-service-verification/scripts/draw_environment_pool.py`，需要 Matplotlib 与 DroidSansFallback 字体，生成 `docs/_static/img/environment-pool-capacity.png/.svg`，使用 CPU。


### Science 真实 GPU 容器池对照

[compare_science_environment_pool.py](compare_science_environment_pool.py) 将相同的 CIFAR-10／COCO 视觉训练和评分交给 Env 逐轨迹容器、Env 可复用容器池与 RLinf Channel／ToolWorker。预先冻结当前应用源码、RLinf 作者代码、依赖来源、任务代码和数据清单，提供 `--config <配置JSON>`。配置显式设置 `unit_gpu_memory_mb`，将 GPU 总预算与槽位数量分开。`arm_overrides` 支持按组设置预算，`observe_admission` 每秒保存预约状态和内存计账。首次协议固定一张 GPU、两个槽位、每组八条轨迹，命令最多 180 秒、每组最多 780 秒，任务结果与物理释放须一致。它是工具执行消融，PSRL 策略训练为零步。

[guard_environment_pool.py](guard_environment_pool.py) 通过 `--output <结果目录>` 观察整节点资源，每分钟一次，默认 `--idle-seconds 0`，现场确认空闲且存在 READY 后启动目录中的 launch.sh。可显式设置正值观察连续空闲。等待预算 7200 秒，运行预算 3600 秒，持有既有实验启动锁。STOP 请求会终止所属实验组。只对自有标签容器清理，停止后保留记录。

[summarize_science_environment_pool.py](summarize_science_environment_pool.py) 读取完成的 comparison.json，生成中文 REPORT.md、summary.json 与 PNG／SVG 分段时间图。运行 `python summarize_science_environment_pool.py <结果目录>`，需要 Matplotlib 和结果目录内的 DroidSansFallback.ttf。原始数据与当前状态见[本轮报告](../results/science-environment-pool-20261207-r2/REPORT.md)。

[analyze_environment_pool_capacity.py](analyze_environment_pool_capacity.py) 对已完成的容量对照计算命令阶段耗时、实际准入并发和等待证据，生成 capacity-analysis.json 与容量解释图。运行 `python analyze_environment_pool_capacity.py <容量对照结果目录>`，使用结果目录字体和 Matplotlib。第一次容量对照协议见[实验配置](../results/science-environment-pool-headroom-20261207/protocol.json)。

### 命令级容器借用对照

[compare_science_environment_pool.py](compare_science_environment_pool.py) 可通过 `container_borrow_scope: command` 调用 [CommandToolPool](../../../../psrl/workers/env_service/command_tool_pool.py)，将同一逻辑任务的命令串行并分别借用兼容容器。适配器每次从任务独立产物目录恢复，使用 `protocol_digest` 和 checkpoint 哈希核对状态，任务间重置保留外置产物。`trajectories_inflight` 与容器槽位数分开设置，`inter_command_delay_s` 是显式模拟的模型等待。首次协议在一张 GPU、两个容器、四条轨迹上，比较 0／12 秒等待、三种后端、正反顺序，最多一小时，无自动重试。[协议与版本](../results/science-command-tool-pool-20261207/protocol.json)。

完成后运行 `python summarize_command_tool_pool.py <结果目录>`，再运行 `python plot_command_tool_timeline.py <结果目录>`，生成两种等待条件下的用时对照及实测容器时间线。脚本分别为 [summarize_command_tool_pool.py](summarize_command_tool_pool.py) 和 [plot_command_tool_timeline.py](plot_command_tool_timeline.py)，需要 Matplotlib 和结果目录内字体。CPU 回归入口为 [test_command_tool_pool.py](../../../../tests/env_service/test_command_tool_pool.py)，覆盖任务串行、取消清理和错误产物拒绝。

### 真实策略训练与供样审计

`prepare_command_pool_training.py` 从当前工作树冻结两步四组对照，`science_command_service.py` 把可从文件恢复的视觉工具接入真实 SMG／vLLM 会话及 PSRL 策略训练。`summarize_command_pool_training.py ROOT` 汇总完成组和同动作检查点一致性；`plot_command_pool_training.py ROOT --font FONT` 绘制验收后各组的初始化、训练循环和总时间。准备前按集群运行指南确认独占资源、Docker、CUDA 与依赖。每组一次尝试，首次失败停止，结果与接口范围见[容器专题 6.4](../../knowledge/01-架构与执行/03-容器后端_EnvWorker与Harbor统一实现.md#64-真实-psrl-任务中的容器复用验证)。

`audit_training_supply.py ROOT --output JSON` 读取已完成训练的批次与分项日志；`plot_training_supply.py --audit JSON --font FONT --output PREFIX` 生成实测分账和教学增卡对照。图文解释见[训练供样与增卡判断](../../../psrl/推理与训练/03-训推协作_异步流水线与版本协调.md#训练侧也会排队吗何时值得增加训练卡)。

`plot_distributed_checkpoint.py --font <中文字体> --output <图文件前缀>` 生成两卡保存、四卡恢复的状态布局教学图，输出 PNG／SVG。图解正文见[分布式检查点与在线扩容](../../../psrl/推理与训练/03-训推协作_异步流水线与版本协调.md#megatron-分布式检查点与在线扩容怎样区分)。

`plot_science_warm_overlap.py` 绘制 CPU 容器预热与模型启动重叠的教学时间线，示例秒数属于假设。已有短档证据与后续候选设计见[RLinf 借鉴与瓶颈复盘](../../milestones/05-调度研究_研究全景与证据详解.md#从早期慢于-rlinf-的结果继续借鉴什么)。

`plot_science_cpu_gpu_pipeline.py` 绘制相同两条命令在整条准入与先 CPU 准备后 GPU 准入下的时间线，标明 GPU 许可区间、主存等待与累计工作量，示例为教学假设。

### Science 三项优化消融

`prepare_science_common_backend.py --todo-study --steps 2 --output <新目录>` 生成七组同版本对照。`science_command_service.py` 的 `warm_size`、`cpu_prepare` 控制预热与 CPU 准备，`science_env_service.py` 的 `migration` 配置控制生成交接。`partition_prepared_worker.py` 复用同一视觉计算代码，`science_migration_policy.py` 计算显式代价。完成组用 `audit_science_todos.py <结果目录>` 分账，原始准备时间因采样边界不同而分阶段比较。

`probe_science_migration.py` 用两个真实 vLLM 副本对比自然排空与生成续接，再在腾出的卡运行固定视觉工具；需要预检通过的空闲节点、冻结源码、模型与数据，最多一次有界运行。`plot_science_version_fence.py` 解释关闭旧版本入口与物理归还的先后关系。机制、资源配置与失败经验统一见[本轮报告](../../milestones/05-调度研究_研究全景与证据详解.md#三个-todo-的实现与真实-gpu-验证)。

- `plot_science_todo_results.py <实验根目录>`：从 `todo-comparison.json` 画三个 TODO 的整组时间、GPU 持卡和导入时长对照；对应研究全景中的真实验证章节。

- `plot_science_migration_result.py <探针根目录>`：从 `comparison.json` 画自然排空与真实续接的同起点时间线；图中保留工具完成后的等待与模型恢复。

- `prepare_science_common_backend.py --workload language|heterogeneous --nlp-assets <资产目录> --fineweb-source <作者模型文件> ...`：准备多样任务四组。默认关闭新预热、CPU 分阶段和 Env 生成迁移，保留 RLinf 原生动态策略。
- `run_science_matrix.py <矩阵目录>`：依次运行冻结场景，核对每档源码、执行脚本与清理，受总时限和 STOP 标记约束。首档由配置记录的已启动进程负责。
- `plot_science_diversity_results.py`：从四份完成审计生成总时间对照图和结果摘要；保留同机顺序单次、每组启动至清理的口径。
- `plot_science_diversity_protocol.py`：生成多样任务的 GPU 分区和原生／适配范围解释图。
- `analyze_science_capacity.py <短校准目录>`：读取完成的真实点和两步验证，拟合固定批次模型、核验留出点并生成 `capacity-model.json` 和两幅解释图。仅使用 CPU，分析入口见[并发模型](../../knowledge/02-资源与调度/05-训推共享_vLLM余量与容量调度.md#实测建模从单卡并发到整机借卡)。
- `probe_science_cpu_prepare.py`：真实工具 Python 的 CPU 准备探针，记录墙钟／进程 CPU、cgroup v1/v2 可读指标、缺页和调度等待；可用短屏障供宿主跟踪，始终验证 CUDA 未初始化。
- `run_science_cpu_attribution.py --root <新冻结目录>`、`run_science_cpu_trace.py --root <新冻结目录>`、`run_science_cpu_local.py --root <新冻结目录>`：分别进行八／十六准备并发与 CPU 配额干预、单进程系统调用采样、共享／本地包 ABBA 对照。需按已有协议准备 `settings.json`、当前源码与私有 `poll-runtime.py`；每项 600 秒、启动锁与 GPU 空闲预检，仅清理自有容器和 daemon。复制依赖逐文件校验内容，动态库保持共享；局部副本在清理后删除，保留清单。正式 GPU 默认不变。
- `analyze_science_cpu_attribution.py`：核对三项完成结果与 CUDA 未初始化，按导入边界聚合 CPU／墙钟及主线程系统调用，生成 `attribution-analysis.json` 和 `science-cpu-attribution.png/.svg`。跟踪样本只定位等待，正式时长使用未跟踪轮次。见[解释与证据范围](../../knowledge/02-资源与调度/05-训推共享_vLLM余量与容量调度.md#准备变慢怎样定位与分开限额)。
- `plot_science_preparation_batch.py`：解释十六份独立 CPU 准备与八／十六并发上限，画出正在准备、入口等待与完成后补位；接续顺序为教学示意，工作量与实际诊断一致。
- `plot_science_preparation_limits.py`：绘制相同四条命令在两份 GPU 许可下的准备／执行时间线，说明准备、就绪等待与 GPU 三种额度；数字为教学假设，仅 CPU 绘图。
- `analyze_science_capacity_repeats.py <纯语言目录> <混合目录>`：读取完成且物理清理通过的九点扫描，核对每档三次、实际并发与评分一致性，生成阶段分析、反比例留出误差及重复曲线／尾部解释图。仅使用 CPU。
- `calibrate_science_capacity.py --root <共同实验目录>`：独立卡并发 1／2／4 的有界真实工具校准；至多五点、相同八条命令，选择近最佳的较高实测档。加 `--extended-scan` 时，固定八条轨迹／十六命令，2／4／8 各三次交错，最多 1200 秒；同样八个预建容器，16 CPU、64 GiB，准备单列，零策略训练步。每档三点齐备后才推荐。
- `run_science_capacity_followup.py --root <短档目录> --wait-root <十步目录>`：十步成功后校准，配置改变再执行两个静态池及完整方案两步验证；遇错停止，保留物理清理证据。

原生论文策略与完整 Env 对照由 [prepare_native_dynarl_study.py](prepare_native_dynarl_study.py) 准备独立校准与两步／十步四组快照，[prepare_native_dynarl.py](prepare_native_dynarl.py) 保留驻留 Science 工具池并接入受限 Algorithm 1，[native_dynarl_policy.py](native_dynarl_policy.py) 与 [native_dynarl_runtime.py](native_dynarl_runtime.py) 提供决策和实测采样，[native_owned_cleanup.py](native_owned_cleanup.py) 核验本实验残留。[run_native_dynarl_study.py](run_native_dynarl_study.py) 在后台按覆盖、失败和预算检查推进，[summarize_native_dynarl.py](summarize_native_dynarl.py) 在结束时生成效果报告。准备脚本需要含固定提交的作者 Git 仓库，运行节点的已导出源码目录不能代替 Git 仓库。历史逐轨迹建删接口 [native_trajectory_lifecycle.py](native_trajectory_lifecycle.py) 属于 r3 关闭复用实验，当前主对照不启用。完整条件与故障原理见[研究主文档](../../milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。解释图使用 [plot_native_dynarl_boundary.py](plot_native_dynarl_boundary.py) 生成。


论文方法重建模块：`paper_rlinf_scheduler.py` 搜索工作流计划，`paper_dynarl_scheduler.py` 实现跨组件规划与请求排序，`paper_schedule_execution.py` 提供迁移和预算契约，`paper_profile_coverage.py` 检查独立分档采样。`paper_request_context.py` 与 `paper_vllm_priority.py` 连接 Science 进度与实际引擎缓存。CPU 回归运行 `python -m pytest -q tests/env_service/test_paper_scheduling.py`。`probe_paper_priority.py --model <模型目录> --gpu-uuid <现场UUID> --output <新目录>` 是单卡功能验收，需固定 vLLM 0.8.5、空闲预检和启动锁。`prepare_paper_priority_training.py --output <新目录> --author-repo <含固定提交的Git仓库> --node <私有节点地址>` 冻结两步 Science 接线验收，准备前激活项目环境并显式设置当前仓库 `PYTHONPATH`；它不启动正式五组性能对照。`plot_paper_baseline_acceptance.py` 生成规划算例与真实队列验收解释图。实现和待接线范围见[同一研究主文档](../../milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

`paper_native_tool_pool.py` 保持固定容器总量并保存排队命令；`paper_science_tool_worker.py` 创建真实 RLinf WorkerGroup 并执行 Science CUDA 命令。`prepare_paper_tool_probe.py --output <新目录> --author-repo <作者Git仓库> --node <私有节点>` 准备独立跨卡验收，再由该目录 `launch-probe.sh` 持有启动锁执行。它只运行一条环境训练和一条评分命令，零策略训练 step，GPU 段上限 400 秒；`probe_paper_tool_migration.py` 使用父进程创建隔离 Ray、子进程由作者 Cluster 接管连接的方式。该端点已独立实机通过，与完整 DynaRL 资源控制器的联合接线仍待完成。

`prepare_paper_gpu_comparison.py --output <新目录> --author-repo <固定作者Git仓库> --node <私有节点>` 冻结可运行的五组两步／十步对照，统一八个工具容器；`run_paper_gpu_comparison.py <结果目录>` 后台顺序执行，短档通过后才运行长档，失败即停并保存已有结果。`paper_gpu_comparison_runtime.py` 采样 Docker 真实 CPU／主存限制，三项针对性回归位于 `tests/env_service/test_paper_comparison_budget.py`。第五项策略为 RLinf＋DynaRL Algorithm 2 请求排序消融，Algorithm 1 联合分卡与 RLinf 完整计划应用不在这轮内。完整条件和后台目录见[论文基线主文档](../../milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

- `replay_rollout_feedback.py <两步策略验收目录> --output <新JSON路径> --figure <可选图文件名前缀>`：从真实 Science 日志匹配评分与后续回复。用第一步估计、第二步评估，比较吞吐、借还成本与依赖模型。显式加 `--guarded-feedback` 可追加九种四分位时长组合及退化分账，默认关闭。仅运行 CPU 回放。[实验条件与结果](../../milestones/05-调度研究_研究全景与证据详解.md#从-rlinf-与-dynarl-继续吸收什么)。
- 固定工作流的三方 GPU 资源接入：`prepare_rollout_resource_comparison.py` 支持 integration、calibration、policy_acceptance、comparison。`rollout_resource_topology.py` 定义可执行卡数，`rollout_resource_service.py` 执行设备交接，`rollout_training_adapter.py` 处理训练释放与召回，`rollout_resource_policies.py` 调用 RLinf 循环均分和 DynaRL Algorithm 1。`rollout_service_metrics.py` 分组件更新观测，`rollout_engine_adapter.py` 与 `probe_rollout_resource_migration.py` 处理真实部分请求迁移。`rollout_local_rendezvous.py` 为单机生成副本创建独立FileStore会合目录，准备器只修改冻结作者执行器的初始化调用，消除空闲TCP端口查询与监听之间的竞争；原论文调度源码保持相同。准备前激活项目环境，并将 `PSRL_WORKSPACE`、`PYTHONPATH` 显式指回当前仓库。`launch_rollout_resource_validation.py --output <新目录> --integration <已准备的新验收目录> --calibration <校准A目录> <校准B目录> --wait-s 7200` 有界等待私有节点空闲，依次验收、并行校准并进入策略比较，失败即停，创建 `<输出目录>/STOP` 可停止。后台监督器放入具备固定版本作者仓库的准备机独立 `tmux` 会话，通过SSH向私有GPU节点派发；`--author-repo` 在监督机本地解析，入口会先检查目录和固定提交。已完成校准可直接传给 `run_rollout_resource_study.py` 续跑，旧输出目录保留，新输出另建。冻结快照复制保留目录软链接并核对完整清单。重连后核对会话存活和输出心跳。两个校准目录须分配不同节点且源码、数据一致。`collect_rollout_resource_profiles.py` 合并实测画像，`audit_rollout_resources.py` 验收真实设备、工作量、在线更新与排序，`probe_rollout_tool_contract.py` 在集成验收前运行真实工具短链路，检查Episode和Command的设备字段与持有生命周期。`run_rollout_resource_study.py` 先跑五策略两步验收，成功结果直接作为短档对比，再进入十步五组对照。同轮后续组保留校准快照，记录主目录漂移并检查训练配置。范围、条件和故障经验见[研究主文档](../../milestones/05-调度研究_研究全景与证据详解.md#dynarl-论文分卡策略怎样接入-psrl)。

### 两步论文基线的离线阶段分析

[analyze_author_batch_timing.py](analyze_author_batch_timing.py)读取当前作者版已验收的两步或十步 `comparison` 目录。激活项目环境，传入一个或多个目录和 `--output <JSON>`，即可生成按策略更新对齐的工具窗口和最后交付轨迹。可选参数 `--vision-step-figure <输出图路径前缀>` 使用视觉十步目录的第2步。可选参数 `--heterogeneous-step-figure <输出图路径前缀>` 使用163四任务十步目录的第2步，扩卡标注来自相同批次作者驱动日志。绘图需 Matplotlib 和 Droid Sans Fallback。分析只读取已完成的CPU侧记录。[结果与读法](../../milestones/05-调度研究_研究全景与证据详解.md#完整env快在哪一段)

[analyze_rollout_short_stages.py](analyze_rollout_short_stages.py)只读取完成的五组结果，核对64轨迹／128命令、物理清理及时间区间加和，保存输入SHA256，生成阶段JSON和两张解释图。它不调用GPU、不改变运行快照。

```bash
python docs/env-worker-deep-dive/env-service-verification/scripts/analyze_rollout_short_stages.py \
  docs/env-worker-deep-dive/env-service-verification/results/rollout-contract-repair-20261209-r3/supervisor/study/policy_acceptance-2 \
  docs/env-worker-deep-dive/env-service-verification/results/rollout-contract-repair-20261209-r3/short-stage-analysis.json \
  --figures docs/_static/img
```

在仓库根目录、项目Python环境中运行；绘图需要Matplotlib及DroidSansFallback字体。计时边界与优化取舍见[研究主文档](../../milestones/05-调度研究_研究全景与证据详解.md#两步五组的阶段拆分与优化顺序)。

### 准备前移负收益的离线复查

[analyze_preparation_tradeoff.py](analyze_preparation_tradeoff.py)读取旧两步前移消融、CPU归因记录与当前完整组，核对逐命令执行槽分账和同窗口占用。它不启动容器、GPU或训练，也不改输入文件。项目Python环境中从仓库根目录运行，绘图使用Matplotlib与DroidSansFallback字体。

```bash
python docs/env-worker-deep-dive/env-service-verification/scripts/analyze_preparation_tradeoff.py \
  docs/env-worker-deep-dive/env-service-verification/results \
  docs/env-worker-deep-dive/env-service-verification/results/rollout-contract-repair-20261209-r3/preparation-tradeoff.json \
  --figure docs/_static/img/science-preparation-slot-cost
```

输出记录输入SHA256、两路径不同的程序计时边界及未细分控制余量。解释与后续验证见[准备竞争主文档](../../knowledge/02-资源与调度/05-训推共享_vLLM余量与容量调度.md#准备变慢怎样定位与分开限额)。

- `plot_rollout_monitor_lifecycle.py`：绘制最终监控握手的前后时序；运行后生成 `docs/_static/img/rollout-monitor-lifecycle.{png,svg}`。[修复原理与异质验证](../../milestones/05-调度研究_研究全景与证据详解.md#控制服务为何拒绝连接以及怎样安全结束监控)。

- `plot_experiment_batch_contract.py`：绘制4题组先导的奖励接收额度及修复。生成：`python docs/env-worker-deep-dive/env-service-verification/scripts/plot_experiment_batch_contract.py --output docs/_static/img`。详细检查见[连续失败复盘](../../../psrl/psrl-run-guide/02-集群预检_依赖地址与GPU资源核验.md#171-近期连续失败暴露的启动检查缺口)。

执行证据与吞吐样本的区别见[异质验证故障解释](../../milestones/05-调度研究_研究全景与证据详解.md#异质任务怎样检验分卡策略)。解释图由 `python docs/env-worker-deep-dive/env-service-verification/scripts/plot_rollout_execution_evidence.py --output docs/_static/img` 生成。

- [check_science_token_contract.py](check_science_token_contract.py)：`--model <本地模型目录> --output <JSON>`，用实际解释器核对模型输出行、完整词表编号与特殊token；准备器自动加入最终launch的GPU工作之前。运行时屏蔽与回归边界见[异质验证故障解释](../../milestones/05-调度研究_研究全景与证据详解.md#异质任务怎样检验分卡策略)。
- [plot_science_token_contract.py](plot_science_token_contract.py)：`--output docs/_static/img` 生成800×540的PNG及SVG。图中词表数量为实测，采样分数是CPU故障构造；仅绘图，不启动训练。

- [plot_science_request_guards.py](plot_science_request_guards.py)：使用 `--output docs/_static/img` 生成旧缺口与修复后状态两张PNG及SVG，分别为800×560和800×540。CPU故障证据、修复和实机边界见[边界审查](../../milestones/05-调度研究_研究全景与证据详解.md#原生接入边界审查)。

- [observe_rollout_resource_study.py](observe_rollout_resource_study.py)：`--root <本轮目录> --budget-s 25200 --interval-s 60` 启动独立的只读观察进程，读取缺失/不完整进度时记录错误并继续，终态或预算结束退出。它不控制实验子进程。`launch_rollout_resource_validation.py --reuse-completed-integration` 仅在已完成先导的源码、策略、工作量和物理清理都一致时复用验收，仍需现场预检。故障与验证见[工程保护](../../milestones/05-调度研究_研究全景与证据详解.md#原生接入边界审查)。
- [plot_rollout_heterogeneous_results.py](plot_rollout_heterogeneous_results.py)：使用 `--study <已完成的study目录> --output docs/_static/img` 生成异质两步/十步结果图与观察器隔离示意，输出PNG和SVG。前者读取实际验收文件，后者为教学时间线，见[异质完整结果](../../milestones/05-调度研究_研究全景与证据详解.md#异质五方法完整结果)。

- [RLinf分卡与逐命令归还图解](plot_rlinf_allocation_explanation.py)：从仓库根目录用项目Python运行该脚本，生成`docs/_static/img/rlinf-command-allocation.png/.svg`；上半部为r7适配分区，下半部为明确标注的10秒教学例，解释见[研究正文](../../milestones/05-调度研究_研究全景与证据详解.md#RLinf适配为什么慢于Episode)。
