# Env 源码导读：从会话到 GPU 归还

读 Env 代码时，先找三个决定发生在哪一层。**AgentLoopManager 决定把轨迹发给哪个节点的 worker，EnvRouter 决定给会话和命令多少资源，容器与节点服务把决定落实到进程和设备。** 同一条 Science 轨迹依次请求模型、执行适配命令、再次请求模型、执行评分，足以串起这三个决定。

第一次按第 1 至 5 节读。要理解代码写法，接着读第 6 至 8 节。第 9 至 11 节给出逐文件索引，覆盖 Env Service 包的 Python 和 C 源码、EnvWorker、环境接口、训练及任务接线。架构能力、实验对照和训练算法各有已有主文档。 [架构现状](01-Env架构_现状与完整执行流程.md) · [实验总览](../../experiments/01-实验总览_调度收益与证据范围.md) · [整个 PSRL 的训练源码入口](../../../psrl/07-源码阅读_从Science脚本到训练流程.md)

## 目录

- [1 从配置走到第一条轨迹](#1-从配置走到第一条轨迹)
- [2 同一条轨迹有两种资源寿命](#2-同一条轨迹有两种资源寿命)
  - [2.1 会话在哪个 unit 建立](#21-会话在哪个-unit-建立)
  - [2.2 下一条命令在哪张卡运行](#22-下一条命令在哪张卡运行)
  - [2.3 显存准入怎样算](#23-显存准入怎样算)
- [3 两个容器提供者共用什么](#3-两个容器提供者共用什么)
  - [3.1 编排接口与容器操作](#31-编排接口与容器操作)
  - [3.2 终端命令与受管 GPU 作业](#32-终端命令与受管-gpu-作业)
- [4 一条 GPU 命令怎样完成和归还](#4-一条-gpu-命令怎样完成和归还)
  - [4.1 从排队到返回结果](#41-从排队到返回结果)
  - [4.2 超时、取消和异常清理](#42-超时取消和异常清理)
- [5 独立池满后怎样用推理卡](#5-独立池满后怎样用推理卡)
- [6 可选执行方式与研究代码](#6-可选执行方式与研究代码)
- [7 从代码读设计和风格](#7-从代码读设计和风格)
  - [7.1 类型、策略与执行方式](#71-类型策略与执行方式)
  - [7.2 异步、状态和错误](#72-异步状态和错误)
  - [7.3 日常写法](#73-日常写法)
- [8 用现有测试练习追调用链](#8-用现有测试练习追调用链)
- [9 Env Service 逐文件索引](#9-env-service-逐文件索引)
  - [9.1 类型、连接、分派与账本](#91-类型连接分派与账本)
  - [9.2 GPU 调度、设备防护与遥测](#92-gpu-调度设备防护与遥测)
  - [9.3 容器、作业和并发执行](#93-容器作业和并发执行)
  - [9.4 训推借还、容器池和预测](#94-训推借还容器池和预测)
- [10 EnvWorker 与环境接口逐文件索引](#10-envworker-与环境接口逐文件索引)
- [11 上游训练、任务与实验入口](#11-上游训练任务与实验入口)
- [12 核对范围](#12-核对范围)

## 1 从配置走到第一条轨迹

统一用一条教学轨迹 A。它属于一组 Science 采样，在节点 N 上先运行 GPU 适配，询问策略模型如何验证，再运行 GPU 评分。轨迹 B 也在 N 的同一个独立环境卡池，等一张卡做自己的命令。先用 **显式开启 Env Service、Compose 提供者、direct 执行、Command 持卡** 跟踪 A。GPU 0 和 GPU 1 都在 N，属于同一个显式的命令池。第 5 节才在 N 增加已绑定的推理卡 GPU 2。命令内容、时间和资源数字均为教学假设。

下图把轨迹经过的进程和消息画在一起。SMG 是模型请求网关，EnvRouter 处理环境资源。沿 Agent 分出的两条路径往下读，可以看到命令执行和设备授权发生在哪个进程。

[![Science 轨迹的模型、环境和训练路径，以及路由器和本机执行的分工](../../../_static/img/env-code-flow.png)](../../../_static/img/env-code-flow.svg)

| 按这个顺序打开 | 读什么 |
|---|---|
| 训练启动 | `env_service.enable` 控制是否开服务，默认关闭。`units` 给出候选资源。Trainer 从配置或 Ray placement group 确定训推位置，创建 Router 并约束 agent worker 节点。 [配置](../../../../psrl/trainer/config/psrl/env_service.yaml#L6) · [创建 Router](../../../../psrl/trainer/ppo/ray_trainer.py) · [筛 worker 节点](../../../../psrl/trainer/ppo/ray_trainer.py) |
| 题目组分派 | AgentLoopManager 从任务数据的 `extra_info` 计算需求，拉取节点容量快照，按题目组选择 worker。同题的采样放在一起，分派会扣减快照的估计容量。快照会随其他请求变化，真正获准由后续租约返回。 [分派重试](../../../../psrl/workers/agent_loop/manager.py#L891) · [需求转换](../../../../psrl/workers/env_service/placement.py#L27) · [快照选点](../../../../psrl/workers/env_service/placement.py#L112) |
| Science 轨迹 | `SciAccelAgentLoop` 把一条轨迹交给 Harbor runner。runner 在节点 N 申请会话，等 `EnvLease` 返回后才准备容器与 agent 配置。模型请求通过会话接口，由网关（SMG）分发给 vLLM。 [Science AgentLoop](../../../../examples/sciaccel_rl/agent_loop.py#L112) · [会话接口](../../../../psrl/workers/agent_loop/loops/session_agent_loop.py) · [runner 申请会话](../../../../examples/sciaccel_rl/runner.py#L366) |
| 工具与评分 | Harbor 在容器中执行工具，runner 取评分和轨迹数据返回。训练器消费满足题目组和版本条件的批次。 [工具入口](../../../../examples/sciaccel_rl/agent.py#L104) · [评分及训练衔接](../../../psrl/07-源码阅读_从Science脚本到训练流程.md) |

**Ray Actor** 是独立进程里的有状态对象。读 `await router.try_admit.remote(...)` 时，调用进入 Router actor，资源账本在该 actor 中保留。Docker 命令和设备检查分别发生在启动容器的 worker 及同节点的 `EnvNodeService`。在这条 Science 路径上，Router 保存申请、租约与设备状态，命令文本和输出由执行端持有。 [客户端](../../../../psrl/workers/env_service/client.py#L159) · [Router 接口](../../../../psrl/workers/env_service/router.py) · [节点服务](../../../../psrl/workers/env_service/node.py#L21)

## 2 同一条轨迹有两种资源寿命

### 2.1 会话在哪个 unit 建立

`EnvUnit` 是配置声明的资源预算，包含节点、容器名额、CPU、主存、GPU 设备与显存。A 在节点 N 发起申请，`EnvDemand` 表示这一轨迹需要多少预算。任务入口还会把主容器、独立评分器和附属服务的主机资源纳入预算。获准后返回 `EnvLease`，其中的 `unit_id` 是会话的归属 unit，`lease_id` 供后续操作核对，客户端定期 heartbeat 延长租约。 [类型定义](../../../../psrl/workers/env_service/types.py#L24) · [容器预算](../../../../psrl/workers/env_service/harbor_resources.py#L74) · [租约心跳](../../../../psrl/workers/env_service/client.py#L35)

`EnvUnitLedger.try_admit` 先找符合节点及策略的 unit，再检查**空池能否容纳**和**现在能否容纳**。空池也放不下时返回 `reject`。当前满了时返回 `wait`，由客户端在等待时限内轮询。满足条件时返回 `granted`。相同 `session_id` 的重试返回已有租约，资源只扣一次。 [会话准入](../../../../psrl/workers/env_service/ledger.py#L113) · [容量检查](../../../../psrl/workers/env_service/ledger.py#L556) · [等待处理](../../../../psrl/workers/env_service/client.py#L159)

### 2.2 下一条命令在哪张卡运行

下面设每张卡一次准入一条命令，GPU 1 此前已有命令占到第 28 秒。A 的适配在第 20 秒结束，第 22 秒完成 GPU 归还。异步作业让 A 在结果就绪后先问模型，B 在第 22 秒获准用 GPU 0。第 30 秒 A 发出评分命令，GPU 0 仍由 B 使用，GPU 1 此时空闲。显式同机池允许 Router 把 A 的新命令放到 GPU 1。A 的工作目录仍在节点 N 的同一容器中，评分能读到适配产物。图从 A 第一条命令获准用卡时开始计时。

[![A 在一次会话中将 GPU 0 归还给 B，之后用同一容器在 GPU 1 上评分的教学时间线](../../../_static/img/env-code-lifetimes.png)](../../../_static/img/env-code-lifetimes.svg)

| 代码里看到的字段 | 对照图里发生的事 |
|---|---|
| `lease.unit_id` | A 的宿主账本一直在归属 unit。A 的 CPU、主存、容器与文件贯穿会话。 |
| `lease.gpu_candidate_unit_ids` | 创建会话时计算可选设备范围。直接执行的显式单卡池允许同一节点、兼容配置的 unit 进入候选。 |
| `CommandRequest.unit_id`、`ledger._gpu_allocations` | 记录 A **当前这条命令**的实际 GPU。A 评分选到 GPU 1 时这里变更，宿主租约仍记录原归属。 |
| `gpu_reservation` | Episode 在会话准入时保留 GPU 预算至清理。Command 在会话准入时主要扣主机资源，每条 GPU 命令独立准入、归还。Auto 按可信的执行能力声明及可选时长画像在准入时选定一种。 |

命令在显式本机池内按 FIFO 排队，队头本次检查独立卡、已借出的推理卡、常驻共享推理卡。每一类内部按配置选较低显存压力，或按 unit 顺序尝试首个可放的候选。每张卡还受配置的命令并发和显存约束。跨卡动作发生在两条命令之间，共用的是文件和任务状态。若算法需要保留上一条命令的活 CUDA 进程，Episode 持有覆盖这种工作方式。 [候选与分账](../../../../psrl/workers/env_service/ledger.py#L424) · [命令队列和选卡](../../../../psrl/workers/env_service/command_gpu.py) · [Auto 决策](../../../../psrl/workers/env_service/reservation_policy.py#L16)

### 2.3 显存准入怎样算

单独看 GPU 0 的账本教学算例。假设有效预算为 96 GiB，已有三条作业各预约 20 GiB，并各实际占用 14 GiB。设备测到 42 GiB，三条作业还各可能增加 6 GiB。因此已计账的占用为 `42 + 3 × (20 − 14) = 60 GiB`。第四条再预约 20 GiB 后共 80 GiB，容量允许它进入。卡上实际用量已经包括三条作业的 14 GiB，所以每份预约只补计还没使用的部分。

[![已测占用 42 GiB，三个已知租约各剩 6 GiB，下一条 20 GiB 可以准入](../../../_static/img/env-code-accounting.png)](../../../_static/img/env-code-accounting.svg)

归属信息缺失时，42 GiB 仍计入设备占用，三份承诺暂时按全额 `3 × 20 GiB` 计入，有效占用为 102 GiB。第四条需要等待。若某条已确认归属的作业用量已经超过自己的预约，它剩余的预约为 0，超出的实际用量继续计在设备读数中。这是 `max(0, 预约 − 已确认用量)` 的用途。实际命令准入还比较逐设备预算与物理容量，推理常驻共享额外留安全余量。 [显存公式](../../../../psrl/workers/env_service/gpu_memory.py#L9) · [命令级准入](../../../../psrl/workers/env_service/command_gpu.py)

## 3 两个容器提供者共用什么

### 3.1 编排接口与容器操作

Harbor 读取任务、运行 agent、执行 verifier 并收集结果。Science runner 通过 `harbor.environment_backend` 指定谁提供容器生命周期，通常先从任务配置定位这一项。**两个提供者都能走 EnvRouter 租约和共用的 `ManagedGpuExecution`**。打开 `start`、`_gpu_container_id`、`_exec_unreserved` 和 `stop`，可以直接看每个提供者如何兑现相同的接口。

| 提供者 | 启动、执行和清理路径 |
|---|---|
| `ManagedDockerEnvironment` | 继承 Harbor 的 Docker 提供者，由 Compose 管理服务集合。overlays 是本次租约生成的额外 Compose 配置，负责设备、资源和归属标签。查询主容器 ID 走本机 Docker API，按项目、服务及租约核对身份。 [Compose 提供者](../../../../psrl/workers/env_service/docker.py#L27) · [查询](../../../../psrl/workers/env_service/docker_api.py#L52) · [overlay](../../../../psrl/workers/env_service/overlay.py#L140) |
| `EnvWorkerEnvironment` | 适配 Harbor 接口，用本机 `EnvWorker` 创建沙箱，即装载任务环境和资源限制的容器。契约要求预建镜像、无网络和显式 bind 挂载，设备映射来自租约 overlay。原生 Worker 负责命令、文件搬运和销毁，适配器把结果转回 Harbor 接口。 [任务条件](../../../../psrl/workers/env_worker/harbor.py#L80) · [启动](../../../../psrl/workers/env_worker/harbor.py#L146) · [原生创建](../../../../psrl/workers/env_worker/worker.py#L224) |

`env_worker.enable` 还可启用传统的远程 Worker 池，`EnvWorkerManager` 管理 Ray Worker，`EnvWorkerCoordinator` 分配 sandbox。这里讨论的 Science 原生提供者持有本机 `EnvWorker` 实例，其会话准入由 EnvRouter 负责。看到这两个名字时，先追 `runner.py` 提供者参数或 `ray_trainer.py` 的 Worker 池启动项。 [传统池入口](../../../../psrl/trainer/ppo/ray_trainer.py) · [Science 提供者入口](../../../../examples/sciaccel_rl/runner.py#L349) · [容器后端专题](03-容器后端_EnvWorker与Harbor统一实现.md)

### 3.2 终端命令与受管 GPU 作业

A 可以用普通命令读取文件、编辑脚本。需要让 EnvRouter 逐条发放 GPU 权限时，A 要走 `exec_gpu` 或结构化的 `psrl-gpu` 工具。工具解析 JSON，`start` 提交作业并返回 `job_id`，`status` 查状态，`wait` 等输出或归还，`cancel` 取消，`telemetry` 查任务遥测。显式的 `exec_gpu` 调用先准入再执行，容器提供者真正启动子进程。 [工具动作分派](../../../../examples/sciaccel_rl/gpu_tools.py#L32) · [GPU 执行入口](../../../../psrl/workers/env_service/managed_execution.py#L56) · [作业管理](../../../../psrl/workers/env_service/gpu_jobs.py#L51)

原生提供者还有 `exec_shell` 走常驻 shell，工作目录和 shell 变量可以跨调用保留。`exec` 或受管 GPU 作业走进程执行接口，参数可以携带 cwd 和 env。**容器文件、shell 变量、GPU 进程里的模型是三个不同的存活范围。** A 评分时直接使用显式保存的适配文件，GPU 0 上的原 CUDA 进程已经退出。 [常驻 shell 接口](../../../../psrl/workers/env_worker/harbor.py#L228) · [独立进程入口](../../../../psrl/workers/env_worker/worker.py#L352) · [状态寿命专题](../02-资源与调度/07-状态复用_基线状态寿命与版本正确性.md)

## 4 一条 GPU 命令怎样完成和归还

### 4.1 从排队到返回结果

以 A 的第一条命令为例，下图标出请求、进程与设备权利的对应关系。代码里的 `epoch` 是同一租约下递增的命令代号，节点用它确认当前请求及归还属于同一轮。

[![从 CommandRequest 获准到节点确认物理归还，返回输出和释放预算的先后](../../../_static/img/env-code-return.png)](../../../_static/img/env-code-return.svg)

1. `GpuExecutionBackend.execute` 生成请求记录，在同一准入截止时间下拿本地锁、等待旧归还、查询所属容器、向 Router 申请 GPU。
2. `GpuCommandScheduler._grant` 读取节点的当次显存和归属样本，确认预算后记录 `enabling`，再让节点许可设备。节点核对租约标签、容器状态、epoch 与设备映射。成功回执后，Scheduler 设置 `active` 并返回被选 GPU 的信息。
3. 提供者运行命令。显式单卡池通过实际设备 UUID 设置 `CUDA_VISIBLE_DEVICES`，节点侧的设备 cgroup 同时限制实际设备访问。cgroup 是 Linux 给一组进程施加资源或访问规则的机制。
4. 结果就绪后进入 `returning`。节点阻止新打开设备，检查已有设备句柄及 CUDA 进程。节点确认安全后 Router 才将预约退回，命令状态到 `completed`。开启归还重叠时，调用方可以先处理输出，下一条命令仍等上一条归还。 [执行阶段](../../../../psrl/workers/env_service/gpu_execution.py#L154) · [分配与状态](../../../../psrl/workers/env_service/command_gpu.py) · [节点权限](../../../../psrl/workers/env_service/command_gpu_node.py#L206) · [物理回收](../../../../psrl/workers/env_service/command_gpu_node.py#L233)

### 4.2 超时、取消和异常清理

在当前 direct 执行中，`wait_timeout_sec` 覆盖本地队列到 GPU 获准，`timeout_sec` 从获准后进入 `command_execution` 时开始。程序导入与模型加载也在命令执行时间里。阶段记录会保存 `container_lookup`、`gpu_admission`、`command_execution` 等名字及耗时，便于区分“等待名额”和“拿到卡但命令返回晚”。历史两条超时留下了适配文件，驱动未收到成功返回，正好显示产物写完和命令完成是两个事件。 [超时类型与记录](../../../../psrl/workers/env_service/gpu_execution.py#L13) · [历史超时复盘](../../experiments/12-研究报告_PSRL环境GPU调度的设计与评估.md#a1-首次超时与完整补跑)

取消时，执行层把清理交给一个有归属的任务，使用 `asyncio.shield`，避免等待者取消时一起取消物理回收。Router 确认归还前保留对应预算，状态不明确时进入 `quarantined`（隔离）。会话停止还会结束所属作业、移除容器、归还宿主租约。两种提供者共用的收尾函数在确认 GPU 归还失败时仍尝试删除容器，并保留原异常。租约心跳过期会进入节点回收流程，只有收到对应清理确认才解除相关冻结。 [取消清理](../../../../psrl/workers/env_service/gpu_execution.py#L211) · [命令归还任务](../../../../psrl/workers/env_service/command_gpu.py) · [提供者收尾](../../../../psrl/workers/env_service/managed_execution.py) · [租约回收](../../../../psrl/workers/env_service/ledger.py#L249)

## 5 独立池满后怎样用推理卡

沿用节点 N 和轨迹 A、B。假设 B 仍用 GPU 0，A 正在 GPU 1 做评分，队后还有环境命令。若 GPU 2 已通过 `shared_rollout_replica_rank` 绑定推理副本，Router 才能检查它。先看**常驻共享**，也就是模型继续提供推理，命令只使用安全余量。模型服务器登记共享占用，环境节点仍核对显存。模型启停和同步也通过同一门禁判断能否执行。 [共享门禁](../../../../psrl/workers/gen/gpu_handoff.py) · [准入顺序](../../../../psrl/workers/env_service/command_gpu.py)

下图接着看**整卡借出**。假设可选控制器开启，推理持续低负载、环境有压力，且还留有可服务的其他副本。重叠交接让 GPU 2 上已获准的环境命令在副本退场时继续。通过节点显存核验后，Router 按借出容量接收新环境命令。

[![推理卡常驻共享、排空与核验后开放更大环境容量，回收后发布新版本](../../../_static/img/env-code-sharing.png)](../../../_static/img/env-code-sharing.svg)

| 此时谁决定 | 具体代码 |
|---|---|
| 控制器何时发起借出或恢复 | `EnvPartitionMixin` 读网关状态、新鲜的副本请求数、环境积压和策略版本，交给阈值策略。借出负责暂停该副本转发、排空请求、休眠。恢复负责关闭新环境准入、等待物理归还、唤醒、拉取当前权重、发布版本并恢复路由。 [控制循环](../../../../psrl/workers/gen/rollout_coordination/env_partition.py) · [借出](../../../../psrl/workers/gen/rollout_coordination/env_partition.py) · [恢复](../../../../psrl/workers/gen/rollout_coordination/env_partition.py) |
| 谁确认 GPU 真的空出来 | EnvRouter 请求节点同时采集用量与环境归属。设备总用量扣掉已确认的环境用量后，剩余值需要低于配置阈值。核验通过后才公布 `borrowed`。 [休眠显存核验](../../../../psrl/workers/env_service/router.py) |
| 权重同步与环境命令怎样协调 | `GpuControlGate` 管理模型操作与共享命令的并发关系。显式启用同步重叠时，还需受支持的 NIXL CPU 权重路径和显存预算。模型自己的读写与路由仍由同步协议协调。 [门禁](../../../../psrl/workers/gen/gpu_handoff.py#L10) · [共享与同步参数](../../../../psrl/trainer/config/psrl/env_service.yaml#L109) |

另外还有按单个会话切换 `env` 和 `rollout` 阶段的专用借卡路径，配置用 `rollout_replica_rank`。从 `GpuLendingBinding` 读阶段序号、租约以及恢复基线。这条路径和按负载调整推理副本数量的控制器各有入口。 [按阶段借还](../../../../psrl/workers/env_service/lending.py#L7) · [两种借还协议](../02-资源与调度/06-训推借卡_Rollout睡眠与归还协议.md)

## 6 可选执行方式与研究代码

回到 A 的适配命令。有几条路径仍使用 GPU，但改变了执行的粒度、进程的准备方式或资源的复用范围。先辨认实验使用的入口，再读对应实现。

| 路径 | A 的操作怎样变化 | 接线状态 |
|---|---|---|
| Direct 的后台作业 | `start_gpu_job` 给 A 返回编号，A 可以先做别的操作，后面按编号等结果和归还。普通 direct 的同会话 GPU 执行仍受串行锁保护。 | 受管 GPU 执行入口可用。 [作业管理器](../../../../psrl/workers/env_service/gpu_jobs.py#L51) |
| MPS | Multi-Process Service 是 NVIDIA 的多进程 CUDA 执行服务。显式 MPS unit 下，节点侧 `MpsDomain` 独立接收作业，按声明预算、并发上限和实际观测准入，记录每个 job 的进程和回收结果。 | 独立可选后端。读 `ManagedGpuExecution._execute_mps_job` 后读节点的 `admit` 与 `cleanup`。 [MPS 分支](../../../../psrl/workers/env_service/managed_execution.py) · [节点准入](../../../../psrl/workers/env_service/parallel_gpu.py#L208) · [实现专题](../02-资源与调度/04-GPU并行_MPS执行后端.md) |
| CPU 先准备 | A 的 Python 模块先通过 `prepare(payload)` 在容器里准备数据，准备好才申请 GPU，已经准备的进程在授权后执行 GPU 阶段。 | 合作式 `exec_gpu_prepared` 接口。任务需要按接口明确拆分步骤。 [准备入口](../../../../psrl/workers/env_service/prepared_gpu.py#L24) · [容器里的握手](../../../../psrl/workers/env_service/prepared_gpu_process.py#L44) |
| 容器池与命令级复用 | 可复用 slot 预先准备容器。`CommandToolPool` 对同一任务串行执行。A 等模型时归还 slot，B 可借用，A 的产物由任务自己的目录和校验契约保留。 | 当前工作树的 Science 专用实验入口。普通 Harbor runner 按单条轨迹创建环境，池化由实验接线选择。 [资源池实现与 Science 接线](03-容器后端_EnvWorker与Harbor统一实现.md) |
| 热卡等待与冷卡重建 | 若 A 的下一条评分可以使用已加载模型，候选动作是等保留模型的卡，或在另一张卡重新准备。预测只在进度与成本画像可信时参与选择。 | 有单独的预测、决策和受管执行器。普通 EnvRouter 命令队列仍按容量与放置策略准入。 [研究执行链](../02-资源与调度/09-动态放置_热卡等待与冷卡重建代码.md) |
| 轻量 GPU 控制连接 | Trainer 传递副本控制端点描述，Router 通过 `ControlClient` 访问有限的控制方法。调用外形仍是 `await client.method.remote(...)`，传输由 JSON 和 gRPC 完成。 | 当前工作树已接到 Trainer、Router 和推理控制入口。核对配置、预连接及模型就绪后的激活。 [绑定准备](../../../../psrl/trainer/ppo/ray_trainer.py) · [Router 准备和激活](../../../../psrl/workers/env_service/router.py) |

## 7 从代码读设计和风格

### 7.1 类型、策略与执行方式

读 `types.py` 时，先画出“配置 → 请求 → 租约”。`EnvUnit` 和 `EnvDemand` 用 `dataclass` 表示成有名字的字段，验证与默认值靠近定义。节点声明固定，`EnvLease` 的心跳和活动状态随运行变化，`Admission` 把能否获准、租约和原因一起返回。这个分法让代码自然表达出“目录里的配置”和“当前在运行的东西”各是什么。 [配置类型](../../../../psrl/workers/env_service/types.py#L24) · [需求类型](../../../../psrl/workers/env_service/types.py#L211) · [租约及准入结果](../../../../psrl/workers/env_service/types.py#L266)

`ManagedGpuExecution` 是提供者复用的 mixin，即一组由不同类共享的方法。`GpuExecutionBackend` 调用统一的 `acquire`、`finish`、`cancel`，Episode 和 Command 各实现自己的持有协议。添加一个容器提供者时，按现有约定实现“查询所属容器、运行进程、确认删除”，即可复用作业执行和归还。同样，比较两种持卡策略时，先读它们在这三个方法中有哪些实际动作。 [共用执行接口](../../../../psrl/workers/env_service/managed_execution.py#L17) · [持卡策略](../../../../psrl/workers/env_service/gpu_execution.py#L53)

### 7.2 异步、状态和错误

用这一小段改写的伪代码对照 `GpuExecutionBackend.execute`。其中 `owner` 是容器 ID，`record` 保存本次请求身份，`deadline` 是同一个准入截止时刻。

```python
async with asyncio.timeout_at(deadline):
    owner = await container_id()
    await policy.acquire(owner, record, tag)

async with asyncio.timeout(timeout_sec):
    output = await run()

await policy.finish(record, overlap_return)
```

这里省略了锁、阶段记录、作业状态更新和异常分支。第一段是拿卡前的等待预算，第二段是拿卡后的执行预算，第三段协调归还。真实实现还要在超时或取消时接手清理。代码把一段等待写成 `await`，当前协程让出执行机会，其他协程此时可能读写同一个 actor 的状态。因此要跟着锁和校验读每一次跨进程等待。 [实际执行函数](../../../../psrl/workers/env_service/gpu_execution.py#L154)

代码里的三种保护可以沿 A 的请求验证。

| 写法 | 读懂它能解释什么 |
|---|---|
| 稳定标识、重复请求复用 | `session_id` 对应一个会话租约，同一 `request_id` 查询相同命令，重复调用不会再扣一份预算。 |
| 锁、epoch 与回执 | 共享单卡池的锁围住选择和准入，节点锁保护具体租约的设备状态。旧 epoch 的归还无法撤掉下一轮授权。 |
| 状态机、所有权和 `finally` | `returning` 仍算占用。确认物理归还才让下一条进入。异常时所有者继续清理，记录已完成阶段与失败位置。 |

[会话幂等](../../../../psrl/workers/env_service/ledger.py#L146) · [命令身份和选择](../../../../psrl/workers/env_service/command_gpu.py) · [节点归还校验](../../../../psrl/workers/env_service/command_gpu_node.py#L233)

### 7.3 日常写法

- 配置键、状态名、RPC 方法名按协议精确拼写。例如 `"returning"` 是程序要比较的值。人读的日志、错误和注释使用完整英语句子。含糊动态值在适用时用 `!r` 保留原始表示。 [项目编码规范](../../../../.claude/coding-style.md)
- 名字首先写动作和对象，例如 `acquire_gpu_command`、`revoke_gpu_command`、`acknowledge_reaped`。短注释补充对应的约束，比如为什么撤销设备访问后仍要检查正在运行的进程。用 `_grant` 读内部步骤，用 Router 上的公开方法读外部契约。 [命令 Router 接口](../../../../psrl/workers/env_service/router.py) · [执行与仲裁](../../../../psrl/workers/env_service/command_gpu.py)
- 保持纯逻辑可单独运行。`accounted_gpu_memory_mb` 只算数，账本可注入时钟，分派器只接收节点快照。Ray、Docker API 和设备读取各在有现成调用方的一侧。用同样的输入即可复现准入判断。 [显存算法](../../../../psrl/workers/env_service/gpu_memory.py#L9) · [账本初始化](../../../../psrl/workers/env_service/ledger.py#L66) · [快照分派器](../../../../psrl/workers/env_service/placement.py#L70)
- 热路径与依赖加载分别看。包入口导出的类型和账本可以在 CPU 导入。客户端在需要时解析 Ray actor。工作树中的 GPU 控制连接传递普通数据，收发端各自在自己的进程加载依赖。 [包入口](../../../../psrl/workers/env_service/__init__.py) · [客户端](../../../../psrl/workers/env_service/client.py#L87)

## 8 用现有测试练习追调用链

激活项目环境，从仓库根目录运行容量小例子。脚本用模拟显存样本调用真实账本。先预测第四条作业的结果，再看输出。

```bash
PYTHONPATH=. python docs/env-worker-deep-dive/env-service-verification/scripts/explain_unit_capacity.py
```

第 2.3 节的 96 GiB 算例对应两组输出。已知归属时三条作业计 60 GiB，第四条 `granted`。缺少归属时计 102 GiB，第四条 `wait`。`quota_24_gib` 额外演示预算限制只能容纳一个 20 GiB 预约。脚本最后模拟清理确认，验证等待者可以进入。 [教学脚本](../../env-service-verification/scripts/explain_unit_capacity.py#L13)

| 想沿代码核对什么 | 从测试的断言倒着看 |
|---|---|
| 同一会话重复申请扣几次 | `test_admitting_the_same_session_twice_returns_the_same_lease`，比较租约 ID 与账本。 [会话测试](../../../../tests/env_service/test_ledger.py#L135) |
| 同一容器下一条命令能否换卡 | `test_next_command_moves_without_changing_host_charges_or_workspace_binding`，看宿主归属和实际 GPU 的记录。 [选卡测试](../../../../tests/env_service/test_command_placement.py#L94) |
| 首条命令还卡慢时，第二条怎么等 | 查看本地等待超时、命令阶段计时和归还测试。 [执行测试](../../../../tests/env_service/test_gpu_execution.py#L70) · [同池防止抢跑](../../../../tests/env_service/test_command_placement.py#L122) |
| 归还失败以后容器怎样处理 | 测试替身让 GPU 归还失败，检查两种提供者仍尝试删除，并保留首因。 [清理回归](../../../../tests/env_service/test_provider_stop_failure.py#L16) |

本次实际运行了该容量例子和上述主线的五个测试文件，共 85 项 CPU 回归通过。测试使用模拟遥测及容器替身，验证的是资源决策和执行协议。真实训练和物理借还的证据由各实验报告维护。

## 9 Env Service 逐文件索引

本节按包内所有源码逐项给出入口和职责。涉及当前工作树新文件的条目会写明本地路径。阅读时可以在文件内搜索表中给出的类或函数。

### 9.1 类型、连接、分派与账本

| 文件 | 从哪里开始，负责什么 |
|---|---|
| [__init__.py](../../../../psrl/workers/env_service/__init__.py) | 导出 Ray 无关的账本和类型，是包的轻量入口。 |
| [types.py](../../../../psrl/workers/env_service/types.py#L24) | `EnvUnit`、`EnvDemand`、`EnvLease`、`Admission` 及容量快照。 |
| [config_check.py](../../../../psrl/workers/env_service/config_check.py#L16) | `validate_env_service_config` 核对配置形状、取值及 unit 约束。 |
| [node_policy.py](../../../../psrl/workers/env_service/node_policy.py#L50) | `NodeRules` 管节点许可和优先级，另从 worker group 提取节点与设备位置。 |
| [router_contract.py](../../../../psrl/workers/env_service/router_contract.py#L10) | 把不可变配置做成可比较契约，供同名 Router 复用时核对。 |
| [router.py](../../../../psrl/workers/env_service/router.py#L33) | `EnvRouterCore` 保存协调状态，连接账本、命令调度、节点服务和模型控制。 |
| [client.py](../../../../psrl/workers/env_service/client.py#L159) | 节点亲和、准入轮询、取消等待与租约心跳。 |
| [placement.py](../../../../psrl/workers/env_service/placement.py#L70) | `EnvAwareDispatcher` 用节点容量快照分配题目组。 |
| [ledger.py](../../../../psrl/workers/env_service/ledger.py#L113) | `try_admit` 会话准入。再读过期回收和宿主、GPU 两套位置记录。 |
| [health.py](../../../../psrl/workers/env_service/health.py#L7) | 记录节点成功、失败与待确认清理，控制是否继续接任务。 |
| [reservation_policy.py](../../../../psrl/workers/env_service/reservation_policy.py#L16) | 把显式模式或 Auto 所用的执行能力和预测转换为单个租约的持有决定。 |

### 9.2 GPU 调度、设备防护与遥测

| 文件 | 从哪里开始，负责什么 |
|---|---|
| [command_gpu.py](../../../../psrl/workers/env_service/command_gpu.py) | 排队、选卡、准入、下发权限、确认归还。 |
| [command_gpu_node.py](../../../../psrl/workers/env_service/command_gpu_node.py#L115) | 以容器标签和命令 epoch 为依据，改变实际设备访问，确认归还。 |
| [node.py](../../../../psrl/workers/env_service/node.py#L21) | `EnvNodeService` 是本节点的遥测、租约回收与 GPU 命令执行协调入口。 |
| [gpu_memory.py](../../../../psrl/workers/env_service/gpu_memory.py#L9) | 设备实占加每份预约的未使用部分。 |
| [episode_memory.py](../../../../psrl/workers/env_service/episode_memory.py#L38) | 对 Episode 当前容器集合核对同次设备采样对应的归属。 |
| [probe.py](../../../../psrl/workers/env_service/probe.py#L43) | `NvmlProbe` 读设备身份、显存和进程，另有有界的设备遥测入口。 |
| [task_telemetry.py](../../../../psrl/workers/env_service/task_telemetry.py#L73) | 用所属进程过滤设备采样，记录任务级活动和归属缺失。 |
| [resource_telemetry.py](../../../../psrl/workers/env_service/resource_telemetry.py#L24) | 查容器实际 CPU 和主存用量，供观察与诊断。 |
| [process_identity.py](../../../../psrl/workers/env_service/process_identity.py#L8) | 依据进程号、出生身份与归属核对进程，提供 procfs 后端和身份后端入口。 |
| [bpf_identity.py](../../../../psrl/workers/env_service/bpf_identity.py#L46) | 可选 eBPF 身份后端，注册容器所属 cgroup，读取内核事件维护的身份记录。 |
| [bpf_layout.py](../../../../psrl/workers/env_service/bpf_layout.py#L7) | 从内核 BTF 类型信息读取 eBPF 需要的字段布局。 |
| [bpf_identity.bpf.c](../../../../psrl/workers/env_service/bpf_identity.bpf.c#L76) | 内核侧维护进程身份，响应进程创建、执行、退出及归属变化。 |
| [job_fence.py](../../../../psrl/workers/env_service/job_fence.py#L11) | 对 MPS 作业使用独立受管进程组及设备边界，提供清理与身份定位。 |

### 9.3 容器、作业和并发执行

| 文件 | 从哪里开始，负责什么 |
|---|---|
| [harbor_resources.py](../../../../psrl/workers/env_service/harbor_resources.py#L22) | 把任务声明、评分器和 sidecar 转成 Env 需求。Sidecar 是随主容器启动的辅助服务。 |
| [container_budget.py](../../../../psrl/workers/env_service/container_budget.py#L7) | 表达整套容器的额度，并生成不同服务的限制。 |
| [overlay.py](../../../../psrl/workers/env_service/overlay.py#L140) | 把租约翻译成设备、驱动库、环境变量和容器资源配置。 |
| [docker.py](../../../../psrl/workers/env_service/docker.py#L27) | 受管的 Harbor Compose 提供者。 |
| [docker_api.py](../../../../psrl/workers/env_service/docker_api.py#L52) | 有时限的本机 Docker API 查询，含主容器身份核对、探活和资源查询。 |
| [managed_execution.py](../../../../psrl/workers/env_service/managed_execution.py#L17) | 两个提供者共用的 GPU 接口、job 管理、direct/MPS 分发与关闭。 |
| [gpu_execution.py](../../../../psrl/workers/env_service/gpu_execution.py#L135) | Direct 执行的策略适配、排队、限时、输出、归还和错误阶段。 |
| [gpu_jobs.py](../../../../psrl/workers/env_service/gpu_jobs.py#L51) | 有界的单作业记录，允许提交、查询、等待、取消。 |
| [gpu_job_process.py](../../../../psrl/workers/env_service/gpu_job_process.py#L12) | 在容器内启动与取消指定进程组，检查进程出生身份。 |
| [prepared_gpu.py](../../../../psrl/workers/env_service/prepared_gpu.py#L24) | 将合作式 CPU 准备和 GPU 执行接入受管容器。 |
| [prepared_gpu_process.py](../../../../psrl/workers/env_service/prepared_gpu_process.py#L44) | 容器内的准备、就绪、激活和终止握手。 |
| [mps.py](../../../../psrl/workers/env_service/mps.py#L93) | MPS 控制通道与客户端身份核验。 |
| [parallel_gpu.py](../../../../psrl/workers/env_service/parallel_gpu.py#L29) | 单卡 MPS 域的注册、多个作业准入、执行与物理回收。 |

### 9.4 训推借还、容器池和预测

| 文件 | 从哪里开始，负责什么 |
|---|---|
| [lending.py](../../../../psrl/workers/env_service/lending.py#L7) | 单会话切换环境与推理阶段的租约协议。 |
| [lending_node.py](../../../../psrl/workers/env_service/lending_node.py#L38) | 节点侧检查基线显存，暂停、恢复及清理租约容器。 |
| [elastic_partition.py](../../../../psrl/workers/env_service/elastic_partition.py#L24) | 组件实验使用的角色调整控制器。完整训练的控制循环从 RolloutCoordinator 的 `EnvPartitionMixin` 进入。 |
| `control_rpc.py`（本地 Env Service 目录） | `ControlService`、`ControlClient` 负责基于 gRPC 的副本控制接口。端点建立于实际所有者进程。 |
| `environment_pool.py`（本地 Env Service 目录） | `EnvironmentPool.session` 管池借还，`ManagedEnvironmentSlot` 管长期环境租约与重置。 |
| `command_tool_pool.py`（本地 Env Service 目录） | `CommandToolPool.run` 将一次命令放进可用 slot，同任务命令共用一个串行顺序。 |
| [reuse_prediction.py](../../../../psrl/workers/env_service/reuse_prediction.py#L67) | 用版本匹配的历史观测预测保留与归还的代价，服务可选持卡决策。 |
| [command_prediction.py](../../../../psrl/workers/env_service/command_prediction.py#L155) | 用任务键、固定步数及可信进度验证命令时长预测。 |
| [step_predictor.py](../../../../psrl/workers/env_service/step_predictor.py#L33) | 根据完成的进度块估计固定步数任务的剩余时间。 |
| [warm_placement.py](../../../../psrl/workers/env_service/warm_placement.py#L10) | 表达时间区间和热卡等待、冷卡重建的成本。 |
| [warm_dispatch.py](../../../../psrl/workers/env_service/warm_dispatch.py#L226) | 对共享模型的串行队列做放置选择，输出候选与成本。 |
| [predictive_scheduler.py](../../../../psrl/workers/env_service/predictive_scheduler.py#L172) | 按配置核对画像、进度和资源快照后使用预测，否则走安全的决策路径。 |
| [managed_command.py](../../../../psrl/workers/env_service/managed_command.py#L84) | 结构化执行研究入口，管理每设备队列、可取消任务、进度与提供者回调。 |

## 10 EnvWorker 与环境接口逐文件索引

EnvWorker 处理容器和进程。外部任务环境类提供任务语义，例如“重置一道题”“把 agent 动作交给工具”。两层在同一个调用链中都有名为 `exec` 或 `step` 的入口，读代码时先定位对象的类。

| 文件 | 从哪里开始，负责什么 |
|---|---|
| [env_worker/__init__.py](../../../../psrl/workers/env_worker/__init__.py) | 对外导出 Worker、Manager、沙箱接口及辅助类型。 |
| [env_worker/manager.py](../../../../psrl/workers/env_worker/manager.py#L49) | 创建传统远程 Worker 池和 Coordinator，管理它们的关闭。 |
| [env_worker/coordinator.py](../../../../psrl/workers/env_worker/coordinator.py#L203) | 池内分配沙箱、跟踪名额、确认释放，另有 `SandboxHandle` 与心跳。 |
| [env_worker/harbor.py](../../../../psrl/workers/env_worker/harbor.py#L19) | 把原生 Worker 适配为 Harbor 提供者。 |
| [env_worker/worker.py](../../../../psrl/workers/env_worker/worker.py#L158) | 创建、执行、搬运文件、评分和销毁，`ContainerShell` 管常驻终端。 |
| [env_worker/sandbox.py](../../../../psrl/workers/env_worker/sandbox.py#L41) | 定义沙箱和命令结果，按资源、隔离和设备参数生成容器启动参数。 |
| [env_worker/process.py](../../../../psrl/workers/env_worker/process.py#L17) | 有时限和输出上限的子进程执行。 |
| [env_worker/shell.py](../../../../psrl/workers/env_worker/shell.py#L22) | 通过每条命令的结束标记解析持久 shell 的输出和退出码。 |
| [env_worker/isolated_code.py](../../../../psrl/workers/env_worker/isolated_code.py#L135) | 评分器的独立候选执行路径，限制输出、保留所属进程清理。 |
| [environments/__init__.py](../../../../psrl/environments/__init__.py) | 环境接口包入口。 |
| [environments/base.py](../../../../psrl/environments/base.py#L21) | 环境基类与 `reset`、`step`、`close` 协议。 |
| [environments/tool_env.py](../../../../psrl/environments/tool_env.py#L22) | 通用工具交互、结果回填与会话清理。 |
| [environments/mlgym_env.py](../../../../psrl/environments/mlgym_env.py#L285) | MLGym 的环境和远程 shell 接入。 |
| [environments/mini_swe_env.py](../../../../psrl/environments/mini_swe_env.py#L40) | MiniSWE 的任务重置、工作区和结果收集。 |

## 11 上游训练、任务与实验入口

| 想查的入口 | 对应代码及后续阅读 |
|---|---|
| 默认配置与初始化 | 从 `main_ppo.py` 进入 Trainer，确认 `env_service.yaml` 的开关和 units。老 Worker 池的入口在 `env_worker.yaml`。 [训练入口](../../../../psrl/trainer/main_ppo.py) · [Env Service 配置](../../../../psrl/trainer/config/psrl/env_service.yaml#L6) · [EnvWorker 配置](../../../../psrl/trainer/config/psrl/env_worker.yaml) |
| 轨迹分派和会话 | `AgentLoopManager` 选 worker，`SessionAgentLoop` 管模型会话与数据收集。 [分派](../../../../psrl/workers/agent_loop/manager.py#L891) · [会话](../../../../psrl/workers/agent_loop/loops/session_agent_loop.py) |
| Science 的一条轨迹 | 依次打开 Science AgentLoop、runner、终端接线及结构化 GPU 工具。 [AgentLoop](../../../../examples/sciaccel_rl/agent_loop.py#L112) · [runner](../../../../examples/sciaccel_rl/runner.py#L275) · [终端命令](../../../../examples/sciaccel_rl/agent.py#L104) · [GPU 工具](../../../../examples/sciaccel_rl/gpu_tools.py#L32) |
| 其他任务如何进入 | 公共 GPU benchmark 可从统一的 GPU benchmark AgentLoop 调用 Harbor。AIRS 等任务还有各自的环境入口和 grader。 [公共 GPU 任务入口](../../../../examples/gpu_benchmarks/agent_loop.py) · [AIRS MLGym runner](../../../../examples/airs_bench/runner.py#L137) · [任务导航](../03-任务接入/README.md) |
| 共享与整卡调度 | Trainer 解析副本配置，Coordinator 管真实负载和角色，vLLM server 管权重、休眠与设备操作门禁。 [训练绑定](../../../../psrl/trainer/ppo/ray_trainer.py) · [协调入口](../../../../psrl/workers/gen/rollout_coordination/coordinator.py) · [角色控制](../../../../psrl/workers/gen/rollout_coordination/env_partition.py) · [推理控制](../../../../psrl/workers/gen/gpu_handoff.py#L104) · [模型休眠](../../../../psrl/workers/gen/vllm_async_server.py) |
| 启动与异常排查 | 查启动配置、Ray 节点、当前容器归属及 timeout 阶段。 [工程审查](06-工程审查_待修复问题与优先级.md) · [集群运行指南](../../../psrl/psrl-run-guide/02-集群预检_依赖地址与GPU资源核验.md) |
| 实验及研究控制器 | 实验脚本、冻结代码和报告按各自的结果入口查看，若想复现一条策略，先查报告中对应代码快照。 [验证脚本导航](../../env-service-verification/scripts/README.md) · [研究提案导航](../../research-proposals/README.md) |

## 12 核对范围

2026-12-07 核对 `psrl/` 的 `main` 工作树，以 `167f4cd` 为已提交基准。本文列出 50 个 Env Service 源文件、9 个 EnvWorker 源文件及 5 个任务环境接口文件，并补充上游直接接线。`control_rpc.py`、`environment_pool.py`、`command_tool_pool.py` 对应核对时工作树中的新文件。涉及 GPU 控制和容器池的文字按当时本地实现描述。跟读时先用类与函数名定位，链接行号对应核对时的调用路径。

本文用 CPU 示意和现有回归验证阅读路径。实机运行状态、集群容量及训练耗时以对应实验记录为准。图的源文件和生成方法见[配图入口](../../../_static/img/README.md)。
