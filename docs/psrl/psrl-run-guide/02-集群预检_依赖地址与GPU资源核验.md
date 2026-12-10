# 集群预检：依赖地址与GPU资源核验

> **核心结论**：运行前固定验收目标、预算、源码依赖和实际节点；运行中区分监控故障与训练故障；结束后核实物理资源释放。2026-10-18 补充真实 science 对照复盘：占位要衔接实际任务，账本正确不等于性能更好，历史机器状态不能当作当前保证。

运行入口维护可复用检查，固定日期的故障与节点状态放在对应历史记录。新实验和修复后重试，先读[连续失败复盘与启动检查](#171-近期连续失败暴露的启动检查缺口)，再按具体问题进入第16节；Docker专项记录已独立成篇。

2026-11-16 整理文档与源码入口，未启动服务、训练或现场节点检查。第 16–20 节的实测与修复状态使用原记录日期。

[返回专题索引](01-PSRL运行_准备启动与监控.md)

运行前先完成本文对应的检查；文中的历史地址、依赖和机器状态需要重新核对。

## 目录

- [开跑前先完成这五项](#开跑前先完成这五项)
- [共享 conda env 里 `pip install -e` 是全局的：为什么日志/checkpoint 会悄悄跑到别人的目录下](#共享-conda-env-里-pip-install-e-是全局的为什么日志checkpoint-会悄悄跑到别人的目录下)
  - [一句话结论](#一句话结论)
  - [背景：`pip install -e` 为什么是"全局单一状态"](#背景pip-install-e-为什么是全局单一状态)
  - [排查过程](#排查过程)
  - [解决方案：临时 vs. 根治](#解决方案临时-vs-根治)
  - [记忆点](#记忆点)
- [集群踩坑总表与最小复现（2026-10-13）](#集群踩坑总表与最小复现2026-10-13)
  - [16.1 本次真正检查了什么](#161-本次真正检查了什么)
  - [16.2 环境激活与源码来源：命令没错，跑的却是另一份代码](#162-环境激活与源码来源命令没错跑的却是另一份代码)
  - [16.3 多网卡 IP：`hostname -I` 第一个地址不等于 Ray 节点地址](#163-多网卡-iphostname-i-第一个地址不等于-ray-节点地址)
  - [16.4 Ray：隔离了临时目录，子进程仍可能加入旧集群](#164-ray隔离了临时目录子进程仍可能加入旧集群)
  - [16.5 临时路径过长，以及共享文件系统不适合放运行时 socket](#165-临时路径过长以及共享文件系统不适合放运行时-socket)
  - [16.6 Docker：socket 文件存在，不代表服务存活](#166-dockersocket-文件存在不代表服务存活)
    - [2026-11-30 节点复检与选址](#2026-11-30节点复检与选址)
  - [16.7 GPU 身份和远程遥测：申请的卡、监控的卡、挂载的卡必须是同一张](#167-gpu-身份和远程遥测申请的卡监控的卡挂载的卡必须是同一张)
  - [16.8 清理：租约账本归零，不等于容器已经退出](#168-清理租约账本归零不等于容器已经退出)
  - [16.9 Parquet：JSON 字符串与真正的字典不是一种数据类型](#169-parquetjson-字符串与真正的字典不是一种数据类型)
  - [16.10 上下文越界与训练 OOM：两个不同阶段，分别算预算](#1610-上下文越界与训练-oom两个不同阶段分别算预算)
  - [16.11 张量形状：为什么只有加载补丁依赖才真正修好](#1611-张量形状为什么只有加载补丁依赖才真正修好)
  - [16.12 全零 mask 与无限补采：有轨迹也可能没有可训练 token](#1612-全零-mask-与无限补采有轨迹也可能没有可训练-token)
  - [16.13 不报错也会浪费算力：奖励基线、指标与验收边界](#1613-不报错也会浪费算力奖励基线指标与验收边界)
  - [16.14 下次怎么最快执行检查](#1614-下次怎么最快执行检查)
  - [16.15 短响应验证先核奖励配置](#1615-短响应验证先核奖励配置)
  - [16.16 独立 Ray 不等于物理 GPU 独占](#1616-独立-ray-不等于物理-gpu-独占)
- [17. Science 训练复盘与下次执行规则](#17-science-训练复盘与下次执行规则)
  - [17.1 近期连续失败暴露的启动检查缺口](#171-近期连续失败暴露的启动检查缺口)
- [18. 跨任务池压力实验与事件循环归属](#18-跨任务池压力实验与事件循环归属)
- [19. 本机 Docker 挂起原因排查（2026-10-20）](#19-本机-docker-挂起原因排查2026-10-20)
- [20. Docker 恢复尝试与 inode 补充（2026-10-20）](#20-docker-恢复尝试与-inode-补充2026-10-20)

## 开跑前先完成这五项

| 顺序 | 要确认什么 | 最小证据 |
|---|---|---|
| 1 | 本次到底验证什么 | 一句话目标、时间/资源/步骤上限与停止条件 |
| 2 | 实际跑哪份程序 | driver 与 worker 的 PSRL、veRL、TransferQueue 导入路径和版本 |
| 3 | 实际用哪台机器哪张卡 | 路由源地址、Ray 节点地址、GPU UUID 与占用 |
| 4 | 任务能否启动 | Docker 限时探活、真实容器所需能力、数据字段与长度预算 |
| 5 | 怎样结束并证明释放 | 本次进程、容器与租约归属，清理后物理核验 |

节点优先顺序按[节点复检与选址](#2026-11-30节点复检与选址)执行，历史节点成功记录仅作参考，每次按上表现场检查。需要真实训练时才加载模型和执行更新；容器、调度或配置问题使用能回答问题的最小验证。

新轮实验默认使用 `psrl/` 当前最新工作树，记录 HEAD、未提交改动、运行源码哈希及依赖来源。同轮三组再共同冻结。参考实验目录可提供任务协议和隔离依赖，应用源码须更新到当前实现。重试或续跑比较文件增删改，说明变化对启动、调度和训练结果的影响。运行中的组使用已冻结内容，随后新轮采用最新代码。[八卡入口的版本审计](../../env-worker-deep-dive/env-service-verification/scripts/README.md#新实验的源码来源)

## 共享 conda env 里 `pip install -e` 是全局的：为什么日志/checkpoint 会悄悄跑到别人的目录下

<!-- figure:experiment-preflight-node -->
这张图沿同一个场景解释：driver 能看到 GPU，为什么实际 worker 的容器仍可能运行失败？

[![实验预检：检查真正执行任务的节点与容器（1/2）](../../_static/img/document-figures/experiment-preflight-node-screen.png)](../../_static/img/document-figures/experiment-preflight-node.png)

[![实验预检：检查真正执行任务的节点与容器（2/2）](../../_static/img/document-figures/experiment-preflight-node-screen-02.png)](../../_static/img/document-figures/experiment-preflight-node.png)

一次任务跨越 driver → Ray worker → Docker 容器，三处看到的路径和依赖可能不同。 在真正执行的位置验证能力。设备文件存在与 CUDA 内核可运行是两件事。 只做本次验收所需的最小预检。历史节点空闲或历史成功不替代现场核验。 [查看矢量图](../../_static/img/document-figures/experiment-preflight-node.svg)。
<!-- /figure:experiment-preflight-node -->

### 一句话结论

共享 Python 环境的可编辑安装，保存着“包名对应哪份源码”的关系。执行另一份 checkout 中的脚本时，`import psrl` 仍可能读到环境登记的源码；运行前应打印实际导入路径。

### 背景：`pip install -e` 为什么是"全局单一状态"

`pip install -e <dir>` 通过环境中的安装元数据指向源码目录。它的影响范围是该 Python 环境的使用者；当前目录和 `PYTHONPATH` 等搜索项也参与导入选择。因此“脚本在 A”与“导入 A 的包”需要分别核对。

### 排查过程

历史记录中，从本工作区运行的脚本却解析到另一份共享 checkout，日志和 checkpoint 随之写向另一工作区。当时比较过 `reward.py`，内容一致；这次比较仅覆盖该文件。谁或哪个程序改过安装关系，原记录未确认。

### 解决方案：临时 vs. 根治

先给本次进程明确仓库路径，再实际打印依赖来源。例如在目标仓库根目录：

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -c \
  'import psrl, verl; print(psrl.__file__); print(verl.__file__)'
```

预期 `psrl` 指向选定仓库，`verl` 指向本次核验的依赖。只固定 PSRL 路径仍需单独检查 veRL 和其他依赖，driver、worker 也要分别确认。

脚本自身可用 `BASH_SOURCE[0]` 定位仓库，再设置本次 `PYTHONPATH`。该方法固定脚本的源码根，外部依赖仍需显式管理，避免重新安装到共享环境影响其他使用者。

### 记忆点

把“环境已激活”“脚本所在目录”“Python 实际导入来源”分开核对。若导入路径与预期不同，先修正本次启动路径，再继续实验。

## 集群踩坑总表与最小复现（2026-10-13）

**无宿主 procfs 的实验策略：** 用户允许此部署问题暂不阻断本节点 science 性能实验。后续实验在实际 science agent 配置中显式设置 `harbor.gpu_attribution_mode: observe`，保留原任务评分并记录 GPU 归因未验证风险，优先使用正确性、完成量、OOM 和耗时作结论。容量准入、取消、物理归还与清理仍须执行，不能把缺失遥测补零。需要验收可信 GPU 评分时仍用 `required`。配置、可转发说明及替代方案见 [procfs 挂载障碍](../../env-worker-deep-dive/experiments/10-进程归属_Procfs挂载障碍与处理.md)。

**一句话结论：先确认“实际运行哪份代码、连哪个 Ray、在哪台机器用哪张卡”，再确认数据与训练预算。2026-10-13 检查时的直接阻塞是本机 Docker 无响应，以及当时共享环境加载未修复的 veRL 张量代码。后续执行需重查实际状态。**

这节汇总本工作区现存日志、当前源码和本次最小复现。它不是全体集群节点的健康证明。检查基于 `90a4178` 加当时未提交改动，工作树快照保存在探针 JSON 中。未提交的修复和外置补丁依赖不属于上游提交自带能力。

### 16.1 本次真正检查了什么

为了快速得到结论，本次使用 CPU 小样本、带超时的只读系统查询和已有回归测试，没有重新启动完整训练、制造 GPU OOM、重启 Docker 或清理共享 Ray。

| 类型 | 本次结果 | 能说明什么 |
|---|---|---|
| 现场环境探针 | 完整一次约 61.6 秒，含环境激活、导入及 Docker 超时 | 本节点当前状态及几个故障的最小触发条件 |
| 默认依赖回归 | 62 项中 60 通过、2 失败，约 51.0 秒 | GPU overlay、Gate B 基础行为和清理逻辑回归通过，但默认 veRL 的张量问题仍存在 |
| 指定补丁依赖回归 | 42 项全部通过，约 50.5 秒 | 补丁张量路径、空 mask、补采熔断和超长过滤相关单测通过 |
| 历史实机证据复核 | 容器、多节点和单步训练已有原始记录 | 只能证明那些运行及其配置，不等于本次重新做了实机训练 |

上面的耗时分别来自探针和 pytest，不是整个整理任务的总耗时。两批测试覆盖范围不同，不能写成“同一批 62 个测试全部修好了”。

复现材料：

- [最小探针源码](../cluster-pitfall-checks/probe.py) 与 [结构化结果](../cluster-pitfall-checks/results-2026-10-13.json)。JSON 中存在 `error` 是被记录的预期故障，不能只看探针退出码判断环境健康。
- [源码核对记录](../cluster-pitfall-checks/source-checks-2026-10-13.json) 保存当前 Ray 临时目录选择函数及依赖位置。
- 默认依赖测试日志（本地资料，未随仓库发布） 与 补丁依赖测试日志（本地资料，未随仓库发布）。
- [早期完整验证记录](../../env-worker-deep-dive/env-service-verification/README.md)，以及本节后文链接的较新 `fixed-*` 原始证据。早期文档里的“尚未修复”不自动代表当前状态。

### 16.2 环境激活与源码来源：命令没错，跑的却是另一份代码

**现象一：模型、数据或日志突然指向别人的工作区。** 本次在子 shell 中先设 `PSRL_WORKSPACE` 为本工作区，再 source 共享脚本，实际值被改为共享环境维护者的工作区。`source` 会在当前 shell 执行赋值，所以它可以覆盖变量，不只是“打开 Python 环境”。

**现象二：改了自己的代码，实验仍表现得像没改。** 从 `/tmp` 启动 Python、不设 `PYTHONPATH` 时，`psrl`、`verl`、`transfer_queue` 都来自共享环境的另一份 checkout。仅加入自己的 PSRL 根目录后，`psrl` 来源正确，但后两个依赖仍来自共享安装。

例如，你的 `psrl` 调用了 `verl.utils.tensordict_utils`。即便前者是新代码，后者仍可能是旧函数，因此 PSRL 层的修复和依赖层的修复必须分别确认。当前 `examples/sciaccel_rl/fsdp_qwen35_4b.sh` 仍有通过 `import psrl` 反推默认 `PSRL_PATH` 的代码，不能照搬前文“脚本已全部自定位”的历史结论。

启动前在 source 后恢复实验工作区，显式设置 `PSRL_PATH`、`PYTHONPATH`、模型及输出目录，并打印三个包的真实来源。多机实验还要在 worker 上检查同样信息。不要通过修改共享环境的 editable install 来修复个人实验。

**完整 SMG 训练还要核对 gRPC 生成代码与运行库。** 2026-11-18 的训练接入发现，`psrl_state_grpc_proto` 的已生成代码要求 `grpcio>=1.85.0`，环境中的运行库和 `grpcio-tools` 为 1.83.0。普通模块导入与配置解析能够通过，但 `PSManager.start_grpc_server()` 会在启动服务时失败。可以在分配模型前直接导入 `psrl.grpc.ps_manager_service`，并打印 `grpc.__version__` 与生成模块中的 `GRPC_GENERATED_VERSION`。

这类问题应在隔离依赖目录中，用匹配当前运行库的生成工具重新处理原始 `.proto` 协议文件，再将本次所有进程的 `PYTHONPATH` 指向该副本。保留协议定义与生成版本，不能只删掉版本检查来掩盖接口风险。本轮重新生成后，真实 PSRL `PSManagerStateServicer` 的本机 gRPC 请求往返通过；完整训练验收仍由[多步对照](../../env-worker-deep-dive/experiments/09-资源分区_静态卡池与推理余量共享.md#实验三把余量共享接入六步真实训练)记录。

### 16.3 多网卡 IP：`hostname -I` 第一个地址不等于 Ray 节点地址

本次 `hostname -I` 返回 326 个地址，第一个为 `192.168.1.254`。默认外出路由选择的地址则是 `192.168.1.11`，接口为 `bond1`。这复现了“取第一个 IP 会选到不同地址”的前提，没有为了触发断言而启动 Ray。

PSManager 是参数服务器的管理进程。训练器会用其配置 IP 在 Ray 节点列表中查找目标节点，地址不匹配就可能报 `PSManager IP ... not found in ray nodes`。跨节点传 `127.0.0.1` 也不行，因为每台机器都会把它理解为自己。

正确顺序是：查询到目标集群节点的路由，核对 Ray 的 `NodeManagerAddress`，再确定 PSManager 放在哪台节点。`ip route get 1.1.1.1` 适合确认本机默认出口，但多机通信还应查询实际对端地址，不能保证默认外网出口就是集群通信网卡。

### 16.4 Ray：隔离了临时目录，子进程仍可能加入旧集群

Ray 负责把 worker 进程分配到节点。历史实验中主进程创建了隔离集群，但 vLLM 子进程没有得到明确的 `RAY_ADDRESS`，读到 `/tmp/ray/ray_current_cluster` 的旧地址，结果一直连接超时。主进程连对集群，不代表它启动的所有进程都会自动连对。

运行时应把同一地址传到 driver、Ray runtime environment（worker 的运行环境）及 vLLM 子进程。当前工作树中的 `main_ppo.py` 已有向 TaskRunner 传递实际 GCS 地址的修改，仍需确认执行的是这份代码。GCS 是 Ray 保存节点与任务元信息的服务。

另一个小坑发生在配置阶段：OmegaConf 的 struct 模式禁止增加未声明键。本次用十几行 CPU 代码重新触发了加入 `TRANSFER_QUEUE_ENABLE` 时的 `ConfigKeyError`，转成普通字典后赋值成功。当前 `main_ppo.py` 已有对应转换。这个错误和 Ray 网络不通是两件事，不能都用“重启集群”处理。

证据见历史 显式 Ray 地址运行日志（本地资料，未随仓库发布）。本次仅复现配置错误，没有新建 Ray 集群。

### 16.5 临时路径过长，以及共享文件系统不适合放运行时 socket

Ray 的进程间通信会用 Unix socket，也就是以文件路径命名的本机通信端点。Linux 的普通 pathname socket 路径最多约 107 字节。长工作区路径再拼接 session、socket 名称，很容易越界。

本次真实调用 `socket.bind()`：长路径得到 `AF_UNIX path too long`，同一临时目录下的短路径绑定成功。这里只需要 CPU 和 `/tmp`，不必等 Ray 启动后报错。

运行时 socket、编译 scratch 和短期缓存放节点本地短路径。需要跨节点读取的数据、模型与结果放共享存储，因为 A 节点的 `/tmp/example` 不等于 B 节点的同名路径。旧 runbook 还记录过共享 FUSE 挂载在负载下出现 `ENOSPC`，本次未制造磁盘或 inode 耗尽，不能据此断言当前共享存储仍有该故障。

**纠正旧说明：当前安装的 Ray 的 `ray._common.utils.get_user_temp_dir()` 会先读取 `RAY_TMPDIR`，其次读取 Linux 的 `TMPDIR`。** 因而只改 `TMPDIR=/tmp` 仍可能被已有的 `RAY_TMPDIR` 覆盖。应检查两个变量，或明确配置隔离的 `_temp_dir`。不要把某一版本的临时目录行为写成永久事实。

### 16.6 Docker：socket 文件存在，不代表服务存活

本机本次检查得到：`docker info` 在 6 秒内未返回，向 Docker Unix socket 请求 `/_ping` 也在 3 秒后超时，进程列表中 dockerd 与 containerd 为 `<defunct>`。后者表示进程已经退出，但进程表条目尚未回收。

所以，在本节点继续运行 Harbor 容器任务会先卡在基础设施。磁盘上有 `/var/run/docker.sock`，只证明这个路径还在，不能证明背后有服务处理请求。此现象不能确定 dockerd 最初为什么退出。

最快的避坑方式是带超时运行 `docker info` 和 `/_ping`，失败即阻止在该节点启动容器实验，再选经检查正常的节点或单独处理服务。不要靠无限增加 Harbor 重试次数等它恢复，也不要未经范围确认重启共享 daemon。

**自己刚启动的专用服务，要区分一次探活超时与总启动超时。** 12月3日本机初始化专项的专用Docker约10秒才就绪，第一次5秒探活却把异常直接抛出，跳过原来的等待循环，模型尚未开始加载。准备器现给新建服务60秒总预算，单次探活超时后继续检查，服务进程退出或总预算到期仍立即停止。另在子进程命令行稳定后才保存PID、创建时刻与命令，避免刚执行时读到空命令行，使归属清理误判。修复仅作用于本轮创建的专用服务，不重启共享Docker。四项CPU故障回归通过，本机专用服务再次冷启动也通过，随后才进入GPU初始化对照。[失败及修复证据](../../env-worker-deep-dive/env-service-verification/results/vision-init-managers-early-20261203/runtime-preflight-repair.json) · [准备器](../../env-worker-deep-dive/env-service-verification/scripts/prepare_vision_fleet.py)。

**默认 socket 缺失时怎样判断能否启动训练。** `docker` 是客户端，`dockerd` 是接收请求并创建容器的服务。默认情况下，两者通过 `/var/run/docker.sock` 交换请求。该路径在当前执行环境中缺失时，客户端无法使用这个入口。宿主机仍可能有自己的 Docker 服务，只是外层平台没有把 socket 提供给当前容器。可先用 `docker context ls` 确认当前入口，再用 `timeout 5 docker info` 检查服务响应。使用默认入口时，`curl --max-time 3 --unix-socket /var/run/docker.sock http://localhost/_ping` 预期返回 `OK`。参见 [Docker 服务排查](https://docs.docker.com/engine/daemon/troubleshoot/)。

例如，driver 能看到 GPU，并通过 Ray 把一个 SciAccel 题目发给同机 worker。worker 必须通过 Docker 启动 Harbor 的 agent 和评分环境。若 worker 只有 Docker 客户端，创建容器的请求就会在连接阶段失败。应在实际执行节点提供平台挂载的宿主机 socket，或在允许嵌套容器的环境中运行独立 Docker 服务。如果服务监听另一个本机 Unix socket，可设置 `DOCKER_HOST=unix:///实际路径/docker.sock` 指向它。接通后先验证一个小容器，再验证任务所需的 CUDA 和挂载路径。PSRL 的 GPU 命令路径会用本机 Unix socket 查找归属于当前租约的容器，直接切换到远程 Docker context 无法完成这一步。需要远端执行时，应把 worker 部署到实际运行 Docker 的节点。参见 [本机容器 API](../../../psrl/workers/env_service/docker_api.py#L33) 与 [SciAccel 运行入口](../../../examples/sciaccel_rl/runner.py#L2)。

如果训练只生成文本并在 Python 中按答案计算奖励，Docker 并非这条执行链路的依赖。此时按任务核对可分配 GPU、Ray、训练依赖、模型和数据。比较 Harbor 或 EnvRouter 调度时，仍需真实容器执行证据。

**2026-11-29 本机复查。** 使用独立 Unix socket、本地短路径数据目录、VFS 存储驱动和临时网桥，Docker 26.1.3 成功拉取并运行 Alpine，独立网络的 bind mount 检查通过。Harbor 0.22.0 最小 CPU 任务完成 1 条 trial、0 个异常，验证器回传奖励 1.0。真实 LAPS CPU 任务尝试一次，90 秒总预算耗尽时，仍在 agent 镜像的 Compose 构建阶段，未取得任务评分。这次配置关闭 Docker 对转发和防火墙规则的管理，Science 冷构建所需的容器出网及 CUDA 仍需验证。实验结束后临时服务、socket、网桥和容器已清理。

其他 Docker 历史问题来自 [节点准备 runbook](../../../examples/sciaccel_rl/prepare/internal/NEW_NODE_RUNBOOK.md)，本次没有重新搭建环境触发：

- shell 的代理可用不代表 Docker BuildKit 构建器拿到了代理。`curl` 成功但 `apt-get update` 卡住时，要检查构建进程的网络配置。
- 默认地址池在原配置下约能分出 31 个网络。若一个 trial 需要两个网络，约 16 个并发 trial 就可能超过容量。这是该历史配置的例子，不是 Docker 固定的并发上限。
- 镜像构建缓存是逐节点的，共享任务目录不会共享 BuildKit 缓存。预热要覆盖实际执行节点。`docker builder prune` 会删除构建缓存，不应作为日常实验清理步骤。
- 初次 MoE 模型启动可能长时间编译 CUDA 内核。MoE 是“混合专家”模型。先看编译进程、缓存和日志是否推进，再判断为挂死，历史约 27 分钟不能作为所有模型的固定启动时间。

#### 2026-11-30：节点复检与选址

**当前使用策略（12 月 6 日用户更新）。** 优先使用两个首选节点，尊重已经持有的实验启动锁。现场确认没有其他 GPU 任务并通过预检后即可开跑，白天和夜间均适用，无需连续一小时空闲观察。启动前检查 GPU 进程、显存、利用率和遥测可用性，发现占用或遥测缺失时等待或选择其他节点。首选节点不可用时，按预检结果选择备选节点。现有队列分别配置等待和全程预算，组间核验物理资源释放，后续新 STOP 优先。

节点标签对应的地址及优先顺序由本地工作区规则维护。

四台远端节点通过同一套启动探针。每台只用一张卡，依次启动专用 Docker、导入镜像、创建隔离 Ray worker，再由 worker 通过 PSRL 的 Harbor 后端启动容器并执行 CUDA 内核。四台容器都只看到一张卡，内核返回 42。worker 核对了节点 IP、PSRL 与补丁 veRL 的来源以及设备 UUID 和 minor number。启动前后四台均为 8 张 H20、显存 0 MiB、无 GPU 计算进程。探针退出后核实了所属 Docker、Ray 和网桥清理。

| 优先级 | 节点 | 已有依据与开跑前的检查 |
|---|---|---|
| 首选 | 本机首选节点、远端首选节点 | 本机已跑完视觉短档的两组。另一台已核验八张 H20 和 Ray 节点身份，默认 Docker socket 缺失，需验证专用 Docker 与任务 CUDA。两台均有其他作业占用记录，本机另有实验进程被外部终止的记录。 |
| 备选 1 | 备用节点 A | 单卡探针通过，历史已有正式任务镜像和 CUDA 预检证据。 |
| 备选 2 | 备用节点 B | 单卡探针全链路通过。 |
| 备选 3 | 备用节点 C | 单卡探针通过，该节点还有共享 Ray 作业记录。 |
| 备选 4 | 备用节点 D | 修正探针目录布局后，单卡探针通过。 |
| 待恢复登录 | 历史私有节点、候选 E、候选 F、候选 G、候选 H | 最近核查未能登录，实际 GPU 状态待复核。 |

优先按用户指定检查两台首选。若两台均满足本轮条件，先在已有完成组的节点续跑，便于保持设备和镜像条件一致。两台均不满足时，按表复检备选。换节点的结果分别记录执行节点与环境，跨节点时间单列。备选记录的单卡探针覆盖 Docker、Ray、Harbor 与 CUDA 路径，正式实验还要复查八卡实际分配和任务镜像。10:37 现场复查时，两台首选和四台备选均有 GPU 作业占用。共享 Conda 激活等待过久时，可使用已核对的环境 Python 路径，另核对 worker 的实际依赖来源。参见 [本机视觉对照与中止记录](../../env-worker-deep-dive/experiments/13-扩展对照_八卡单批次与多负载回放.md) 与 四台实机探针（本地证据 `node-readiness-20261130`）。

### 16.7 GPU 身份和远程遥测：申请的卡、监控的卡、挂载的卡必须是同一张

`nvidia-smi` 的 index 是显示序号，设备 minor number 决定 `/dev/nvidiaN` 中的 N，UUID 是设备身份标识。本次本机直接读到以下映射：

| 显示 index | 设备 minor | 正确设备文件 |
|---|---|---|
| 0 | 0 | `/dev/nvidia0` |
| 1 | 2 | `/dev/nvidia2` |
| 2 | 3 | `/dev/nvidia3` |
| 3 | 1 | `/dev/nvidia1` |

例如租约申请 index 1，直接拼 `/dev/nvidia1` 就挂到了 index 3。这会使账本检查一张卡的显存、容器占用另一张卡。当前 overlay 已读取映射再挂载，本次对应回归用例通过。映射必须每节点现场获取，不能把上表当成所有节点的固定映射。

跨节点还有另一个维度：Gate A 是创建容器前的资源准入，Gate B 是模型回复发出前等待 GPU 空闲的检查。路由服务在 A、容器在 B 时，A 上执行 `nvidia-smi` 不能说明 B 的卡空闲。旧实验已复现错误地立即放行，较新的 [双节点证据](../../env-worker-deep-dive/env-service-verification/results/fixed-multinode/evidence.json) 记录 `remote_gate_b_passed=true`。当前代码传递节点遥测 URL 与 GPU index。本次基础 Gate B 单测通过，但没有重做两台物理机的并发实验。

声明“每任务 512 MiB，卡预算 1200 MiB”，两个任务声明共 1024 MiB，第三个达到 1536 MiB 应被挡住。这是准入规则，不是硬件强制限额，容器实际超用仍需监测，也要给未知进程和 CUDA 上下文留余量。

驱动也不能只看 `nvidia-smi` 正常。应验证容器实际加载的驱动库、GPU UUID 和小型 CUDA 计算。旧实验里 570 用户态库与 535 内核驱动的对照没有触发预期 803 错误，因此不能记录为“版本号不同必然失败”。真实 GPU 内核执行成功才是该配置可用的证据。

### 16.8 清理：租约账本归零，不等于容器已经退出

租约是资源使用登记，TTL 是心跳丢失后租约到期的时间。它们本身不会让 Docker 容器消失。一个任务还可能包含 agent 主容器、独立 verifier（评分程序）以及网络 sidecar（辅助容器），只给主容器加标签不足以覆盖整组清理。

旧实现中独立 verifier 丢弃额外 Compose overlay，标签随之消失。worker 被杀后，回收器找不到这些无标签容器，账本空了但容器仍占资源。较新的 [崩溃恢复证据](../../env-worker-deep-dive/env-service-verification/results/fixed-crash-recovery/evidence.json) 显示 verifier 与 sidecar 已有归属标签，`after_worker_reaper=[]`，即该次实验已回收。

本次测试验证了“Docker 删除失败或仍有容器时保持清理待办，确认消失后才完成”的路径，未再次杀真实 worker。实验收尾必须同时看账本、按本次租约/actor/Compose project 查询的容器、GPU 进程和本次 Ray 进程。清理只针对本次实验的归属，不使用全局 `ray stop --force` 或不加范围的 Docker prune。

### 16.9 Parquet：JSON 字符串与真正的字典不是一种数据类型

Parquet 是列式数据文件格式，Arrow schema 描述每列的实际类型。文本 `'{"index": 7}'` 看起来像字典，但在 Python 中仍是字符串。DataLoader 调用 `extra_info.get("index")` 时，字符串没有 `.get()`，就会失败。

本次分别写出一个含 JSON 字符串和一个含原生字典的临时 Parquet。前者读回后准确复现 `'str' object has no attribute 'get'`，后者读回可取得 `7`。当前 `psrl_demo/data/gsm8k` 的 train/test 文件已是正确的嵌套 struct/list，这个真实数据集问题没有再次发生。

启动前查看 `prompt`、`reward_model`、`extra_info` 的 schema 和一条读回样本。错误应在数据预处理阶段修正，不要靠 DataLoader 无限重试。SciAccel 某个辅助函数能解析 JSON，不代表训练数据入口也接受全部 JSON 字符串。

### 16.10 上下文越界与训练 OOM：两个不同阶段，分别算预算

上下文窗口是模型单次请求能处理的总 token 数。此次读取本地 Qwen2.5-3B 配置，上限仍为 32768。历史失败配置为 prompt 2048 加 response 65536，共 67584，超过该上限。修正示例为 `2048 + 30720 = 32768`。这是对该模型配置的核对，没有再次加载 vLLM 触发启动失败。不同模型、RoPE 扩展设置及 vLLM 配置要分别检查，不能套用同一个上限。

多轮 agent 还会累计工具输出和消息模板。初始 prompt 只有 2048，不代表第 10 轮仍只有 2048。历史较新的单步日志就有 prompt 长 35043、服务上限 34816 的报错。应给实际 token 化后的上下文与下一次生成留空间。

OOM 是显存不足。要先看堆栈发生在生成初始化、旧策略 log-prob 计算还是 `loss.backward()`。此前 SciAccel 的 OOM 位于首次 actor 反向传播，历史记录中已分配约 83 GiB，只有约 582 MiB 空闲，却还需要申请约 1.64 GiB。这个数量关系直接说明剩余显存不够，不是“进程活着就再等一会”能解决的。

`micro_batch_size=1` 只是不把多条样本合成一个小批次，一条 7 万 token 的轨迹自身仍可能超限。动态 token 预算也不能自动把单条序列变短。应联合限制累计轨迹长度、工具输出、turn 数和每卡 token 预算，按需启用序列并行并留共卡余量。序列并行是把长序列的部分计算和激活分摊到多张卡。

已有 [OOM 分析及五步验证](../06-训练排障_SciAccel显存不足与修复.md) 记录了减小 token/turn 预算、增大序列并行后的成功运行。那是特定配置的历史验证，本次没有申请大显存重新制造 OOM，也不能据此声称五步验证准确率低的问题已解决。

### 16.11 张量形状：为什么只有加载补丁依赖才真正修好

`position_ids` 是模型用来确定 token 位置的数组。这里每条轨迹有 4 行坐标和 L 列 token，形状为 `[4, L]`。长度不同的轨迹用 jagged tensor（不等长张量）打包，通过 offsets 记录各条边界。

本次只用 CPU 构造一条 `[4, 2407]` 的数组，经实际 TransferQueue 存储打包得到 offsets `[0, 4]`，此时边界描述坐标轴。旧函数只把“不等长轴”标记改到 token 轴，未重建边界。于是训练拆包想在长度 2407 的轴上按 `[4]` 切分，必然报：

```text
split_with_sizes expects split_sizes to sum exactly to 2407
(input tensor's size at dimension 1), but got split_sizes=[4]
```

修法是按 token 轴重建数组与 offsets，使这里的边界为 `[0, 2407]`，并在构造时正确指定 `jagged_dim`，不能只修改私有标记。测试还检查重复执行修正不会改变数值，以及多条等长、变长轨迹倒序选择后仍保持对应关系。

**本次默认共享 veRL 在单条和多条等长用例上仍失败，变长用例通过。指定 `.verification-deps` 后三个用例全部通过。** 所以只测不同长度的两条样本会漏掉这个缺陷。修复补丁文件见 [d613affc.patch](../../../patch/verl/d613affc.patch)，当前实际有效副本位于工作区 `.verification-deps/verl`，该目录是包目录，其父目录 `.verification-deps` 才应加入 `PYTHONPATH`。

这不是要求永久依赖一个临时目录。正式实验需要在隔离依赖环境中应用补丁并保留来源版本，而不是覆盖团队共享 veRL。worker 的 `PYTHONPATH` 也必须接收同一个依赖路径。

### 16.12 全零 mask 与无限补采：有轨迹也可能没有可训练 token

`response_mask` 指定哪些 token 参与训练，1 表示参与，0 表示忽略。例如两条长度 4 的回复若 mask 都是 `[0, 0, 0, 0]`，总共有 8 个文本 token，但有效训练 token 是 0。把它们继续送入需要有效 token 的 rollout correction（新旧策略概率修正）会报 `response_mask must contain at least one valid token (1)`。

这个错误存在于 较早的修复后单步日志（本地资料，未随仓库发布）。将交互回合压到很小，可能导致轨迹因截断等规则被全部屏蔽，因此“只跑一个回合”未必是有效的训练冒烟测试。

当前已有空组过滤、补采和失败熔断相关实现。本次配套测试通过：空组应重新申请样本，部分有效的组不能被误丢，补采无法派发或持续失败时应通知训练等待者退出，不能让 trainer 永久等待凑不齐的 batch。GRPO 是按同一 prompt 的多条回复比较奖励的训练方法，零奖励本身不等于无有效 token，二者不能混为一谈。

较新的 fixed-one-step-training-v3 日志（本地资料，未随仓库发布） 已包含 `step:1`、训练 actor 更新、权重推送及 `Training completed successfully!`。因此“从未跑完一步”已不是完整的历史结论。但这来自先前使用补丁依赖的运行，不代表本次普通共享环境已经可直接照跑，也不证明训练质量收敛。

### 16.13 不报错也会浪费算力：奖励基线、指标与验收边界

历史 [DAPO 诊断](../05-训练排障_DAPO退化诊断.md) 记录过进程继续运行，但 entropy 接近零、回复打满上限、奖励恶化和梯度异常同步出现。entropy 是输出概率分布的熵，可帮助观察策略是否过度确定。单看熵低不能判失败，应联合奖励、截断比例、梯度和验证集结果看趋势。那份记录支持异常之间的关联，未通过本次消融实验证明每一条因果链。

SciAccel 在正式训练前应做 nop 和 oracle 小对照。nop 不修改任务，用来检查“不交付是否仍被奖励”。oracle 用已知解验证评分链路。任务要求零基线时 nop 应为 0、oracle 应达到预期值，还要确认没有基础设施异常。容器创建成功、verifier 结束、奖励等于零、优化器更新成功和模型效果提高，是五个不同的验收层次。

第一次有效 step 后检查 `global_step`、有效 token 数、有限的 loss/grad_norm、reward、截断比例、组内零方差比例及验证指标。零方差组表示同一 prompt 的回复奖励完全相同，通常无法提供组内相对学习信号。需要保存权重时还应检查 `save_freq`，不能只因配置了 checkpoint 目录就认为实际存了文件。

### 16.14 下次怎么最快执行检查

从本工作区根目录运行。以下命令只做环境探针和回归测试，不启动训练。`PSRL_PATH` 指仓库根目录，`PSRL_WORKSPACE` 指放模型、数据、日志的实验工作区，二者不必相同。

```bash
task_root="$PWD"
source ${PSRL_ENV_SCRIPT}
export PSRL_WORKSPACE="$task_root/psrl_demo"
export PSRL_PATH="$task_root/psrl"
export TMPDIR=/tmp
export RAY_TMPDIR=/tmp
check_dir="$task_root/docs/psrl/cluster-pitfall-checks"
run_tag="$(date +%Y%m%d-%H%M%S)"

python "$check_dir/probe.py" \
  --env-script ${PSRL_ENV_SCRIPT} \
  --output "$check_dir/results-$run_tag.json"

cd "$PSRL_PATH"
PYTHONPATH="$PSRL_PATH:$task_root/.verification-deps" python -m pytest -q \
  tests/env_service/test_position_ids_roundtrip.py \
  tests/env_service/test_node_policy_overlay_placement.py \
  tests/env_service/test_gate_b.py \
  tests/env_service/test_node_cleanup.py \
  tests/env_service/test_runner_env_service.py \
  tests/agent_loop/test_empty_training_group.py \
  tests/agent_loop/test_manager_refill_breaker.py \
  tests/agent_loop/test_overlong_filtering.py
```

探针刻意分别检查“不固定路径”和“只固定 PSRL”的导入，并记录默认依赖的张量故障。若要检查指定依赖的张量结果，可给探针增加 `--dependency-path "$task_root/.verification-deps"`。它只将指定依赖用于张量检查，仍保留不固定路径的环境对照。输出中的原始 IP、路径和 UUID 是本地排障记录，不能原样搬入公开仓库。

真正开跑前还要补齐目标节点的 Docker、空闲 GPU、Ray 节点地址、worker 导入路径检查，以及本任务 nop/oracle 和一个有效训练 step。通过后再放大并发与长度。收尾检查实验所属容器和进程确实消失，保留退出码、参数及日志。

### 16.15 短响应验证先核奖励配置

2026-10-16 的 science 最小训练尝试发现：把 `max_resp_len` 缩到 512，却沿用默认 `overlong_buffer_cfg.len=3072`，会在奖励模块创建时断言失败。即使 `enable=False`，当前构造函数仍要求前者不小于后者。实验配置已显式设 `reward.managers.dapo.reward_kwargs.overlong_buffer_cfg.len=0`，并在启动 Ray/GPU 前构造真实奖励模块进行 CPU 预检。旧配置失败、新配置通过，但本次按预算没有再次启动训练，不能将构造校验说成完整训练修复通过。

另发现旧 science runner 漏传 `HarborConfig.override_gpus=0`，导致真实 Harbor 在容器创建前拒绝 GPU 任务；已补上传参，38 项回归与单 GPU 容器对照通过。后续类似验证先做奖励配置构造检查和最小 Harbor 任务检查，再付出模型初始化成本。完整原因、源码、脚本与实机边界见[Science 资源账本对照](../../env-worker-deep-dive/experiments/history/02-历史对照_Science资源账本与Unit余量.md)。

### 16.16 独立 Ray 不等于物理 GPU 独占

独立 Ray 地址和 namespace 可以隔离 actor、任务和逻辑资源账本，但不会使显卡拒绝其他进程。启动前 GPU 空闲也不代表运行期间别人不会占用。`CUDA_VISIBLE_DEVICES` 只是进程可见性设置，同样不提供跨作业互斥。

2026-10-16 的原始 LAPS 训练在开始时 GPU 空闲，随后同卡外部进程占用约 76 GiB，训练进程在首步前向阶段 OOM。四条任务已产生评分，但没有完成 optimizer step。应在调度平台获得独占 GPU 时间窗口，或让所有竞争者共享统一分配机制，再做性能对照。不能仅靠 EnvRouter 约束那些未接入其账本的外部进程，也不能把外部进程造成的 GPU 高利用率当作本方案收益。

独占应覆盖整轮对照的时间窗口和选定的 GPU UUID，由平台为本作业保留设备并限制其他作业访问。作业内再由 Ray 和 EnvRouter 分配训练、推理和环境角色。申请后核对平台确认的分配是否启用共享或超卖，以及分配的设备是否与执行节点的 UUID 一致。若只能协调同一批脚本，共用按 UUID 的锁可以约束遵守锁的启动器。显存和进程监控可以发现其他占用并停止受干扰的对照。参见 [Ray 的逻辑资源](https://docs.ray.io/en/latest/ray-core/scheduling/resources.html) 与 [Kubernetes GPU 设备插件](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)。

例如，2026-11-29 的视觉对照在模型初始化时，GPU 0 新出现约 62.7 GiB 的未知归属占用，同卡另有约 17.3 GiB。终止本轮后，第一个进程仍占约 54.6 GiB。这个过程说明预检通过之后，仍需要整轮的设备分配保证。GPU 驱动的 Exclusive Process 模式只允许单个 CUDA 上下文，适用于特定单进程部署。PSRL 若允许 vLLM 和环境容器同时在一张卡上执行，直接启用该模式会改变方案的执行条件。参见 中止证据（本地证据 `vision-network-fixed-20261129/interference-stop.json`） 与 [NVIDIA Compute Mode](https://docs.nvidia.com/deploy/nvidia-smi/#compute-mode)。

本次还修复了实验监控超时误杀训练、science runner 隐式清理全机无标签镜像的问题。每组开跑前再次检查 GPU，一组失败后停止配对实验。遥测缺失应记录为缺失，不应变成零利用率或触发训练退出。原始日志、显存冲突图、源码与清理边界见 [真实 LAPS 训练对照尝试](../../env-worker-deep-dive/experiments/history/04-历史对照_LAPS训练与EnvRouter开关.md)。


**后台轮询与进程终止防护。** GPU全部瞬时空闲只说明当前没有可见占用，模型可能处于休眠，其他集群也可能随后派发任务。八卡对照的有界队列同时检查固定GPU UUID、显存、计算进程和本地驻留训推模型进程，连续两次空闲后才启动。探测超时不补零，每组执行前仍做正式预检。队列跳过已审计成功组，未完成组保留旧输出后重启，单组失败停止后续组，等待和执行分别设总预算。

脱离终端并忽略SIGHUP能防断线，互斥文件只能防共同遵守协议的重复启动。收到SIGTERM可记录发送PID/UID并清理，SIGKILL没有用户态处理机会。同账号或root权限的外部进程仍可终止任务，真正隔离需要独立身份及平台分配，不能宣称nohup或轮询获得了独占。2026-11-30复核到外部脚本定向终止本批进程的明确回执，证据与恢复入口见[扩展实验报告](../../env-worker-deep-dive/experiments/13-扩展对照_八卡单批次与多负载回放.md)。

## 17. Science 训练复盘与下次执行规则

**队列启动拒绝须保留原始资源快照（2026-12-08）。** 共同 Science 队列在 Docker 准备前也会检查进程、显存、利用率及设备数量。该次读数现在先保存到 `queue-preflight-gpu.json`，再决定启动。原先只留“有外部 GPU 工作”的报错，无法区分实际触发项。首次缺失读数的退出保留为原因未定，后续空闲观测单列。六项 CPU 审计回归通过，详见[失败证据与修复经验](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#多样任务四组对照与-rlinf-原生范围)。

**共同底座的当前实验默认（2026-12-07）。** 按用户要求，新增容器预热、CPU 分阶段、Env 生成迁移默认关闭，显式记录 `warm_size=0`、`cpu_prepare=false`、`migration.enabled=false`。保留既有容器复用、Command 借还、推理共享与整卡借用。RLinf 作者自己的生成迁移和训练扩容继续启用，两者使用不同开关。使用 `--todo-study` 只用于明确的三项机制消融。多样任务矩阵与原生策略核验见[当前实验](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#多样任务四组对照与-rlinf-原生范围)。

**RLinf 多轮接入的启动前检查。** 2026-12-07 的三次失败分别来自 Ray 客户端重复初始化、任务函数漏带学习率参数补丁、奖励列表进入要求张量的 Megatron 接口。启动前明确集群拥有者与客户端的初始化路径，在冻结源码上检查任务函数签名，并用作者真实批次转换验证奖励张量与工具反馈 mask。验收同时核对轨迹完成量、优化器成功更新和物理释放。原始故障、图解、数值缩放算例和复用经验见[Science 接入故障复盘](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#science-接入故障复盘接口进程归属与训练数值)。

2026-10-18 晚间实际 GPU 压力实验的新约束见 [第 18 节](#18-跨任务池压力实验与事件循环归属)，尤其是不能跨事件循环复用 HTTP 连接池。

**记录日期：2026-10-18；实验日期：2026-10-16。** 本节复核已有结果与当前脚本，整理可复用的决策规则；没有重新启动训练，也没有把历史空闲状态当作当前状态。完整过程、角色协作图及源码阅读路径见 [真实 LAPS 对照报告](../../env-worker-deep-dive/experiments/history/04-历史对照_LAPS训练与EnvRouter开关.md)，最终成功运行见其 [第 9 节](../../env-worker-deep-dive/experiments/history/04-历史对照_LAPS训练与EnvRouter开关.md#9-释放占位后重新运行真实训练)。

这次复盘形成的执行原则是：先写验收问题和预算，再推进已授权的实际工作；准备完成后从占位衔接任务；必要证据齐备即结束。下表保留每项规则对应的历史触发原因。

| 遇到的问题或容易误判的现象 | 原因与影响 | 下次的动作和停止条件 | 当前状态 |
|---|---|---|---|
| 验证被扩大成较长训练；占卡后没有立即实验 | 没将验收目标与资源动作分开，用户付出额外等待 | 先写问题、证据、资源/时间/步数/重试上限；只验证容器就不加载模型。占位设置到期时间，准备完成后释放并启动已授权实验；证据齐备即停止 | 已补充执行规则；不是调度器自动保证 |
| 本机 GPU 空闲但 Docker 无法使用 | socket 存在，daemon 却不响应；曾有僵尸进程 | 在实际节点限时探测 docker info 和 /_ping；失败就换可用节点或报告阻塞，不能继续反复启动 Harbor | 历史节点问题，未通过本轮重启 daemon 修复；每次重查 |
| 首步训练显存不足，即 OOM | 同卡外部进程占约 76 GiB；独立 Ray 只隔离自己的逻辑调度，不锁物理卡 | 预检目标 UUID 和计算进程，运行中记录外部占用；要求独占时使用平台保证。若对照受干扰而失效，保存依据后停止，不杀未知进程 | 有预检和失败停止；未解决任意外部进程进入同卡 |
| 一次 GPU 查询超时导致整场训练被清理 | 监控异常逸出，进入启动器 finally 清理路径 | 启动前关键探活失败则拒绝启动；运行中单次遥测失败记 gpu_error，训练由独立的退出码和时间预算控制，缺失值不补零 | 已修复 sample_gpu；有历史定向检查 |
| OFF 正常退出，ON 却被判 GPU 被占用 | CUDA 驱动释放有延迟，进程消失不等于显存立刻归零 | 清理自己的进程后有界轮询显存，再做下一组预检；保留拒绝记录，只继续尚未实际启动的 ON | 已增加释放核验；最终 ON 收尾实际等待约 12.57 秒 |
| 任务结束时执行了节点级无标签镜像清理 | 实验生命周期调用了全局 prune，超出自己的资源归属 | 清理必须按 Compose project、actor、lease 和 PID/创建时间核对；不因镜像“无标签”就认定属于本实验 | runner 已移除全局调用，保留本次项目清理；有历史回归 |
| 通用 reward=0.5，但训练 score=0 | 数据指定的是 reward_repair，和通用 reward 不是同一个字段 | 保存 reward_key、评分器原始字典、最终训练 score，按实际键解读 | 字段选择是现有正确行为，不需要为匹配图表改奖励 |
| loss/梯度为零，或者有轨迹却没有有效更新 | 同一任务的组内奖励可能相同；有效 token、优化器调用、梯度非零是不同条件 | 检查训练 mask、组内奖励差异、global_step、有限 loss/grad_norm 和退出码；不为了得到非零梯度无限补采 | 最终两组都各有一个零梯度 step 和一个非零梯度 step，仍完成训练 |
| 主训练配置检查通过，代理创建仍因 null 类型失败 | 代理 YAML 在 worker 内另行按 dataclass 合并，GPU override 是 str，不接受 None | 将无 GPU override 写为空字符串，在创建 Ray 和模型前调用实际 build_runtime_config 校验代理配置。任一组失败就停止后续组 | [配置故障修复](../../env-worker-deep-dive/experiments/history/06-历史过程_Science显存压力与原生任务.md#9-results不注入压力的原生任务对照)已在续跑中通过真实代理创建，双方完成两步，第三步另遇镜像请求故障，见[续跑记录](../../env-worker-deep-dive/experiments/history/06-历史过程_Science显存压力与原生任务.md#10-results无压力续跑与共同完成的两步) |
| 镜像预热成功，运行中独立评分器构建仍失败 | Harbor 源码任务每次仍走 compose build，基础镜像标签元数据查询可能访问远端，缓存层不能保证离线 | 训练前核对主任务和评分器实际使用预构建镜像的分支。若仍需构建，保留网络失败并触发有界退出，不把异常零分算成成功 | [无压力续跑](../../env-worker-deep-dive/experiments/history/06-历史过程_Science显存压力与原生任务.md#10-results无压力续跑与共同完成的两步)第三步出现镜像请求 EOF，未修改共享 Docker 配置或追加长训练 |
| 同请求重试设为 1，仍出现额外开始的请求 | 请求内 retry 与组级 refill 不同，失败阈值唤醒训练器后，并发回调仍可能派发替补组 | 核对开始标记、最终记录和补采日志，未落盘的中断轨迹不算成功。严格零补采需验证组级停止分支，不能只看 retry_limit | 本轮 ON 有 26 个开始标记、24 份最终记录，退出期间两个替补请求失败，已释放资源 |
| 日志报轨迹超时，但任务已经拿到 GPU 开始执行 | Agent 层也会将下面抛出的 TimeoutError 记为轨迹超时。GPU 申请、命令执行和整条轨迹分别计时 | 先看异常栈。卡在容器执行时按命令准备与计算的长尾设置期限，同时给共享卡归还留时间。完整轨迹还要容纳排队和其他动作 | 重叠组曾在 240 秒的命令执行期限退出。补跑的命令、共享持卡和轨迹期限为 285、300、1200 秒。 [期限配置与实机证据](../../env-worker-deep-dive/experiments/09-资源分区_静态卡池与推理余量共享.md#交接重叠配对验证) |
| 两组都跑完，但没有速度或利用率优势 | OFF 已有四任务信号量；CPU 同构任务不触发 GPU 借还或装箱；仅两个 step 且生成长度不同 | 设计时写清机制触发条件、基线保护、同等工作量与计时口径；结果不支持优势就如实结束，不改弱基线、不反复跑到出现优势 | 最终对照已完成，未测出性能优势 |
| 声明 GPU 或启动许多协程，被误当成高显存压力 | CPU oracle 不会因任务声明 gpus=1 而变为 GPU 程序，轻量模型的同卡并发也可能远低于设备容量 | 先确认原生 CUDA 计算、任务代码与真实输入，再观察实际进程重叠和整卡显存，用户未明确要求时，不额外占位或放大输入来制造 OOM | [真实 GPU 多协程实验](../../env-worker-deep-dive/experiments/history/05-历史对照_同任务多协程GPU并发.md)记录任务选择、原始模型和边界 |
| 同容器很多命令在等，但 Router 等待计数为零 | exec_gpu 在 Router 申请之前取得同容器异步锁，等待者可能尚未到达 Router | 同时看代理提交时间、锁前等待、Router 授权和 CUDA 进程，不把本地串行当作跨 worker 排队证据 | 该现象适用于 direct 同容器串行路径，MPS 受管作业可并发，见[当前执行分支](../../env-worker-deep-dive/knowledge/01-架构与执行/01-Env架构_现状与完整执行流程.md#2-四个容易混淆的选择) |
| 每个训练命令的准备时间远大于十步训练 | 新 Python 进程重复导入依赖，共享存储上的安装文件清单检查会放大等待，完整 exec_gpu 还把 CPU 准备纳入串行区 | 先抓导入栈并分段计时。依赖补丁只放隔离目录，核验包名映射一致。可控 Python 程序用显式 prepare 接口并行准备，不删除同容器 GPU 归还保护 | [启动耗时与修复](../../env-worker-deep-dive/experiments/history/05-历史对照_同任务多协程GPU并发.md#7-启动耗时定位与修复机制) |
| CPU 准备后拿到 GPU，进程仍报告 CUDA 不可用 | Trainer 等导入可能在 GPU 授权前探测 CUDA，失败初始化或依赖缓存不能视为授权后状态 | 将会探测 CUDA 的导入推迟到授权后。在无 GPU 容器中用调用即报错的 CUDA 检查入口验证 prepare。不能用伪造可用性或放开设备权限绕过 | 分阶段接口只接受协作程序，不自动拆分任意 shell 命令 |
| 绝对路径 Python 的 CUDA 预检成功，受管理作业却退出 127 | 作业监督器通过容器 PATH 查找 python3，训练命令的绝对路径成功不代表监督器可启动 | 同时检查容器内 python3 和 bash，再执行 GPU 作业。挂载独立 Python 环境时将 bin 加入容器 PATH，不修改共享解释器 | [统一后端实机验证](../../env-worker-deep-dive/knowledge/01-架构与执行/02-统一执行_EnvRouter与容器及预算策略.md#4-真实-docker-gpu-任务验证)保留首次失败、环境修复和两种模式通过证据 |
| 显存占位结果被误写成原生压力或小显卡性能 | 外部分配只改变剩余可用显存，没有改变设备算力、带宽或原生任务需求 | 仅在用户明确要求时注入占位，保存 PID/创建时间/UUID，限制持有时间，监控确认两组全程保持占位，按相同模型、输入和并发比较。失败更快不是提速 | [高低可用显存对照](../../env-worker-deep-dive/experiments/history/05-历史对照_同任务多协程GPU并发.md#10-固定-off-与修复后-on-的容量压力对照) |
| 无计算进程，NVML 却显示数百 MiB used | 本节点旧接口 used 包含驱动保留内存，新接口分离 used 与 reserved | 用 NVML v2 区分驱动保留量和实际进程占用，并核对 UUID、进程和物理释放。不得按 index 直接拼设备 minor | 本次空闲 used 约 0.19 MiB，另有约 586 MiB reserved，已按接口区分 |
| 账本不超额，却不能保证所有容器物理资源都受限 | 每个租约可含主容器、独立评分器及网络辅助容器；sidecar 没有单独 CPU/内存上限 | 同时核对账本和 Docker inspect 的真实限制与归属；未覆盖的开销、排队和跨 worker 行为必须列为边界 | 主容器限制已现场验证；sidecar 缺少单独硬上限仍未解决 |
| 结果文件读取失败或图中出现不属于本轮的故障说明 | 读到了尚未写完整的 JSON；旧绘图逻辑写死历史 OOM | 运行中将不完整文件视为未完成；收尾核对完整性。缺失数据不补造，故障标签从本轮日志提取，保存运行时脚本快照 | 绘图硬编码已修复；读取规则补入 AGENTS |

**两个必须记住的具体例子。**

1. **显存交接：进程退出只是中间状态。** OFF 的两步已成功完成，下一组启动前却读到 GPU 0/1 仍有62087 / 58523 MiB的占用，因此 ON 预检拒绝。随后显存清空。正确动作是保留这个拒绝记录、核实释放、继续未开始的 ON；重跑已经成功的 OFF 会浪费另一轮模型初始化和采样成本。此处只允许等待本次清理的驱动延迟，不能假定任何占用都会自动消失。
2. **账本验证：观测到释放，不等于观测到排队。** 每任务声明 4 CPU、8 GiB，四个任务记账为 16 CPU、32 GiB；一个结束后降为 12 CPU、24 GiB，最后归零。最终 782 份快照中记账一致、没有越界，但最多只有四个请求，等待峰值为 0。它证明实际记账和释放有效，却没有触发“第五个请求等待”的条件；更不能证明任务容器使用 GPU 时显存碎片会减少。

**下次开跑前填写的最小验收卡。** 以下是执行约束模板，不是已经自动实现的全阶段 watchdog；现有训练脚本的 1440 秒主要约束训练子进程，环境激活、Ray 初始化和清理也需要纳入总等待预算。

```text
待验证结论：功能接通 / 预算准入 / 超额排队 / GPU 借还 / 训练性能（选择实际目标）
触发条件：哪个输入会让被测机制真正发生？OFF 已有哪些保护？
必要证据：原始任务评分、目标训练 step、账本/容器/设备观测、退出码
固定配置：模型、数据、奖励键、种子、并发、长度、设备 UUID、代码与依赖来源
预算：环境与初始化时间；任务与评分时间；训练步数；总墙钟；清理时间；重试次数
通过/失败停止条件：写明，不能运行中追加“必须效果更好”
资源归属与释放：本次进程/actor/lease/Compose project；物理释放如何核验
统计口径：初始化、采样与评分、优化更新、清理分别计时；缺失观测怎样处理
```

进度更新应交代“正在初始化 / 已启动任务 / 已有评分 / 已完成第几个更新 / 正在清理”，并给出日志证据；不能只说“在跑”。临时占位要另列状态和自动到期时间，不能算训练进度。节点身份要用路由源地址、GPU UUID 等现场依据确认，相同 hostname 不能当作同一台机器。

**现有修复的源码与可复核证据。** 以下源码已经实际读取核对；它们若有理解上的问题，可以随时追问。真实系统的全局协作图和逐步阅读路径沿用上述实验报告，不在本节另造一套架构。

| 规则对应位置 | 源码或证据 |
|---|---|
| 运行中监控失败不直接杀训练 | [sample_gpu](../../env-worker-deep-dive/env-service-verification/scripts/science_training_ab.py#L197)、[历史遥测回归](../../env-worker-deep-dive/env-service-verification/results/science-training-ab-20261016-retry/telemetry-regression.json) |
| 启动前拒绝占用、结束后有界观察释放 | [require_idle_gpus / wait_for_gpu_release](../../env-worker-deep-dive/env-service-verification/scripts/science_training_ab.py#L212)、[拒绝记录](../../env-worker-deep-dive/env-service-verification/results/science-training-ab-20261016-live/on-preflight-rejected/launch.json)、[定向回归](../../env-worker-deep-dive/env-service-verification/results/science-training-ab-20261016-live/handoff-regression.json) |
| 先清理本次容器，再归还租约 | [runner finally](../../../examples/sciaccel_rl/runner.py#L610)、历史清理回归（本地资料，未随仓库发布） |
| 训练奖励字段 | [compute_score](../../../examples/sciaccel_rl/reward.py#L44)、[实际数据键](../../env-worker-deep-dive/env-service-verification/results/science-training-ab-20261016-live/training-reward-keys.json) |
| 最终成功与边界 | [结果统计](../../env-worker-deep-dive/env-service-verification/results/science-training-ab-20261016-live/experiment-status.json)、[容器限制](../../env-worker-deep-dive/env-service-verification/results/science-training-ab-20261016-live/on/docker-admission-evidence.json)、[物理清理](../../env-worker-deep-dive/env-service-verification/results/science-training-ab-20261016-live/cleanup-verified.json) |

需要学习准入机制时，可运行已有的 [unit_fragmentation_demo.py](../../env-worker-deep-dive/env-service-verification/scripts/unit_fragmentation_demo.py)：它用教学需求调用真实账本，只需要 CPU，不启动 Docker 或训练；运行方式和预期结果见 [unit 粒度说明](../../env-worker-deep-dive/experiments/history/02-历史对照_Science资源账本与Unit余量.md)。本次没有重跑这个演示，也没有把历史回归成功写成今天重新执行通过。

**持久化方式。** 根目录 AGENTS.md（本地资料，未随仓库发布） 保存运行前必须读本节的入口与简明规则；当天 memory（本地资料，未随仓库发布） 保存复盘日期、范围和链接。以后新增教训优先维护本指南，避免让日记、实验报告和运行规则各写一套不一致的结论。


### 17.1 近期连续失败暴露的启动检查缺口

**核心经验：把验证对象换成“最终生成的程序与配置在实际节点上能否执行”，并在缩小实验时保留完整的数据收发关系。** 最近的失败同时包含准备失败、完整链路先导失败和工作量完成后的控制审计失败，应分层统计。这里没有把缺少完整分母的日志汇总成失败率，也不把这些工程问题直接解释为某个GPU调度算法较慢。

#### 哪些问题本可提前拦住

| 已有证据 | 原因与当时的检查缺口 | 下次必须留下的最小证据 |
|---|---|---|
| 异质r1准备时 `git archive` 失败，零GPU工作 | 作者目录只有展开的源码，缺少Git对象；目录存在不满足导出固定提交的要求 | 在准备所在节点执行 `git cat-file -e <commit>^{commit}`，确认所需对象可读 |
| 异质r2完成12个工具案例、24条命令，随后训练解释器不存在 | 新作者checkout放在不同父目录，准备器按并列目录约定拼出了错误解释器路径；提前导入另一个Python无法验证最终命令 | 检查生成的 `launch.sh`，在执行节点验证其解释器可执行、必要依赖和头文件存在，并用同一解释器导入实际模块。`bash -n` 只检查语法 |
| 异质r3真实加载模型后，奖励进程报预期1序列、收到2序列 | 把先导缩到4题组，但仍用8个奖励进程；没有一起检查消息包大小与接收额度 | 由最终配置展开题组、每组轨迹、总序列、奖励/训练并行数与消息包大小，使用真实收发方法做CPU契约检查 |
| 十步DynaRL工作量和清理完成，但控制器记录拒绝连接 | 监控缺少与最终结束的明确握手；历史首错缺精确端点和时间，关闭竞争是主要嫌疑，CPU机制已复现 | 正常结束、在途查询、运行中故障分别验收，保存最终握手、首次错误时间/端点与清理结果。真实vLLM链路另验 |
| 语言场景Episode在第二步停于显存释放检查 | 启动后竞争进程出现在八张GPU，GPU 0总占用超过训练接回前的8192 MiB上限。之后的Ray Dashboard拒绝连接发生在退出过程中 | 对齐失败前后GPU PID、总占用与原始首错，再检查容器和GPU释放收据。现场空闲后可以在新目录恢复，保留显存检查；通过验收且条件匹配的独立校准可复用 |
| 异质r4真实训练和清理完成，但验收缺少原环境卡上的生成记录 | 过滤不适合吞吐拟合的跨调卡请求时，也丢弃了执行证据 | 先保存全部完成事件，再筛选吞吐样本。回归覆盖正在调卡及卡数相同但分配版本变化两类条件；r6一步实机严格验收通过，10条跨调卡生成记录保留且仍排除于吞吐拟合 |
| 异质r6校准报 `Token id 151897 is out of vocabulary` | 模型有151936输出行，实际词表只定义151665个编号；采样未屏蔽额外位置，下一轮上下文被输入校验拒绝 | 最终启动脚本用实际模型、tokenizer及解释器核对完整编号集合、特殊token和模型尺寸；采样按实际集合限制，普通和迁移续写均验证输入/输出并保存失败请求。63项CPU回归通过，r7同正式批量的一步真实链路与物理清理通过；后续性能组仍独立验收 |
| 新保护夜间r1被观察器JSONDecodeError误停 | 非关键进度解析与任务控制共用异常退出路径，导致随后取消两台任务。写端已有临时文件替换，异常字节未保存，底层读取原因尚未定位 | 进度观察单独进程运行，缺失/解析失败明确标为未知并下次继续，最终完成收据仍严格验收。CPU先覆盖部分JSON恢复及损坏完成收据拒绝，再启动GPU |
| 容器删除连续返回“正在删除”，组状态留在running | 删除请求和最终消失是两个时点；异常后状态写入过晚 | 故障状态先落盘；本轮归属容器删除最多3次、总等待30秒，查询确认消失才记成功，超时保留失败。CPU覆盖延迟消失和持续残留，旧失败收据保留，后续物理检查单列 |
| 本机共享挂载报EDQUOT，另一个节点能写同一路径；一次写入中断截断测试文件 | 写入能力有节点差异，未先验证实际写入；直接覆盖旧文件会在失败时破坏原内容。挂载差异根因仍待查 | 在准备与执行节点做本次目录的小文件写入、读回、重命名和删除检查。重要文件先保存备份、写临时文件成功再替换 |

证据和各次修改保存在[研究主文档的异质验证与故障解释](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#异质任务怎样检验分卡策略)。r1/r2/r3各自的原始输出保留，后续修复不热换旧快照。r4中的32种批量检查直接执行作者接收函数，34项项目测试属于CPU回归；这些结果覆盖其各自范围，完整链路结果以该轮严格收据为准。

推理压力校准在正式派发前拦住了两处启动问题。准备脚本直接执行时，解释器从已有安装加载了 PSRL，报缺少工作树中的 `dynarl_policy`。在激活环境后将目标仓库放入 `PYTHONPATH`，并当场打印 `psrl.__file__` 验证来源。该节点的驱动拒绝 CSV 查询中的 `minor_number`，改用 `nvidia-smi -q -x` 读取 UUID 与 minor 映射，再与列出利用率的 CSV 按 UUID 核对。修正后二者都在 245 通过，八卡 CUDA 与 Docker 网络检查通过，随后启动校准。 [GPU 查询原始错误](../../env-worker-deep-dive/env-service-verification/results/author-fair-inference-pressure-245-20261210-r1-calibration/launch-gpu-query-unsupported.txt) · [实际解释器与 CUDA 检查](../../env-worker-deep-dive/env-service-verification/results/author-fair-inference-pressure-245-20261210-r1-calibration/preflight-actual-runtime.txt)

推理压力正式对照启动时，独立观察器比监督器先运行，写入尚未创建的结果目录时退出。观察器现在在既有预算内等待目录出现，随后开始读写进度。CPU 回归复现了旧版异常与新版恢复，245 上已重启观察器，正式对照继续运行。 [首次异常](../../env-worker-deep-dive/env-service-verification/results/author-fair-inference-pressure-245-20261210-r1-calibration/formal-observer.log) · [恢复后的观察状态](../../env-worker-deep-dive/env-service-verification/results/author-fair-inference-pressure-245-20261210-r1/observation-status.json)

#### 为什么“小一点”也要重新检查配置

沿本次4题组先导看：每个题组产生2条轨迹，8条序列按题组打成4包，每包2条。配置8个CPU奖励进程时，每个进程只分到1条接收额度，收到第一包就超过额度。修复改为4个奖励进程，每个恰好收一整包。这个变化与GPU借还策略无关。

[![小规模先导需要保持完整题组接收额度](../../_static/img/experiment-batch-contract.png)](../../_static/img/experiment-batch-contract.png)

图中每个方块是一条序列，颜色区分题组，边框代表一个接收进程的额度。上面的失败设置中，同一包第二条序列越过额度；下面修复后，每个边框容纳一整包。选择奖励进程数量时，先保证题组可完整分配，再考虑CPU并行度。

以每组2条轨迹为例：4题组×2＝8条序列，旧配置8÷8＝每进程1条，小于每包2条；改为4个进程后8÷4＝每进程2条。正式16题组则是32÷8＝每进程4条，能接收两个完整题组，所以保留8个进程。这些数值来自本地Science消息协议，不要求其他后端都按两条打包。换后端或修改消息粒度时，应检查实际接口而非套用本例数字。

#### 下一轮怎样按成本顺序检查

1. **先回顾，再生成配置。** 新任务、恢复中断、切换节点/依赖/工作量、修复后重试时，读适用规则、本节和相关最新故障。当前上下文内已经核对且未变化的部分可复用。日期日志仅作索引，主题文档维护当前要求。
2. **先检查零GPU即可发现的问题。** 固定当前源码与依赖来源，在实际准备/执行节点核对Git对象、最终启动命令、真实解释器、导入路径、任务资源、输出可写性、批量收发关系以及模型输出行与完整token编号集合。模型维度大于词表时采样必须屏蔽未定义位置；仅检查最大编号不足以覆盖有空洞的词表。CPU测试应覆盖本轮改变的参数组合，测试数量不替代覆盖说明。 更换生成后端时对照原路径的启动钩子：本次PSRL已有veRL词表外logits屏蔽，原生RLinf共同底座绕过该启动路径，Science桥曾漏补等价限制。 接口审查同时覆盖超时是否传播取消、abort失败后的状态、普通/流式结束版本校验、累计上下文、旧探针的worker字段；主目录已补取消传播、失败隔离、返回版本校验和上下文限制，75项CPU回归与新冻结版一步真实GPU链路均通过；中止失败等故障注入仍限CPU，真实版本与部署范围按证据分别记录。原保护的适用性与修复原理见[边界审查](../../env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#原生接入边界审查)。当前队列保持自动重试0，工具操作重试前需确认执行结果，避免重复副作用。校准与评估使用独立样本时，分别核对对应样本清单，不能要求两者哈希相同；跨节点复用证据须同时说明实际节点验证和数据覆盖。
3. **先验必要的完整短链路。** 按目标选择最小真实验证；若下一步要对比训练速度，先覆盖工具执行、轨迹组装、奖励接收、训练更新、版本交接、最终监控握手与清理。仅验证容器时无需追加训练。已经通过的部分可在版本、配置、数据和节点条件一致时复用，记录依据。
4. **凭完成收据放行后续组。** 同时核对退出码、实际工作量、控制器状态、最终握手和物理清理。进程存活、模型加载成功、工具有评分分别只是阶段状态。失败停止后续大组，保留有界预算与重试次数；某组已成功时不默认整轮重跑。
5. **先找首错，再解释连锁报错。** 非关键遥测的读取失败不应触发实验取消，进度观察与执行控制分离，最终完成/清理收据保持严格。 对齐第一条异常、组件、端点、时间与退出顺序。相同的Errno 111既可能来自vLLM Unix入口，也可能来自未启用的Ray Dashboard HTTP入口，应按调用栈分别判断。GPU物理归还暂未确认时维持隔离，最终释放由外层清理证据确认。
6. **修改后验证，再归档。** 保存旧失败与新回归，优先证明旧设置会失败、新设置通过。更新对应主文档和短规则，记录仍待验的真实路径。为总结经验无需重新启动训练，后台运行快照也保持冻结。

每次启动记录最少关联：已读主文档及章节、代码和配置指纹、实际节点与解释器/依赖来源、工作量换算、必要预检的结果与证据路径、复用或未覆盖的条件、时间/重试预算以及最终清理判据。可以复用现有 `protocol.json`、源码清单和预检日志，不强制新增重复文件。**本节是持续执行要求；目前启动脚本已有部分检查，全部条件尚未被一个自动检查器统一覆盖，缺项由执行者补查并保存证据。**

记忆机制和读取范围见[长期记忆何时会被读取](../../tools/codex/01-智能体配置_Rule与Memory及Skill.md#长期记忆是否每条消息都会重读)。本次复盘只维护规则与文档，未新增或重启GPU实验。

## 18. 跨任务池压力实验与事件循环归属

**基线更新约定**：本节 OFF 保留历史整卡锁对照含义。后续 EnvRouter / Env Service 调度主基线统一为“静态环境卡池＋episode 持卡＋容量不足排队”，与改进组使用同次冻结代码，不共享推理余量或动态改变分卡，command 静态池只作单列消融。`0eeead861ffafed6bf31c962d259fd847775dcf9` 不再是后续默认基线，旧实验仍保留原版本和保护机制，不追改标签。工作量未全部完成时不算完整加速比，具体协议和最新证据见[资源分区实验](../../env-worker-deep-dive/experiments/09-资源分区_静态卡池与推理余量共享.md#统一基线与读表方法)。

这轮使用相同 science 任务副本、同等 CUDA 压力比较 OFF/ON，详细数值、图解、源码和可运行复现统一维护在 [GPU 压力实验报告](../../env-worker-deep-dive/experiments/history/03-历史对照_Science跨任务池显存竞争.md)。与第 17 节此前的 CPU 容器对照是不同实验。

| 下次必须检查的点 | 本次发现的机制 | 执行动作与验证边界 |
|---|---|---|
| 基线必须读当前实现 | OFF 已有整卡锁，但锁池按 jobs_dir 分组，不能保证跨目录互斥 | 保留原有基线，不移除保护来制造优势；不同池必须共同接入同一个 Router 才共享账本 |
| 每一个采集脚本都要容错 | 短对照 helper 沿用了未处理 nvidia-smi 超时的逻辑，任务完成却丢失汇总 | 不能只修训练主脚本而漏掉 helper；保留原始 trial 结果，监控失败与任务失败分开记录 |
| 自定义代理遵循 Harbor 退出契约 | 普通异常会跳过正常 verifier 流程；stderr 还可能是 None | 真实非零命令退出用标准代理退出异常上报，空输出安全处理，不手工填零奖励 |
| 网络连接归属事件循环 | actor 循环和 Harbor 线程共用全局 aiohttp client，可把传输对象带到错误线程 | 已改成每循环独立连接池；CPU 双线程真实 HTTP 回归通过，完整 GPU 训练尚未回归 |
| 原生异常不能只看 Ray 通用提示 | ON worker core 显示 uvloop/libuv 读回调 SIGSEGV，不是已证实的 CUDA OOM | 保存 stderr、core 栈和依赖来源；确定下游无法推进就停止占用，不空等到超时 |
| 不等长实验不能伪装成完整配对 | OFF 四步完成、ON 两步后崩溃 | 展示等量前缀及全部实际点，同时披露崩溃；不补造缺失 step，不据此前缀宣称长期稳定 |

具体例子：同一个进程中循环 A 创建 client P，循环 B 调用旧全局获取函数也拿到 P，但 `P._loop` 仍是 A。修复后 A、B 分别获得自己的连接池，A 关闭时 B 的实际 HTTP 请求仍成功。该 CPU 检查验证了对象归属缺陷及修复；它没有再次触发或排除所有可能的原生段错误。完整流程与源码映射见 [报告第 8 节](../../env-worker-deep-dive/experiments/history/03-历史对照_Science跨任务池显存竞争.md#8-on-段错误调查与-http-连接池修复)。

优先运行 `PYTHONPATH=. python -m pytest tests/utils/test_http_loop_ownership.py -q`（在激活的项目环境、`psrl/` 仓库目录内）。本次三个测试通过，包含 asyncio 与 uvloop 两种组合共 162 次本地 HTTP 请求。不要把该结果写成修复后四步训练通过，也不要为验证连接池修复默认重启整套长训练。

## 19. 本机 Docker 挂起原因排查（2026-10-20）

这次历史故障定位到挂载清理与写回等待，包含 Z 主线程、D 状态残留线程、fuse-overlayfs 及 sync 的观测。完整解释与原始证据见[Docker 存储挂起记录](incidents/01-Docker故障_2026年10月20日存储挂起.md#19-本机-docker-挂起原因排查2026-10-20)。

## 20. Docker 恢复尝试与 inode 补充（2026-10-20）

独立本地 data-root 与 overlay2 通过最小 CPU 容器运行、读写和清理；当时默认服务入口未切换。失败尝试、测试边界和最终收尾见[恢复记录](incidents/01-Docker故障_2026年10月20日存储挂起.md#20-docker-恢复尝试与-inode-补充2026-10-20)。
