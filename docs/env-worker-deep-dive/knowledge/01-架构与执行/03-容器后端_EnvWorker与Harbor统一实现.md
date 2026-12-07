# 容器后端：EnvWorker与Harbor统一实现

> **核心结论**：`EnvWorkerEnvironment` 让 Harbor 保留任务编排、评分与产物收集，由 EnvWorker 实现容器生命周期、命令和文件传输。当前原生与 Compose 提供者已共用托管 GPU 作业执行层。整体结构先读[当前设计](01-Env架构_现状与完整执行流程.md)，本文展开适配契约与阶段验证。

**Docker 入门从第 0 节开始。** 前半沿会话 A 解释镜像、容器与查询修复，后半用普通笔记网站解释“后端”与 daemon、容器网络、镜像发布、数据卷和健康检查。第0.7.1节沿真实会话解释子网池耗尽、修复与预检边界。Compose 创建和执行路径仍保留，查询已有容器改为直接访问本机 Docker API。历史 10 秒卡顿的内部原因尚未查明。
>
> **能力边界**：受管 GPU 绑定已接入，普通 shell 失败清理与 MPS 逐作业取消是不同路径。原生提供者仍要求预构建单容器及受支持的网络配置，没有统一 Compose 构建、全部网络策略或远程 worker 池。第 5、7 节保留 CPU 验证及修复前证据，生命周期修复见[修复与 science 验证](../../experiments/05-容器后端_原生实现修复与Science验证.md)，当前 GPU 接入见[统一执行层第 9 节](02-统一执行_EnvRouter与容器及预算策略.md#9-两种容器创建方式共用托管执行层)。

> **长任务期限语义**：Harbor 未传单条命令期限时，原生执行不再附加 EnvWorker 的默认期限，由 Harbor 外层控制。显式期限和取消仍生效。真实 autoresearch episode 验证与问题复现见[长任务记录](../../experiments/gpu-benchmarks/01-任务验收_结果与证据导航.md#原生-env-的-episode-长任务验证)。


## 目录

- [0. Docker 基础：一次会话怎样找到并使用容器](#0-docker-基础一次会话怎样找到并使用容器)
  - [0.1 镜像、容器和后台服务分别是什么](#01-镜像容器和后台服务分别是什么)
  - [0.2 Compose 怎样把配置变成环境](#02-compose-怎样把配置变成环境)
  - [0.3 本次修改怎样缩短查询路径](#03-本次修改怎样缩短查询路径)
  - [0.4 怎样重试和定位超时才可靠](#04-怎样重试和定位超时才可靠)
  - [0.5 命令结束后文件、主存和显存分别怎样变化](#05-命令结束后文件主存和显存分别怎样变化)
  - [0.6 网站后端与 Docker daemon 是同一回事吗](#06-网站后端与-docker-daemon-是同一回事吗)
  - [0.7 两个容器怎样通过网络联系](#07-两个容器怎样通过网络联系)
  - [0.7.1 为什么GPU空闲时仍会耗尽容器子网](#071-为什么gpu空闲时仍会耗尽容器子网)
  - [0.8 Dockerfile、镜像发布和数据卷怎样配合](#08-dockerfile镜像发布和数据卷怎样配合)
  - [0.9 启动、健康、重启分别保证什么](#09-启动健康重启分别保证什么)
  - [0.10 其他常见用途和分层排错方法](#010-其他常见用途和分层排错方法)
  - [0.11 证据、实现位置与延伸阅读](#011-证据实现位置与延伸阅读)
- [1. 全局关系：统一哪一层](#1-全局关系统一哪一层)
- [2. 具体难点：相同容器，不同执行语义](#2-具体难点相同容器不同执行语义)
- [3. 文件、资源与清理契约](#3-文件资源与清理契约)
- [4. 跟着图读源码](#4-跟着图读源码)
- [5. 可运行验证与 Results](#5-可运行验证与-results)
- [6. 自主管理的自由度、成本与后续边界](#6-自主管理的自由度成本与后续边界)
  - [6.1 从逐轨迹建容器到复用工具槽位](#61-从逐轨迹建容器到复用工具槽位)
  - [6.2 与 RLinf 工具池相比，先核对实际并发再优化复用](#62-与-rlinf-工具池相比先核对实际并发再优化复用)
  - [6.3 让容器在两条命令之间服务其他轨迹](#63-让容器在两条命令之间服务其他轨迹)
- [7. 后续修复优先级与生命周期故障复现](#7-后续修复优先级与生命周期故障复现)

## 0. Docker 基础：一次会话怎样找到并使用容器

固定一个教学场景：rollout **A** 有自己的环境，Compose 项目名为 **episode-a**，其中 **main** 服务对应容器 **C1**，PSRL 给它的资源租约为 **L-A**。A 先执行模型适配命令，写出 `/artifact/adapter.bin`；下一轮再执行验证命令，读取这个文件。C1 是方便讲解的代号，真实 Docker 容器 ID 是完整的 64 位十六进制字符串。

下面假设在同一台 Linux 主机上采用 direct command：每条 Python 命令启动独立进程，完成后退出。它解释普通命令的生命周期；显式保留 Python 常驻进程的模式另有状态和清理协议，不能套用“每条命令都退出”的前提。

### 0.1 镜像、容器和后台服务分别是什么

先看 A 的环境包含哪些对象，以及谁真正接收管理请求。

[![Compose、镜像、容器和宿主机目录的关系](../../experiments/docker-objects-explained.png)](../../experiments/docker-objects-explained.svg)

**镜像是创建环境的文件模板。** 它可以包含 Python、系统库和预装依赖。创建 C1 时，Docker 基于镜像准备文件系统，并给 C1 添加自己的可写层。镜像本身不会执行模型；运行在 C1 中的 Python 进程才会加载模型、申请主存和显存。

**容器是带有隔离边界的运行环境。** 在这里，它与宿主机共用 Linux 内核。Linux 的 namespace（命名空间）让进程看到各自的进程列表、网络等视图，cgroup（资源控制组）用于约束和统计 CPU、主存等资源。用户能在容器里看到类似一台独立机器的环境，但创建容器不必启动一套独立操作系统内核。[Docker 隔离机制](https://docs.docker.com/engine/security/)

**dockerd 是常驻后台的 Docker 服务。** 它管理当前有哪些容器、容器是否运行，并接收创建、查询、执行和删除请求。终端里的 `docker` 是客户端：它把用户命令转成 API 请求，交给后台服务。客户端退出后，后台仍可继续管理容器。[Docker Engine 架构](https://docs.docker.com/engine/)

本机请求通常通过 `/var/run/docker.sock` 发送。它是 Unix socket：同一台机器上两个进程交换请求和响应的通信入口。路径看起来像文件，但不能把读取它理解成读取一份容器清单；客户端要按 Docker API 协议发请求，由后台服务生成回答。

图中的宿主机目录映射称为 **bind mount（绑定挂载）**。例如宿主机 `./artifact` 映射为 C1 的 `/artifact`，C1 写 `/artifact/adapter.bin` 就会写到对应宿主机目录。它与 C1 自己的可写层有不同的保留期限，见第 0.5 节。

### 0.2 Compose 怎样把配置变成环境

**Compose 是根据配置管理一组容器的工具。** 它读取 YAML，知道应该使用什么镜像、运行什么启动命令、挂载哪些目录、连接哪些网络，再调用 Docker 后台服务完成部署。只有一个容器也可以使用 Compose；多个配套服务时，它能把配置集中管理。[Compose 应用模型](https://docs.docker.com/compose/intro/compose-application-model/)

| 名称 | 在 A 中是什么 | 为什么需要区分 |
|---|---|---|
| Project，项目 | `episode-a` | 标识这一次部署；另一条 rollout 可以有另一个项目 |
| Service，服务 | `main` | 配置里的角色名称；很多项目都可以有自己的 `main` |
| Image，镜像 | 包含 Python 和依赖的模板 | 多个容器可由同一镜像创建 |
| Container，容器 | 当前运行实例 C1 | 重建会产生新实例 C2，ID 随之改变 |
| Lease，租约 | PSRL 的 `L-A` | 记录本次资源归属；是我们添加的身份信息，不是 Compose 内建调度机制 |

下面是**未执行的 Linux 教学配置**，只展示对象关系。它没有实际 science 所需的依赖、GPU 权限或资源限制，不能作为生产任务配置：

```yaml
services:
  main:
    image: python:3.12-slim
    command: ["sleep", "infinity"]
    working_dir: /work
    volumes:
      - ./work:/work
      - ./artifact:/artifact
    labels:
      psrl.env_lease: L-A
```

`image` 指定模板；`sleep infinity` 让容器的主进程保持运行，以便后续进入同一容器执行命令；`working_dir` 指定工作目录；两项 `volumes` 把宿主机目录映射进去。这里 `volumes` 是配置字段，这两项具体使用的是 bind mount。`labels` 是附在容器上的键值元数据，供查询和归属核对。

如果配置保存为 `compose.yaml`，以下命令中的 `-p episode-a` 指定项目，`-f compose.yaml` 指定配置。下表只解释操作，本文没有执行这些命令：

| 命令 | 对 A 的实际作用 |
|---|---|
| `docker compose -p episode-a -f compose.yaml up -d` | 创建并启动这组服务，后台运行 |
| `docker compose -p episode-a -f compose.yaml ps -q main` | 查询当前 `main` 容器的 ID，不运行模型 |
| `docker compose -p episode-a -f compose.yaml exec -T main python task.py` | 在已运行的 C1 中启动一个 Python 命令；`-T` 关闭伪终端分配，适合程序调用 |
| `docker compose -p episode-a -f compose.yaml stop` | 停止容器，保留容器对象及其可写层 |
| `docker compose -p episode-a -f compose.yaml down` | 删除这组容器并清理相应项目网络；这里绑定到宿主机的文件仍保留 |

Compose 自动附加项目和服务标签，例如 `com.docker.compose.project=episode-a`、`com.docker.compose.service=main`。这使我们可以从后台查出“项目 A 的 main”，不用猜容器名称，也不用依赖名称中的序号。这些 Compose 保留标签由 Compose 维护，我们的 YAML 只添加 PSRL 自己的归属标签。[Compose 标签](https://docs.docker.com/reference/compose-file/container-spec/#labels) · [Compose ps](https://docs.docker.com/reference/cli/docker/compose/ps/)

如果任务还需要网络代理等辅助服务，可以在同一项目下增加另一个 service；它对应独立的辅助容器，常称 sidecar。sidecar 有自己的进程和资源消耗，不能只限制和回收 `main` 就当作整个环境已经清理完成。是否存在辅助容器取决于实际配置。

### 0.3 本次修改怎样缩短查询路径

回到 A：C1 已经创建好，A 想执行下一条 GPU 命令。PSRL 需要先知道它操作的具体容器 ID，才能继续核对身份、申请 GPU 和控制设备访问。

[![同一个容器身份查询的修改前后路径](../../experiments/docker-lookup-paths-explained.png)](../../experiments/docker-lookup-paths-explained.svg)

**之前的路径**由 PSRL 调用 Harbor 的 Compose 封装，启动 `docker compose ... ps -q main` 子进程，等待输出并解析 ID。这个查询要经过 Docker 命令行客户端、Compose 插件启动与配置读取，最终仍然向 dockerd 查询当前容器。

**现在的路径**由 PSRL 的 Python 代码直接向本机 Docker API 请求容器列表，使用项目、服务和租约标签筛选；调用方提供 actor 身份时也核对该标签。返回后要求结果恰好一个、状态为运行中、标签相符、ID 完整有效。于是 A 得到的是当前属于自己的 C1，随后进入原有 GPU 准入与执行流程。

这项改变适合一个明确条件：我们只需要查询已经存在的实例，不需要为这个查询重新解释整份部署配置。**Compose 仍负责相应后端的创建、启动和实际命令执行；本次替换的是查 ID 的入口。** dockerd 也仍是同一个服务，若后台持续阻塞，直接 API 同样可能超时。

每次调用都重新查询当前实例，不缓存 C1。如果发生重建，下一次应查到 C2。项目名和服务名能保持不变，但容器 ID 代表具体一代实例。查询完成与 GPU 准入之间仍可能发生状态变化，因此后续节点准入继续核对容器状态和归属，查询结果不能当作永久有效的执行许可。

### 0.4 怎样重试和定位超时才可靠

历史故障里，Python 已创建查询子进程，卡在等待它输出和退出的 `communicate()`。内部 10 秒计时覆盖这段等待，不包括此前 Python 组装命令和创建子进程的时间。这个异常栈只说明“查询子进程没有在期限内完成”，看不到里面到底在等插件、配置、后台响应还是其他系统资源。

因此要同时改进**恢复方式**和**可观测性**：前者让短暂故障有机会自行恢复，后者让再次失败时能判断卡在哪一步。

| 改动 | 沿 A 的例子看它解决什么 |
|---|---|
| 有界的只读查询重试 | 第一次查询因临时连接或响应异常失败，可以再问一次 C1 是谁；不会再执行一遍模型适配 |
| 身份异常立即拒绝 | 查不到、查到多个或归属不符时，不能随便选一个容器替 A 执行 |
| 查询内部记录 | 区分连接 socket、等待响应头、读取响应体、校验结果；能缩小故障范围 |
| 完整执行阶段记录 | 区分本地排队、等待上次归还、查容器、GPU 准入、执行和回收；保留首次失败阶段 |
| 超时来源分类 | 下游某项操作超时记为 `operation_timeout`；公共 Agent 包装层自己的总期限到期才记为 `trajectory_timeout` |

当前查询最多两次，每次请求最多 10 秒，中间间隔 0.25 秒，并服从上层剩余准入预算和整轨迹期限。例如**教学假设** A 的准入只剩 6 秒，那么外层到期就会取消查询，不能因为底层允许两次尝试就再等待二十多秒。只有指定临时故障可重试，调用方取消会停止重试。

为什么只重试查询？因为“没收到回复”与“服务端没执行”是两件事。再次读容器列表不会额外训练一次模型；但如果 A 的适配命令已经写了文件，只是回复丢失，自动重发命令可能重复更新模型或覆盖产物。要让写操作安全重试，需要额外的作业身份、去重和完成状态协议。本次没有增加环境命令自动重放。

新的 trace 仍只记录客户端可见边界。若它显示请求已发出、一直没有响应头，可以判断等待发生在服务响应阶段；具体是 dockerd 内部哪把锁、哪项 I/O 或 CPU 调度导致，还需服务端对应时段的证据。历史故障没有足够的这些记录，不能靠后来成功请求的 trace 反推唯一根因。

### 0.5 命令结束后文件、主存和显存分别怎样变化

这关系到我们为什么保留一个 rollout 的容器，却又允许 command 模式逐命令归还 GPU。沿用 A、C1 和同一个产物文件：

[![同一个容器中两条命令的文件与内存生命周期](../../experiments/docker-state-lifetimes-explained.png)](../../experiments/docker-state-lifetimes-explained.svg)

第一条命令启动 Python 进程 **P1**，把模型加载到主存与 GPU，完成适配并写出 `/artifact/adapter.bin`。P1 完全退出后，其进程内状态结束；Env 还需确认本作业的 GPU 进程、设备访问与物理资源已经按协议回收，才归还预算。C1 的保活主进程仍运行，因此容器可以保留。

第二条命令在同一个 C1 中启动新 Python 进程 **P2**。它能读取之前的产物，但要自行加载文件、创建 Python 对象并重新申请 GPU。**文件可复用、Python 内存已消失、GPU 可以中间借给别的任务，这三件事可以同时成立。** 显式常驻 Python worker 才可能继续复用进程内模型；它必须另外管理版本有效性、内存预算和回收，不能由“容器没删”推导出来。[Docker exec 的进程语义](https://docs.docker.com/reference/cli/docker/container/exec/)

| 状态在哪里 | P1 退出、C1 保留时 | 删除 C1、创建 C2 后 |
|---|---|---|
| P1 的 Python 对象和主存 | 随 P1 退出释放 | 需要重建 |
| P1 的 GPU 上下文和显存 | 应随进程结束释放，并由 Env 核实所属作业回收 | 新作业重新申请，不能继承旧预算 |
| C1 自己可写层的文件 | 保留，可被 P2 读取 | 随 C1 删除而丢失 |
| 绑定到宿主机的 `/artifact` 文件 | 保留 | 宿主机文件保留；C2 挂载同一目录才可继续读取 |
| 宿主机缓存的镜像层 | 不受 P1 退出影响 | 可以加快重建文件环境，不会保留已加载的模型对象 |

Docker 存储机制见[存储概述](https://docs.docker.com/engine/storage/)、[容器可写层](https://docs.docker.com/engine/storage/drivers/)。有后台子进程、独立 verifier 或 sidecar 时，单个命令返回不代表整个作业的物理资源都释放；因此账本归还前的核验仍然必要。

由此可以延伸出三个判断方法：

1. **控制请求慢与 GPU 计算慢分别测。** 查 ID 属于管理请求，模型计算属于任务执行。前者的长尾足以让任务失败，却不能据此判断 GPU 算力不足。本次测量缩短的是前者。
2. **容器资源限制和 GPU 准入分别理解。** CPU、主存的 Docker 限制不能自动变成“最多使用 3 GB 显存”。设备可见性、显存准入预算和实际物理占用是不同层次，需要 Env 协议与遥测衔接。
3. **同机换 GPU 与跨机器搬环境有不同成本。** bind mount 的文件位于 Docker 后台所在的宿主机，不是发起请求的客户端。A 在同机换 GPU，可能继续用 C1 和原目录；迁到另一台机器时，容器、路径和数据可见性都要重新保证。共享存储可以帮助文件可见，但不会自动迁移进程内存。[Bind mount 的主机边界](https://docs.docker.com/engine/storage/bind-mounts/)

### 0.6 网站后端与 Docker daemon 是同一回事吗

**“后端”描述一个组件为谁提供功能，“daemon”描述一种后台服务进程。** Docker daemon 通常指 `dockerd`。它常驻接收管理请求，但“后端”这个词本身不专指它。daemon 常译为守护进程，这里的“守护”表示后台服务角色，不表示它自动保护所有应用不出错。

现在换一个明确独立于 PSRL 的教学场景：本机开发一个笔记网站，Compose 项目名为 `notebook`。浏览器展示编辑页面，`api` 服务运行 Python 业务程序，`db` 服务运行 PostgreSQL 数据库。三者分别负责显示、处理业务、保存数据。

[![网站后端与Docker后台服务处理不同请求](../../experiments/docker-web-roles.png)](../../experiments/docker-web-roles.svg)

先读上排：开发者执行 `docker compose up -d`，客户端读取配置后，请 Docker 后台创建相应容器和网络。dockerd 持续管理这些对象。一个 daemon 通常管理这台机器上的多个容器，并不需要为每个应用容器启动一个独立 dockerd。Linux Engine 的客户端、API 和常驻 daemon 关系见[官方架构](https://docs.docker.com/engine/)。Docker Desktop 的 Linux 容器还隔着一个虚拟机层，本文图示固定使用 Linux 主机。

再读下排：用户点击“保存笔记”，浏览器向 `api` 发 HTTP 请求。HTTP 是浏览器与网站交换请求和响应的协议。Python 后端检查用户身份和输入，向 `db` 发送数据库操作，再把保存结果返回浏览器。数据库查询可以使用 SQL，即描述读写数据操作的语言。dockerd 不理解“笔记”“用户”或 SQL，它管理承载这些程序的容器。正常业务请求无需逐次调用 Docker 管理 API。

| 说法 | 这里具体指什么 | 是否一定是独立常驻进程 |
|---|---|---|
| 网站前端 | 浏览器中的页面、交互代码 | 通常在浏览器中运行 |
| 网站后端 | Python 程序提供保存、查询、认证等接口 | 此例是常驻服务，也存在按请求运行的形式 |
| Docker daemon | `dockerd`，接收容器管理请求 | 是 Docker Engine 的常驻服务进程 |
| PSRL 容器后端 | 实现创建、执行、传文件、清理接口的代码模块 | 不要求是另一个 daemon，它可以只是 Python 类及调用链 |

应用后端也可以常驻，但“常驻”不会让它变成 Docker daemon。排查“后端慢”时，先问清是业务程序返回慢、Docker 查询慢，还是容器接口这一层等待慢，才能选择正确日志。

### 0.7 两个容器怎样通过网络联系

笔记网站的 `api` 和 `db` 各有自己的网络空间。端口是一个网络地址上区分服务入口的编号，例如 Python 服务监听 8000，PostgreSQL 监听 5432。此处采用 Compose 默认 bridge 网络，容器通过同一虚拟网络互相访问。

[![浏览器发布端口与容器内部服务访问](../../experiments/docker-web-network.png)](../../experiments/docker-web-network.svg)

图从上往下读。浏览器也运行在宿主机上，访问 `http://127.0.0.1:8080`。配置 `127.0.0.1:8080:8000` 表示将宿主机回环地址的 8080 端口发布到 api 容器的 8000 端口。api 程序需要监听容器内可达的接口，此例为 `0.0.0.0:8000`。该发布配置只供本机访问，其他机器不会因为此配置就能访问网站。

api 查询数据库时，使用 **`db:5432`**。Compose 的内部名称解析把 `db` 这个服务名解析到相应容器地址。两者在同一网络内，数据库无需另外发布宿主机端口。容器重建可能改变 IP，所以应用使用服务名，并在连接断开后重新连接，比记住某个容器 IP 更合适。[Compose 网络](https://docs.docker.com/compose/how-tos/networking/)

最常见的错误是让 api 连接 `localhost:5432`。在本例的默认网络隔离下，localhost 指发起连接的那个容器自身，因此 api 实际在找自己的 5432 端口。它不会自动跳到 db，也不会自动指向宿主机。只有另行配置共享主机网络等特殊模式时，这个边界才改变。

下面是笔记网站的**教学 Compose 片段**。`./api` 的业务代码、Dockerfile 和密码需要调用方另行提供，本文没有启动这个应用。

```yaml
services:
  api:
    build: ./api
    ports:
      - "127.0.0.1:8080:8000"
    environment:
      DB_HOST: db
      DB_PORT: "5432"
      DB_USER: notebook
      DB_NAME: notebook
      DB_PASSWORD: ${NOTEBOOK_DB_PASSWORD:?Set a local demo password}
    depends_on:
      db:
        condition: service_healthy
  db:
    image: postgres:16
    environment:
      POSTGRES_USER: notebook
      POSTGRES_DB: notebook
      POSTGRES_PASSWORD: ${NOTEBOOK_DB_PASSWORD:?Set a local demo password}
    volumes:
      - dbdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U notebook -d notebook"]
      interval: 2s
      timeout: 1s
      retries: 10
volumes:
  dbdata:
```

这里假定 api 程序读取这些 `DB_*` 环境变量并监听 8000，Compose 不会自动让任意程序理解这些变量。`image` 选择已有数据库镜像，`build` 表示为 api 构建镜像。`volumes` 管数据保留，`healthcheck` 与 `depends_on` 管初始就绪顺序，下面分别展开。

### 0.7.1 为什么GPU空闲时仍会耗尽容器子网

**2026年11月29日的失败发生在创建环境网络，尚未进入环境GPU命令执行。** 日志里的“没有可用且不重叠的IPv4地址池”可能来自地址空间被分完，也可能来自现有路由排除了候选范围。本次保留的31个项目网络恰好包含15个/16与16个/20子网，直接支持默认子网池耗尽。不能仅凭报错中的“不重叠”就把根因认定为某条宿主路由冲突，也不能将其解释为显存不足。

回到会话A：模型先给A一条回复，A再准备环境以执行GPU评分。这里需要同时满足容器网络、CPU/主存与GPU资源条件。Compose把A的main与辅助容器组织成一个项目，为它创建独立网络。会话B有另一个项目和网络。Docker必须先给每个网络分配一段地址，环境才可能进入后续执行。

[![会话网络、主容器、网络sidecar与GPU准入的关系](../../experiments/docker-network-admission.png)](../../experiments/docker-network-admission.svg)

图中网络sidecar是一个辅助容器，负责设置网络访问规则。**本次使用的Harbor实现让main共享sidecar的网络命名空间**，即共用网络接口、地址与规则。因此不能机械地认为每个会话的两个容器一定各占一个IP，更不能把“两种容器”算成“两张GPU”。本次失败按项目网络数触发。

这里的`no-network`表示任务的网络访问被策略限制，具体实现仍创建了网络、sidecar和共享网络空间。它不同于Docker原生的`--network none`，后者直接选择另一种网络驱动。配置里写“不允许联网”，并不能推出“部署过程不需要网络资源”。当前安装的Harbor在`_write_egress_control_services_compose_file`中设置`network_mode: service:harbor-docker-egress-control-sidecar`，这是本次图示的依据，不代表所有容器提供者都这样实现。[Docker共享网络空间](https://docs.docker.com/engine/network/#container-networks) · [Compose默认网络](https://docs.docker.com/compose/how-tos/networking/)

**地址池、子网、IP分别是什么。** 地址池是Docker可用于分配的一大片地址范围；子网是划给某个网络的一段；IP是容器在该网络中的地址。可以把它理解为先给每个项目划一个独立小区，再给小区里的容器分门牌。一个小区只住两户，也仍占用了整块划给它的地址范围。这个类比只解释分配关系，网络地址不是实际占用一块显存或磁盘。

[![默认池耗尽与划分128个小子网的容量对照](../../experiments/docker-subnet-capacity.png)](../../experiments/docker-subnet-capacity.svg)

图上方是保留的现场配置：15个/16和16个/20项目网络。每个/16包含65536个地址，每个/20包含4096个地址。虽然各个网络内部可能只用少量地址，Docker也不能把其余地址直接当成另一张独立网络的空闲子网。本次不是总共只能容纳31个容器，而是默认配置能继续划出的项目网络不够了。历史配置与运行节点改变时，这个现场数不能当作永久上限。[Docker自动子网分配](https://docs.docker.com/engine/network/#automatic-subnet-allocation)

**修复改变了怎样切分地址。** 先核对本机路由，再为本批专用daemon配置一个不冲突的/17范围，将每个新网络划为/24。IPv4有32位，`/17`表示前17位标识地址范围，剩余15位可变化；`/24`则剩余8位。所以本次容量可以手算：

- /17范围包含2的15次方，即32768个地址。
- 每个/24网络包含2的8次方，即256个地址，其中部分保留给网络、网关等用途，不是256个都能分给容器。
- 32768 ÷ 256 = **128个候选子网**。这是地址容量计算，实际仍需排除冲突范围。

本批实际配置保存在daemon配置（本地证据 `vision-network-fixed-20261129/docker-daemon.json`）。这里只重启了本批自行创建的Docker服务，保留镜像和数据目录，没有重启平台共享daemon。此前还根据Compose项目归属，删除了31个本批残留且没有容器连接的网络。**修改默认池只影响后续自动分配，不会自动改掉已有网络的地址。**

接下来做了两种验证，它们回答不同问题：

| 检查 | 实际观察 | 支持到哪里 |
|---|---|---|
| 同时创建40个独立网络 | 全部成功，随后删除 | 原来遇到的网络容量障碍已在该规模下排除 |
| 一个完整Harbor环境 | main与网络sidecar启动，挂载相同Python，CPU/主存限制和GPU挂载生效，CUDA命令返回528，清理成功 | 本次真实容器部署路径能够执行GPU代码 |
| 六组PSRL重跑 | 上一轮首组初始化时出现覆盖8卡的新增显存占用，归属未确认，已主动结束；11月30日获授权后重新启动 | 截至重新启动时尚无完成step和有效加速比，不能把前两项检查写成完整训练成功 |

第一项的40是同时存在的测试网络数；第二项的528是小型CUDA加法核的校验值。它们都不是训练效果。正式短档每组2个策略训练step，每step含10个题目组、每组2条轨迹，即目标40条完整轨迹；本任务每条轨迹含2条GPU命令与3次模型请求，目标累计80条GPU命令与120次请求。**首轮实际完成40次模型请求，却是0条完整轨迹、0条GPU命令、0个训练step。** 模型请求已完成，只能证明推理路径运行过，环境失败仍会让训练批次凑不齐。

**为什么原预检漏掉了故障。** 原来用`docker run`启动单个容器执行CUDA，验证的是镜像、Python依赖、设备和驱动。它通常复用已有默认bridge，没有为每条轨迹创建新Compose网络，也没有同时申请40个网络。单容器CUDA成功与多会话网络容量不足可以同时发生。新的预检补了同规模网络创建与完整Harbor环境，但没有额外启动长训练去“证明”一个网络配置可用。

**为什么释放显存后网络仍在。** Command模式只在命令之间归还GPU资源，会话仍保留容器、文件和网络，供下一轮回复继续使用。故而“活跃会话数”可能远大于“正在执行GPU命令数”。GPU账本允许继续准入，不能自动保证网络、文件描述符、CPU或主存还有容量。将网络数量纳入部署容量核验和会话清理，比用GPU利用率判断整个系统是否有空位更可靠。当前修复属于实验部署与监督脚本，没有新增EnvRouter的网络配额调度。

最后，后台运行只表示进程不依赖终端持续连接，不表示它不会因错误或信号退出。首轮两个静态组记录了SIGTERM，即请求进程终止的信号，发送者尚未查明。新监督器记录心跳与收到的信号，并在首次不完整组后停止后续组。判断实验是否完成，要同时看进程和新鲜心跳、完成step与轨迹数、容器和GPU清理结果，不能只读一个没有更新的`running`字段，也不能只看`nvidia-smi`空闲。

复现与边界：31个网络的现场清单（本地证据 `vision-query-fixed-20261129/failed-attempt-networks.json`） · 40网络验证（本地证据 `vision-network-fixed-20261129/network-capacity-preflight.json`） · 真实Harbor CUDA验证（本地证据 `vision-network-fixed-20261129/harbor-preflight.json`） · 新增GPU占用与停止记录（本地证据 `vision-network-fixed-20261129/interference-stop.json`） · [统一实验报告](../../experiments/13-扩展对照_八卡单批次与多负载回放.md)。这是部署可用性修复，尚不能据此声称调度性能提升。

### 0.8 Dockerfile、镜像发布和数据卷怎样配合

**Dockerfile 说明一个镜像怎么制作，Compose 说明多个服务怎么组合运行。** 前者可以描述基础镜像、安装依赖、复制代码和默认启动命令。后者描述使用哪些镜像、连什么网络、发布哪些端口、挂载哪些数据。构建是在准备文件环境，启动容器才会运行应用。[Docker 构建](https://docs.docker.com/build/concepts/overview/)

[![镜像发布与数据库卷跨容器保留](../../experiments/docker-build-volume.png)](../../experiments/docker-build-volume.svg)

图的上半部分是发布 api 的新版本。开发者修改代码，构建出 v2 镜像，再创建运行 v2 的新容器。只修改宿主机源码不会自动改掉已经复制进旧镜像的文件。开发模式如果使用 bind mount，可以直接让容器看到修改后的源码，但应用是否自动重新加载仍由应用或开发工具决定。

图的下半部分是数据库容器重建。笔记记录应写入 `dbdata` 命名卷，而不是仅依靠某个容器自己的可写层。删除旧数据库容器 D1 后，卷仍可保留。新容器 D2 挂载同一个卷，就能读取已有文件。本例明确假设数据库版本和数据格式兼容，跨大版本升级仍需要数据库自己的迁移流程。

**命名卷由 Docker 管理其存储位置，bind mount 由用户指定宿主机路径。** 两者都能让数据独立于单个容器保留。卷仍需明确清理和备份，它不会自动跨主机同步，也不会自动修复应用写坏的数据。普通 `docker compose down` 默认不删除声明的命名卷，显式 `down -v` 会请求删除相应卷，因此不能把带 `-v` 的操作当作普通停止命令。[卷的生命周期](https://docs.docker.com/engine/storage/volumes/) · [Compose down](https://docs.docker.com/reference/cli/docker/compose/down/)

镜像经常会存入 registry（镜像仓库），让测试机和部署机获取同一份软件环境。构建缓存能省去重复安装步骤，镜像缓存能减少下载，但两者都不保留应用已经加载的主存对象。实际软件版本还受镜像引用影响，标签可能被更新，严格复现通常固定镜像 digest（内容标识）并记录构建输入。

### 0.9 启动、健康、重启分别保证什么

笔记网站的数据库进程启动后，可能还要初始化磁盘目录、恢复数据，才能接受业务连接。因此“容器状态是 running”只说明主进程在运行，不能充分说明数据库已经可用。

[![数据库运行与健康就绪的同条件时间线](../../experiments/docker-readiness-timeline.png)](../../experiments/docker-readiness-timeline.svg)

图中 8 秒为**教学假设**，两组数据库初始化时间相同。上组只看 running，api 在第 1 秒连接，数据库仍在初始化，连接失败。下组先执行健康检查，确认可接受连接后再启动 api，于第 8 秒后正常连接。这多等了准备过程，但避免过早启动导致失败。

Compose 的 `depends_on` 指定依赖关系，短格式主要表达启动顺序。配合 `condition: service_healthy` 时，Compose 等待依赖的健康检查通过后再启动使用它的服务。`pg_isready` 只是数据库接收连接层面的探测，应用要求的表是否创建、权限是否正确，还需应用层检查。[启动顺序与就绪条件](https://docs.docker.com/compose/how-tos/startup-order/)

健康检查与重启策略也要分开：healthcheck 负责报告状态，普通 Docker restart policy 主要针对容器退出及相应重启条件，**仅出现 unhealthy 状态不会自动触发普通重启策略**。数据库运行一小时后仍可能掉线，api 必须处理连接错误和有界重连，初始 `depends_on` 无法承诺整个生命周期一直可用。[容器重启策略](https://docs.docker.com/engine/containers/start-containers-automatically/)

这与 PSRL 有直接联系：我们已有 Docker `/_ping` 探活和容器身份检查，不能据此认定模型已加载、依赖完全兼容、CUDA 内核可执行。不同检查回答不同问题，应该在需要它的阶段验证，避免跑完一批采样后才暴露训练兼容性错误。

### 0.10 其他常见用途和分层排错方法

| 常见场景 | Docker 带来的实际作用 | 容器何时结束 |
|---|---|---|
| 团队开发笔记网站 | 每个人用相同 api 和数据库环境，少依赖个人电脑已安装的软件 | 开发期间持续运行 |
| 持续集成 CI | 每次代码提交创建干净的测试环境，执行测试并保存报告 | 测试命令完成后退出 |
| 批量转码或数据清洗 | 固定 ffmpeg、Python 等工具版本，输入输出通过挂载目录传递 | 本批处理完成后退出 |
| 部署推理 API | 封装服务代码和依赖，持续接收模型请求 | 服务停止或故障时退出 |

这些例子说明容器既能跑长期服务，也能跑一次性任务。测试容器退出码为 0，往往说明工作成功完成，不能把所有退出都判成故障。用于 CI 的全新容器也不保证外部数据全新，若挂载了旧工作目录，旧文件仍可影响结果。

沿同一个笔记网站排错，可以从具体症状定位：

| 症状 | 首先检查哪层 | 为什么 |
|---|---|---|
| `docker ps` 本身超时 | 客户端连接、Docker daemon 与主机状态 | 尚未进入网站业务请求 |
| `docker ps` 正常，浏览器连接被拒绝 | 端口发布、api 监听地址、进程状态 | 容器存在不等于网络入口配置正确 |
| 网站返回数据库连接错误 | api 的 DB_HOST、db 健康状态、内部网络 | `localhost` 与服务名错误很常见 |
| 请求成功，重建后笔记丢失 | 数据实际写入位置、卷和挂载配置 | 可能把数据只写在旧容器可写层 |
| 网站有响应但越来越慢 | 应用日志、数据库查询、CPU／内存／磁盘压力 | 管理接口可用不能证明业务执行快 |

`docker logs` 通常查看应用标准输出与标准错误，日志驱动及应用是否向这些流输出会影响可见内容。Docker daemon 自身的日志用于解释管理服务问题，它与容器内应用日志不是同一份证据。仅拿应用日志分析 `docker ps` 卡顿，往往缺少真正需要的管理请求现场。

### 0.11 证据、实现位置与延伸阅读

**核对日期为 2026-11-26。** 本次讲解核对主目录 HEAD `df5012e` 的查询实现，相关代码已包含在提交 `a09d92e` 中；这只是本地提交状态，不据此声明已推送、合并或部署到历史冻结实验。下面的测量来自之前的定向验证，本次没有追加 Docker 实验或训练。

同一个受限 CPU 容器的三对顺序查询中，Compose 耗时为 **173.88、161.25、437.28 毫秒**，直接 API 为 **1.29、1.14、1.07 毫秒**。重建后能查到新 ID，停止后拒绝执行，最后核实所属容器已删除。它支持“简化后的查询路径正常工作、该小规模条件下固定开销更低”；没有复现历史 10 秒卡顿，也不能用这些数字给出训练加速比。故障注入、异常分类等共 51 个不同测试通过；测量与最终小幅完善的版本边界保存在验证清单（本地证据 `container-query-20261126/verification.json`）。

| 想深入哪一步 | 入口 |
|---|---|
| 查 ID 的调用方 | [`ManagedDockerEnvironment._gpu_container_id`](../../../../psrl/workers/env_service/docker.py#L70) |
| 本机 API、身份过滤、重试与 trace | [`find_main_container`](../../../../psrl/workers/env_service/docker_api.py#L52) |
| 执行阶段如何附带错误信息 | [公共 GPU 执行层](../../../../psrl/workers/env_service/gpu_execution.py#L27) |
| 原始故障、成功 trace 和验证范围 | [工程审查：查询修复](06-工程审查_待修复问题与优先级.md#容器查询修复与-trace-能回答的问题) |
| 原生容器与 Compose 怎样共用执行协议 | [下文第 1 节](#1-全局关系统一哪一层)及[统一执行层](02-统一执行_EnvRouter与容器及预算策略.md#9-两种容器创建方式共用托管执行层) |

本节七张图是教学示意，绘图源为 [draw_docker_mechanisms.py](../../env-service-verification/scripts/draw_docker_mechanisms.py)，只生成静态图片，不启动容器或训练。网站示例未部署，8 秒就绪时间不是 PSRL 实测。当前架构入口无需再次改变能力描述：本节补充原理教学，查询能力和验证边界已经在工程审查及现状入口登记。

## 1. 全局关系：统一哪一层

Harbor 负责读取任务定义、驱动 agent 与环境交互，再调用 verifier 评分。后端实现创建环境、执行命令、传文件和销毁环境；替换后端时，任务交互和评分流程继续由 Harbor 负责。

<!-- figure:provider-execution-boundary -->
这张图沿同一个场景解释：两个后端仍在，哪些职责可以共用，哪些生命周期应分别保留？

[![统一执行：容器创建提供者与GPU执行协议分开（1/2）](../../../_static/img/document-figures/provider-execution-boundary-screen.png)](../../../_static/img/document-figures/provider-execution-boundary.png)

[![统一执行：容器创建提供者与GPU执行协议分开（2/2）](../../../_static/img/document-figures/provider-execution-boundary-screen-02.png)](../../../_static/img/document-figures/provider-execution-boundary.png)

同一条 GPU 命令可能来自 Compose 创建的容器，也可能来自 native 路径。 统一执行与资源语义可以减少重复，同时保留容器创建方式的差异。统一不等于删成一个类。 图解释职责边界。哪些接口已接入正式路径、哪些仍是研究模块，以正文核对为准。 [查看矢量图](../../../_static/img/document-figures/provider-execution-boundary.svg)。
<!-- /figure:provider-execution-boundary -->

```text
[1] Harbor Job / Trial
    读取任务 → oracle 或其他 agent → verifier → 收集产物 → finally 清理
                      │ start / exec / upload / download / stop
                      ↓
[2] EnvWorkerEnvironment（新适配器）
    校验能力，转换资源和命令参数，保持 Harbor 返回值契约
                      │
                      ↓
[3] EnvWorker（同一份容器管理实现）
    ├→ create_sandbox → [4] SandboxSpec → docker run → 一个所属容器
    ├→ exec：持久 shell，供需要保留终端状态的调用方使用
    ├→ exec_process → [5] run_process → docker exec → 每次独立 shell
    ├→ copy_path → [5] run_process → docker cp
    └→ destroy_sandbox → docker rm -f → 确认结果 → 释放本地记录

[1] 的命令结果/文件从同一路径返回，再驱动下一步任务或评分。
[3] 的两个命令入口共享容器文件系统，但不共享 shell 局部状态。
```

图例：图里每个部分对应的源码位置。

| 图中部分 | 职责 | 对应函数与源码 |
|---|---|---|
| 1 | 调用真实 Harbor Job，装配环境插件并验收评分 | 本地入口 [real_env_worker_harbor.py:142](../../env-service-verification/scripts/real_env_worker_harbor.py#L142)，Harbor 内部属于安装依赖，不冒充 PSRL 源码 |
| 2 | 环境契约适配与不支持能力的显式拒绝 | [harbor.py:18，`EnvWorkerEnvironment`](../../../../psrl/workers/env_worker/harbor.py#L18) |
| 3 创建 | 管理容器所有权、启动 shell | [worker.py:224，`create_sandbox`](../../../../psrl/workers/env_worker/worker.py#L224) |
| 3 命令 | 持久命令与独立命令入口 | [worker.py:278，`exec`](../../../../psrl/workers/env_worker/worker.py#L278)、[worker.py:352，`exec_process`](../../../../psrl/workers/env_worker/worker.py#L352) |
| 3 文件 | 同一容器的上传下载 | [worker.py:386，`copy_path`](../../../../psrl/workers/env_worker/worker.py#L386) |
| 3 清理 | 删除容器成功后释放本地所有权 | [worker.py:431，`destroy_sandbox`](../../../../psrl/workers/env_worker/worker.py#L431) |
| 4 | 把镜像、挂载、网络及资源要求变为 Docker 参数 | [sandbox.py:141，`build_docker_run_argv`](../../../../psrl/workers/env_worker/sandbox.py#L141) |
| 5 | 异步执行 Docker 客户端，分别读取两个输出流，限制输出与等待 | [process.py:17，`run_process`](../../../../psrl/workers/env_worker/process.py#L17) |

这些代码如果有理解上的问题，可以随时追问。

这对应原提案所说的 **L2：替换 Harbor 环境实现**，见[原设计的接入深度说明](../../archive/01-Env历史_2026年9月EnvWorker原始提案.md#9-当前代码是什么样新方案准备怎样接入)。它沿用 Harbor 的环境插件入口，不修改共享安装的 Harbor 包。已有 [ManagedDockerEnvironment](../../../../psrl/workers/env_service/docker.py#L25) 则是在 Harbor Docker 后端之上增加资源管理。

当前 science runner 支持显式选择原生后端，并通过 [_apply_env_lease](../../../../examples/sciaccel_rl/runner.py#L100) 注入会话预算与 GPU 设备映射。GPU 作业绑定由 [runner](../../../../examples/sciaccel_rl/runner.py#L412) 传入公共执行层。此接入没有合并全部资源账本。每个新适配器目前持有一个本地 EnvWorker 实例，说明的是共用实现，不是多任务已经共用一个远程 actor。

## 2. 具体难点：相同容器，不同执行语义

容器是文件系统、进程和资源边界，shell 是容器里面解释命令的进程。同一个容器可以有多个 shell，它们能看到同一份文件，但 `export` 和 `cd` 这样的进程局部状态不天然共享。

| 行为 | EnvWorker 持久 `exec` | Harbor 适配器 `exec` |
|---|---|---|
| shell 生命周期 | 创建容器时保留，跨命令使用 | 每条命令 `docker exec ... /bin/bash -c` |
| `cd`、`export` | 影响后续持久命令 | 只影响本条命令，后续重新设置 cwd/env |
| 输出 | 持久终端协议的合并观察 | stdout、stderr、退出码分开返回 |
| 文件 | 写入容器文件系统 | 可读取同一个容器内持久命令写入的文件 |
| 不确定超时 | 销毁容器，避免污染下一次观察 | 同样销毁容器，避免只杀 Docker 客户端却留下真实命令 |

例如初始容器有 `/work`，没有 `PERSIST` 环境变量。第一次通过持久接口执行 `export PERSIST=kept; cd /tmp; echo 42 > /work/answer`。第二次持久命令打印变量和目录，得到 `kept:/tmp`。

接着同一个容器通过 Harbor 接口执行命令，传 `cwd=/work`、`INPUT=a b`。这次看到 `PERSIST` 未定义，当前目录为 `/work`，但能从文件 `answer` 读到 42。向标准错误输出的 `err` 单独返回，不能混进标准输出。

**这不是为历史版本保留两套 Docker 后端。** 两种接口表达两个仍然存在的需求：有状态交互终端与无状态单次进程。统一的是底层生命周期和文件系统所有权，不能为了统一函数名而改变任务观察结果。

## 3. 文件、资源与清理契约

[适配器 `_spec`](../../../../psrl/workers/env_worker/harbor.py#L74) 把 Harbor 的 CPU、内存、宿主机 bind 挂载及启动环境变量转换成 `SandboxSpec`。Bind 挂载表示把宿主机目录映射到容器目录，评分输出由此返回任务结果目录。CPU 和内存最终成为 Docker 限制，不只留在 Python 配置中。

目录上传容易出现一个很小但真实的错误：把 `inputs` 复制到 `/work`，可能得到 `/work/inputs/seed.txt`，而任务期望 `/work/seed.txt`。适配器保留 Docker 源路径末尾的 `/.`，明确表达“复制目录内容”。真实验证会检查最终文件位置。

命令由 [run_process](../../../../psrl/workers/env_worker/process.py#L17) 并行读取 stdout/stderr，保留真实退出码并调用 Harbor 输出回调。两个流合计输出上限为 8 MiB，防止一个无限输出命令拖垮宿主进程。超时或取消会结束 Docker 客户端。**结束客户端不等于结束容器内命令**，所以 `exec_process` 的异常分支还会等待删除所属容器。

这个清理策略有明确代价：一条命令超时，整个 sandbox 的未保存内存状态都会丢失，其他在其中运行的命令也会结束。它不是“只取消该作业且其他作业无感”的细粒度隔离。这段描述限于普通命令及持久 shell 的失败收尾。显式 MPS 受管 GPU 作业使用节点侧逐作业取消和回收，不能将整个容器删除的策略套用到它的正常取消路径，见 [MPS 后端](../02-资源与调度/04-GPU并行_MPS执行后端.md)。文件拷贝失败向上抛错，由任务生命周期清理收尾，不声称文件拷贝具有事务回滚。

能力校验在创建容器前拒绝以下配置，避免默默忽略要求后继续运行：

- 没有预构建镜像，或者任务包含 Dockerfile、Compose 定义、强制构建要求。
- 绕过租约设备映射的原始 GPU 请求，以及旧 `gpu_lending` 模型睡眠绑定。有效的 `gpu_execution` 与 `lease_overlay` 已受支持，command 设备初始权限及租约身份必须一致，见[构造校验](../../../../psrl/workers/env_worker/harbor.py#L22)。runner 的[原生接线](../../../../examples/sciaccel_rl/runner.py#L145)传入租约映射并关闭 Harbor 自行分配 GPU 的覆盖项。
- 非禁网策略、动态阶段网络策略及不支持的挂载类型。
- 磁盘配额要求，以及 `stop(delete=False)` 的保留容器要求。

镜像还需要支持原生 EnvWorker 的 Bash 启动协议。此验证使用已缓存、入口兼容的 Linux 镜像，没有宣称任意镜像的 entrypoint、默认用户或全部挂载扩展选项已兼容。

## 4. 跟着图读源码

1. **入口 → 图 1。** [实验脚本 `Job.create`:142](../../env-service-verification/scripts/real_env_worker_harbor.py#L142) 把 `import_path=psrl.workers.env_worker.harbor:EnvWorkerEnvironment` 传给 Harbor。输入是任务与插件配置，输出是可运行 Job。
2. **实例化 → 图 2。** [构造函数与 `_validate_definition`:19](../../../../psrl/workers/env_worker/harbor.py#L21) 初始化所有权和生命周期锁，Harbor 基类调用能力校验。不支持的任务在启动前失败。
3. **启动 → 图 2→3→4。** [适配器 `start`:93](../../../../psrl/workers/env_worker/harbor.py#L106) 转换 spec，调用 `create_sandbox`。随后准备工作目录、挂载目录权限及环境文件。部分启动失败会销毁已创建容器。
4. **命令 → 图 2→3→5。** [适配器 `exec`:133](../../../../psrl/workers/env_worker/harbor.py#L202) 合并 Harbor scoped 环境变量，解析用户，把 cwd/env/timeout 交给 `exec_process`。两个输出流并发读取，回调也在这一过程中发生，不能理解成全部命令结束后才第一次反馈输出。
5. **文件 → 图 2→3→5。** [上传下载方法:147](../../../../psrl/workers/env_worker/harbor.py#L219) 调用 `copy_path`，使用同一所属容器名，不另开一个与任务无关的容器。
6. **评分 → 图 1。** Harbor 的 oracle 写入答案，verifier 通过相同环境接口读取答案并写奖励。适配器不决定题目对错。
7. **清理 → 图 2→3。** [适配器 `stop`:124](../../../../psrl/workers/env_worker/harbor.py#L142) 调用 `destroy_sandbox`，重复 stop 可收敛。命令超时/取消是另一条进入销毁的异常分支，不等待下一条命令才处理残留。

## 5. 可运行验证与 Results

**验收问题与停止条件。** 本次只验证能否把 Harbor 的完整 CPU 单容器任务交给 EnvWorker，并保住命令语义、资源约束和物理清理。完整 oracle 评分成功且所属容器全部释放即可停止。没有把训练 step、模型效果或吞吐提升追加为验收门槛。

在已配置的项目 Python 环境、仓库根目录运行 CPU 回归，无需 Docker 或 GPU：

```bash
python -m pytest tests/env_worker/test_harbor_backend.py tests/env_worker/test_worker.py tests/env_worker/test_sandbox.py -q
```

实机脚本为 [real_env_worker_harbor.py](../../env-service-verification/scripts/real_env_worker_harbor.py)。它调用真正的 Docker 与安装的 Harbor，不是教学模拟。运行前按[集群预检指南](../../../psrl/psrl-run-guide/02-集群预检_依赖地址与GPU资源核验.md)核验目标节点。交互输入的 `HARBOR_TEST_IMAGE` 必须是节点已缓存、包含 Bash 的兼容 Linux 镜像，`HARBOR_TEST_OUTPUT` 必须是尚不存在的输出目录：

```bash
read -r -p 'Cached compatible image: ' HARBOR_TEST_IMAGE
read -r -p 'New output directory: ' HARBOR_TEST_OUTPUT
CUDA_VISIBLE_DEVICES='' timeout --signal=INT --kill-after=30 240 \
  python docs/env-worker-deep-dive/env-service-verification/scripts/real_env_worker_harbor.py \
  --image "$HARBOR_TEST_IMAGE" --output "$HARBOR_TEST_OUTPUT"
```

预期结果是 `evidence.json` 的 `passed=true`、`timeout_confirmed=true`、一个 trial 的 reward 为 1、`remaining_containers` 为空。脚本内部工作流上限 150 秒，一次 oracle 尝试，最多三个依次使用的容器，不涉及模型、GPU 或训练。脚本以任务标签回收自己的容器，外层超时只是兜底，异常退出后仍须按 `ownership.json` 核验物理释放。

**Results。** 本轮在用户指定的优先实验节点后台脱离连接执行。环境激活、导入来源、Docker 探活和镜像缓存检查通过。实际观测如下：

| 检查 | 实测结果 |
|---|---|
| CPU 回归 | 29 项通过，覆盖新接口和原有 worker/sandbox 路径 |
| 后端真实工作流 | 4.54 秒，退出码 0，含本脚本的创建、执行与清理，不含环境激活 |
| Docker 限制 | `NanoCpus=1000000000`，`Memory=268435456`，`NetworkMode=none`，即 1 CPU、256 MiB、禁网 |
| 同容器不同命令语义 | 持久接口得到 `kept:/tmp`；Harbor 接口得到 `unset:/work:a b42`，stderr 单独为 `err` |
| 文件传输 | 环境目录内容上传位置正确，下载读到 `seed` 与答案 `42` |
| 超时清理 | `sleep 20` 在 0.2 秒超时预算下触发异常，随后确认所属容器不存在；0.2 秒不包含清理耗时 |
| 真实 Harbor | oracle → verifier → 产物收集完整结束，1 个 trial、0 错误、0 重试、reward=1 |
| 收尾 | 清理错误列表为空，脚本与独立后检均未发现本轮所属容器，后台实验进程已退出 |

原始证据位于本地 `env-service-verification/results/native-harbor-20261028/`，包含入口提交、脚本快照、导入来源、源码 SHA256、原始 Job/Trial 结果和退出码。结果目录默认不发布。这是接口可行性验证，**不是 science 训练，不是 Ray 远程派发，不是 GPU 租约验收，也不是 Harbor 两种后端的性能对照**。4.54 秒不能拿来声称新后端更快。

## 6. 自主管理的自由度、成本与后续边界

这轮验证支持的判断是：**单容器后端的最小闭环难度可控，完整替换 Harbor Docker 的工程量仍然不小。** 创建、执行、复制、销毁已经有可复用实现，主要成本转移到“哪些任务行为必须原样兑现”和“异常时能否确认清理”。

| 想获得的自由度 | 为什么统一实现有帮助 | 还要付出的工作 |
|---|---|---|
| 直接控制容器生命周期 | 生命周期入口由 PSRL 持有，资源标签和删除确认可以共用 | 进程重启后的持久所有权与恢复、远程 worker 失联回收 |
| 精确控制命令阶段 | 受管 GPU 入口已共用 `ManagedGpuExecution` 并接入租约授权与归还 | 继续核验具体任务初始化与 verifier 的调用覆盖，普通命令不自动变成受管作业 |
| 镜像预热、容器复用 | 可在统一创建入口制定策略 | 显式重置协议的有界复用已通过 CPU Docker 验证；GPU 训练接入与通用可写工作区重置待验收 |
| 统一观测与取消 | MPS 受管作业已有独立归属和定向取消，普通 shell 失败仍可能使环境失效 | 不可信任务隔离、服务故障及更广泛恢复需另行验收 |
| 跨节点放置 | 后端 API 可以作为远程调用契约 | 远程文件传输、回调流量、重试幂等性和统一资源账本，远程部分尚未接入，CPU 整次任务预算已接入 |
| 更自由的网络和挂载 | 由后端明确决定执行参数 | 精确兑现白名单、阶段切换、代理 sidecar、多服务卷语义，而不是“能启动就算支持” |

因此可继续沿“保留 Harbor 任务层、由 PSRL 管理执行后端”的方向推进。CPU science 接线、GPU 租约接线及两种提供者共用托管执行层已经完成对应验证，远程 worker 池和更广泛生命周期仍需单独推进。默认提供者仍由配置显式选择。不能因为 CPU oracle 通过就删除仍然承担 GPU、网络与 Compose 能力的已有后端。

这与[执行路径审查](../../experiments/11-历史审阅_低负载配对与GateAB设计.md)及 [GPU 统一执行后端](02-统一执行_EnvRouter与容器及预算策略.md)是不同层面的统一：GPU 作业协议统一解决 submit/wait/cancel；本文解决 Harbor 环境接口到 EnvWorker 容器实现的复用。二者已经通过 `ManagedGpuExecution` 接起来。第 5 节保留的是早期 CPU 验证，不能用它单独证明 GPU 能力，GPU 证据见[统一执行层第 9 节](02-统一执行_EnvRouter与容器及预算策略.md#9-两种容器创建方式共用托管执行层)。

### 6.1 从逐轨迹建容器到复用工具槽位

**容器池可以先预热一小部分，再随请求增长；最大规模继续由 Env 的资源准入控制。** 2026 年 12 月 6 日新增的 `EnvironmentPool` 和 `ManagedEnvironmentSlot` 已接通真实 EnvWorker 容器与 Env 会话租约，完成 CPU Docker 和真实 Science GPU 工具验证。它需要调用方显式接入并提供任务重置协议；正式 PSRL 策略训练路径仍沿用逐轨迹创建。

先回答“现在是否建得太多”。已完成十步视觉对照中，Env 两组各为 **400 条轨迹累计创建 400 个容器**，已获准且尚未结束的会话峰值为 48；RLinf 接入的固定工具池复用 12 个容器。这里主要值得减少的是重复创建和删除。400 是累计数量，48 是同时持有会话的峰值，两者计时口径不同。完整组第一轮模型回复至首条 GPU 命令提交平均 59.43 秒，其中会话等待约 41.37 秒、准备约 18.06 秒；容器复用首先针对后者和收尾，效果还受到排队、并发及模型生成影响。 [历史执行分账](../../milestones/05-调度研究_研究全景与证据详解.md#把-rlinf-工具后端加入-science-训练)

[![预热数量、容器上限与GPU命令并发各控制什么](../../../_static/img/environment-pool-capacity.png)](../../../_static/img/environment-pool-capacity.svg)

图用同一个 unit 的教学配置解释三层数量：最多 16 个容器、预热 4 个、GPU 命令上限 4。八个任务到达时，四个复用就绪容器，另四个触发创建；八个任务都有容器后，最多四条 GPU 命令同时执行，其余等待命令配额。二十个任务到达时，最多十六个持有容器，余下四个先等容器。CPU、主存、显存或其他资源检查还可以让实际并发更早到顶。

| 数量或预算 | 决定什么 | 归还时点 |
|---|---|---|
| `warm_size`，例如 4 | 初始化时准备几份就绪环境 | 它是初始目标，后续按需扩容 |
| `max_size`，例如 16 | 这一兼容池最多拥有多少槽位，创建、重置、删除和隔离故障中的槽位都计入 | 确认删除成功后腾出池容量 |
| unit 的 `max_containers`、CPU、主存 | 新槽位能否通过 Env 会话准入，多个池共同遵守 | 容器删除成功后释放租约；空闲容器持续计账 |
| GPU 显存预算和 `max_gpu_commands` | 已持容器的任务现在能否运行一条 GPU 命令 | Command 执行完成且物理归还后释放 |

**旧路径本来就支持按需增加容器。** `ledger._fits_now` 依次检查会话数量、CPU、主存；Command 会话拿到宿主资源后，再由 GPU 命令准入决定开工时机。某个 unit 满了，路由器继续在符合节点和放置规则的其他 unit 中找容量，全部满则等待。容器池继承这套边界，额外减少重复生命周期。整卡借用主要增加 GPU 可选容量，主机 CPU、主存和容器数量仍按自己的账本检查。 [会话准入实现](../../../../psrl/workers/env_service/ledger.py#L556)

**本次首先让一份槽位服务完整的兼容任务。** 轨迹 A 取得容器 C，训练命令写出 A 的 checkpoint；A 等待模型回复时，文件和容器保留，GPU 命令预算已经归还。验证命令读取 A 的 checkpoint，A 保存结果后退出借用范围。适配层先等待受管作业完成、确认 GPU 归还，再调用任务自己的重置函数。已完成的 GPU 作业记录也在此时清空，使下一条轨迹得到自己的作业数量额度；仍未完成的作业会阻止复用。重置成功，B 才进入同一个 C，C 的容器标签与宿主租约始终属于固定槽位。C 留在池中时仍占 CPU、主存和容器名额。调用 `trim_idle` 可删除长时间空闲的槽位，`close` 等待使用者结束并回收全池。

调用方式是 `async with pool.session(timeout_s=...) as slot`，在范围内使用 `slot.environment`。调用方按镜像、代码、数据挂载、资源需求和重置协议划分兼容池。现有适配器保留 `exec_gpu` 的准入与归还路径。按命令借用兼容容器、并把 checkpoint 外置的接线现已完成受控 GPU 工具验证，见[6.3 节](#63-让容器在两条命令之间服务其他轨迹)。本小节保留最初的任务结束后复用协议。

**扩容碰到主机预算时，等待也可以转向复用。** 例如池上限是 3，但 unit 的主存只够 2 个容器。第三个请求尝试扩容时获得“暂时无容量”，随后继续等可复用槽位；A 归还并重置后，第三个请求直接使用 A 的容器。它无需等待主机额外腾出第三份内存。任务失败或取消时，该容器进入删除路径；重置失败也会淘汰容器；删除失败则保留原租约并占着池容量，后续关闭可重试。上述路径由针对性回归覆盖。

**真实验证的工作量与结果。** 两组各执行 6 个受控 CPU 任务，每个任务包含“写出任务专属检查点”和“读取并检查”两条命令，共 12 条任务命令；重置检查另计。PSRL 策略训练、模型请求及 GPU 命令均为 0。固定 unit 允许两个 1 CPU／128 MiB 容器，复用池预热 1 个、池上限设为 3，用真实会话账本验证它实际只能扩到 2 个。每轮同时提交 3 个任务，两轮共 6 个。

| 相同 CPU 工作量 | 逐任务创建 | 按需复用 |
|---|---:|---:|
| 累计创建容器 | 6 | 2 |
| 完整用时，含准备和清理 | 6.07 秒 | 4.04 秒 |
| 任务结果逐项相同 | 是 | 是 |
| 清理后的所属容器／租约 | 0／0 | 0／0 |

最终代码复用组完整用时少约 2.03 秒，33.5%。加入作业记录重置前的一次验证为 5.79／4.60 秒，保留在 `environment-pool-20261206-r3`；本表以最终代码为准。这是顺序单次、轻量 CPU 容器验证，能证明扩容、复用、状态重置与资源清理闭环；Science GPU 训练的加速比需要同代码、同工作量的正式对照。每个新任务先检查工作目录为空，验证命令检查任务编号与结果匹配，重置检查进程与临时目录；这覆盖本轮固定工具协议，通用任意可写工作区和常驻服务需要各自的重置协议。

CPU 回归共 37 项通过：新增池测试 14 项、既有停止清理测试 16 项、GPU 作业测试 7 项。覆盖预热后增长、满池超时、重置期间等待、取消、部分启动失败、创建并行上限、删除失败保留资源，以及主机容量不足时复用归还槽位。前两次验证均因 Harbor 配置模型只接受整数 CPU，在创建容器前拒绝了 0.5 CPU；失败记录保留。改为整数 CPU 后完成真实验证，最终一轮额外覆盖已完成作业记录重置后的代码。

实现与复现入口：[容器池及托管适配器](../../../../psrl/workers/env_service/environment_pool.py) · [针对性测试](../../../../tests/env_service/test_environment_pool.py) · [真实 Docker 验证脚本](../../env-service-verification/scripts/verify_environment_pool.py) · [工作量和源码清单](../../env-service-verification/results/environment-pool-20261206-final/manifest.json) · [结果与物理清理](../../env-service-verification/results/environment-pool-20261206-final/comparison.json) · [图源](../../env-service-verification/scripts/draw_environment_pool.py)。新增代码位于主目录工作树，尚未提交或推送，也未替换运行中实验的冻结源码。


**真实 GPU 工具对照已完成。** 单独池化的首次对照未见净提速；进一步定位了总预算配置造成的串行准入。保持全部准入和归还机制、单独设置容量余量后，Env 池平均 77.26 秒，RLinf 工具池 104.20 秒。详细公平性、两轮证据与下一步见[下一节](#62-与-rlinf-工具池相比先核对实际并发再优化复用)。


### 6.2 与 RLinf 工具池相比，先核对实际并发再优化复用

**在本轮固定视觉任务中，主要差距来自实验的总预算配置。纠正后，Env 保留原有准入与归还检查，含准备和清理的总时间已低于接入的 RLinf 工具池。** 这轮衡量单 GPU 工具执行，正式 PSRL 策略训练中的池化收益仍待接入验收。

[![实际准入容量怎样改变并发与总时间](../../env-service-verification/results/science-environment-pool-headroom-20261207/capacity-explanation.png)](../../env-service-verification/results/science-environment-pool-headroom-20261207/capacity-explanation.svg)

**第一次池化对照回答了什么。** 同一张 H20、两个配置槽位，逐轨迹创建为 123.59 秒，Env 池为 125.68 秒，RLinf 工具池为 106.11 秒。均为正反顺序两次平均、含准备和清理。Env 池减少了容器创建次数，但完整用时多约 1.7%，本轮单独池化没有净提速。每条 Env 命令平均约 6 秒在等待准入，程序本身约 6 秒，等待比容器生命周期更值得先优化。[第一轮原始结果](../../env-service-verification/results/science-environment-pool-20261207-r2/REPORT.md)

**为什么两个槽位只运行了一条命令。** 用实际采样说明：A 已持有 4096 MiB 预约，设备还测到 0.1875 MiB 占用，B 请求另一份 4096 MiB。Env 的总容量配置恰好是 8192 MiB。准入要承诺两条命令的未来峰值，并把无法抵扣到预约中的设备占用计入，因此需要 4096 + 0.1875 + 4096 = 8192.1875 MiB，略超上限，B 等待。第一轮 RLinf 适配只限制两个工作槽位，没有对应的 8 GiB 准入线。设备物理显存相同，实际准入容量不同。

本轮把第二组总预算明确设置为 9216 MiB，单命令预约仍为 4096 MiB，并发上限仍为 2。上面的时刻还剩 9216 − 8192.1875 = 1023.8125 MiB，B 可以进入。A、B 的容器、命令、评分、显存归属检查与归还条件全部沿用相同实现。这项配置修正适用于独立卡已分配给环境、且现场确有额外容量的情况；受限配额本身只有 8 GiB 时，应继续遵守该配额，并研究可信归属、预约估计或排队策略。

| 本轮三组 | 总预算 / MiB | 同时获准命令峰值 | 含准备与清理 / 秒 | 每条命令准入等待 / 秒 |
|---|---:|---:|---:|---:|
| Env 容器池，原精确相加配置 | 8192 | 1 | 131.18 | 6.902 |
| Env 容器池，预留额外容量 | 9216 | 2 | 77.26 | 0.051 |
| 接入的 RLinf 工具池 | 无上述逻辑容量线，两个工具槽位 | 固定两个工作槽位 | 104.20 | 使用其工具队列 |

**本轮 Env 配置修正后比原配置省 41.11%，比接入的 RLinf 工具池省 25.86%。** 两组 Env 的并发峰值来自每秒准入状态采样，说明命令获得执行许可；SM 的实际重叠程度需另用 GPU 性能剖析测量。各组正反顺序各运行一次。每次八条轨迹，CIFAR-10、COCO 各四条；每条一条训练命令加一条评分命令，等于十六条 GPU 命令。训练命令内部为 32 个 epoch、128 次视觉模型优化器更新；六次运行共 48 条轨迹、96 条 GPU 命令、6144 次环境模型更新，PSRL 策略训练与 LLM 请求均为 0。评分、更新次数与检查点逐字节一致，组间和最终均核验物理释放。[容量对照报告](../../env-service-verification/results/science-environment-pool-headroom-20261207/REPORT.md) · [逐秒计账及分阶段汇总](../../env-service-verification/results/science-environment-pool-headroom-20261207/capacity-analysis.json)

**从 RLinf 适配中吸收什么，以及仍有哪些待改进处。** 作者代码提供 Channel 消息通道、ToolWorker 执行角色和设备放置；此处 Docker 容器池、固定槽位数与 Science 命令循环属于本地适配。两边都为每条工具命令启动新的 Python 进程，当前结果中的收益来自调度与生命周期，不包含常驻 Python 导入缓存的优势。

| 方向 | 当前 Env 情况 | 改造与验证方式 |
|---|---|---|
| 固定工具执行槽与实际容量对应 | 准入层已有容量检查，原实验却把容量设成恰好等于预约之和 | 实验入口改为显式声明总预算，并记录实际准入并发与等待时的计账。已完成上述 GPU 配对 |
| 复用就绪容器 | 复用 API 和受控 GPU 工具闭环已完成，正式 Science agent 仍逐轨迹建删 | 为正式任务适配镜像、工作目录、产物和重置协议，再与逐轨迹路径做同工作量消融 |
| 模型思考期间继续复用工具槽 | 已增加 CommandToolPool，支持依赖外置产物的任务逐命令借容器 | 0／12 秒模拟模型等待的真实 GPU 对照已完成，见 6.3 节；真实模型请求与正式 agent 接入待验证 |
| 短命令的控制和启动开销 | 每条命令仍需准入、进程创建和归还，Python 导入在两边都重复发生 | 先分别记录控制、导入和 GPU 计算。可信工具可使用已有 prepare 接口前移 CPU 准备，常驻解释器需独立的状态及代码版本协议 |

例如，A 的训练命令已经把模型保存到自己的产物目录，随后等 LLM 给出评分动作。GPU 预算已可供 B 使用，但 A 借用的容器仍占一个槽位。若适配器确认下一条命令只需读取 A 的外置模型文件，就可以在此处把容器重置后交给 B；A 回来时再借兼容容器并挂回自己的产物。需要保留活进程、交互式解释器或容器内临时状态的任务继续使用轨迹级容器。该优化已完成显式模拟 12 秒模型等待的 GPU 工具对照，见[6.3 节](#63-让容器在两条命令之间服务其他轨迹)；真实模型请求及 PSRL 策略训练已接入对照，运行结果见[6.4 节](#64-真实-psrl-任务中的容器复用验证)。

实现状态：本轮调整了主目录实验执行器的预算输入与观测，并提供分析图源；生产 Env 准入公式、进程归属与归还条件保持原实现。主目录改动尚未提交或推送，各组执行同次冻结代码。运行期间主目录将总预算参数改为必填，正在运行的快照保持不变，差异记录见 `working-harness-followup.json`。

### 6.3 让容器在两条命令之间服务其他轨迹

**命令级容器借用已经实现，并完成真实 GPU 工具对照。** 两种 Env 方案的 GPU 都按 Command 准入和归还，本节改变的是容器借用期限。固定一张 H20、两个容器、四条并发轨迹，总显存预算 9 GiB、每命令预约 4 GiB。与前节容量修正分开，本轮各 Env 组使用相同容量。

[![连续命令与模拟模型等待的同条件对照](../../env-service-verification/results/science-command-tool-pool-20261207/comparison.png)](../../env-service-verification/results/science-command-tool-pool-20261207/comparison.svg)

| 两条命令之间 | 旧 Env：轨迹借容器 / 秒 | 新 Env：命令借容器 / 秒 | RLinf 工具池 / 秒 | 新 Env 相对旧 Env 节省 |
|---|---:|---:|---:|---:|
| 连续执行，0 秒等待 | 51.05 | 47.94 | 73.49 | 6.09% |
| 模拟模型回复等待 12 秒 | 76.16 | 55.27 | 85.88 | 27.43% |

表中为正反顺序各一次的平均，包含准备和清理。每组四条轨迹，CIFAR-10／COCO 各两条，每条真实执行一次视觉训练与一次评分，共八条 GPU 命令。训练命令含 32 个 epoch、128 次视觉模型更新。两种等待场景、三种策略、两次顺序共十二组、48 条轨迹、96 条 GPU 命令。模型回复用明确的延时模拟，PSRL 策略训练和 LLM 请求均为零。所有组评分、更新次数和模型检查点逐字节一致，组间和最终物理清理通过。[完整逐次结果](../../env-service-verification/results/science-command-tool-pool-20261207/REPORT.md)

**同一批任务为何会更早完成。** 下面使用实际日志：A、B、C、D 始终表示同一组四条轨迹，颜色保持一致。每条有训练和评分两条命令，训练结果写入该任务独立的产物目录。

[![实测容器占用与模型等待时间线](../../env-service-verification/results/science-command-tool-pool-20261207/container-timeline.png)](../../env-service-verification/results/science-command-tool-pool-20261207/container-timeline.svg)

从上图第一行读：A 训练结束，GPU 预算已经归还，容器却仍借给 A。A 等回复时，C 即使准备好也要等容器槽位。新方式在 A 结束命令后确认 GPU 归还并清理临时状态，让 C 使用该容器。A 的模型文件留在自己的产物目录，评分时再借一个兼容容器读取。两条命令可使用相同或不同容器，数据身份始终由任务 ID 和产物清单确定。12 秒等待场景的新方案共八条轨迹，其中六条在不同容器中完成训练和评分，评分与检查点仍完全一致，原始数量保存在 summary.json 的 container_changes 中。本轮始终使用同一张 GPU。

**新增的通用执行层负责什么。** `CommandToolPool.run(task_key, operation)` 包装已有 `EnvironmentPool`。同一执行器内，同一 task_key 的命令串行到执行及容器收尾完成，防止训练正在改模型时评分提前读取；不同任务可以使用不同槽位并发。等待预算同时覆盖任务队列与容器队列。执行超时或取消时，后台所属任务持有串行锁直到容器清理尝试结束。删除成功后归还预算；删除失败时保留租约并隔离资源，执行器阻止后续命令进入，等待核实清理或重建池。池继续负责预热、扩容上限与重置失败淘汰。

| 状态 | 随容器保留或清理 | 随逻辑任务保留 |
|---|---|---|
| CPU、主存和容器租约 | 就绪槽位持续计账，销毁后归还 | 任务只在命令执行期间借槽位 |
| GPU 配额 | 每命令申请、确认物理归还 | 下一条命令重新申请 |
| 临时进程、临时标记 | 重置检查，活进程阻止复用 | 依赖活进程的任务使用轨迹级容器 |
| 模型检查点 | 位于容器外的任务独立目录 | 任务 ID、代码／数据协议摘要与文件 SHA-256 一起核验 |

**本轮状态保护的实际范围。** 固定 Science 适配器只执行可信的训练和评分程序，源代码与数据只读。训练成功后写入产物身份清单，评分前后核对任务参数、冻结代码及数据摘要、模型文件内容。CPU 故障回归覆盖改错模型文件、换任务身份、换协议版本时拒绝评分。复用任意 agent shell 时，还需为其工作目录、修改后的代码、网络和常驻进程提供明确恢复及重置协议。

**如何选择适用任务。** 容器名额紧张、命令之间存在外部等待、状态能从独立产物恢复时，这种借用粒度能够提前服务排队任务。连续执行、充足容器或保留活进程的任务应结合实测成本选择借用范围。当前调用方显式选择容器粒度，通用的自动识别仍待验证，结构化工具的真实 PSRL 接入见[6.4 节](#64-真实-psrl-任务中的容器复用验证)。RLinf 行沿用作者 ToolWorker／Channel 加本地固定 Science 工具适配，差值属于这项接入与工作量。

实现与证据：[CommandToolPool](../../../../psrl/workers/env_service/command_tool_pool.py) · [十项新回归](../../../../tests/env_service/test_command_tool_pool.py) · [共 24 项回归记录](../../env-service-verification/results/science-command-tool-pool-20261207/cpu-regression.json) · [冻结配置与范围](../../env-service-verification/results/science-command-tool-pool-20261207/protocol.json) · [实测时间线图源](../../env-service-verification/scripts/plot_command_tool_timeline.py)。代码、测试和文档位于 main 工作树，尚未提交或推送，正式 Science agent 默认路径保持现有实现。GPU 对照结束后补充了“存在删除失败隔离资源时拒绝新命令”的保护，故障路径通过 CPU 回归；GPU 冻结版本保持原样，成功执行路径一致，详见[完成与版本差异核对](../../env-service-verification/results/science-command-tool-pool-20261207/completion-audit.json)。

### 6.4 真实 PSRL 任务中的容器复用验证

**真实 PSRL 配对已完成：容器执行优化后，完整作业从 912.92 秒降到 664.47 秒，节省 27.21%。** 两组各完成两步、80 条轨迹、160 条 GPU 命令和 240 次真实模型请求。原完整方案创建 80 个主容器，新池创建 12 个，76 条轨迹跨容器恢复。相同任务及学习率的检查点逐字节一致，平均评分均为 0.131341；模型生成 token 分别为 91,925／92,156。GPU 命令全部在三张独立环境卡执行，整卡借用次数均为零。同轮 Episode 静态和 Command 静态也已完成，总时间分别为 895.34／904.31 秒，新完整方案分别节省 25.79%／26.52%。RLinf 完整策略对照的接入要求见[研究主文档](../../milestones/05-调度研究_研究全景与证据详解.md#容器优化后与-rlinf-完整调度怎样比较)。

[![真实两步配对的完整时间分解](../../env-service-verification/results/psrl-command-pool-training-20261207-r2/training-comparison.png)](../../env-service-verification/results/psrl-command-pool-training-20261207-r2/training-comparison.svg)

| 指标 | 原完整方案 | 完整方案＋容器执行优化 |
|---|---:|---:|
| 初始化 / 秒 | 343.36 | 355.72 |
| 两步训练循环 / 秒 | 543.66 | 292.90 |
| 其中等批次 / 秒 | 460.39 | 208.63 |
| 含初始化清理总时间 / 秒 | 912.92 | 664.47 |
| 首次模型回复至 GPU 获准，逐轨迹平均 / 秒 | 242.88 | 74.59 |
| 单命令 GPU 准入平均 / 秒 | 0.62 | 0.15 |

初始化多 12.36 秒，训练循环少 250.76 秒，完整作业仍少 248.45 秒。训练循环除等待外为 83.26／84.27 秒，几乎持平；主要改善是上游容器准备与排队更快，使训练批次更早齐备。首条命令前的逐轨迹等待会相互重叠，其平均值用于定位，整体收益以完整作业时间衡量。各组为同节点顺序单次测量，训练收敛与跨负载普遍性待相应实验。 本轮去掉模拟模型等待，沿用已接入的 CIFAR-10 与 COCO 视觉工具任务：Qwen3-8B 经 SMG／vLLM 生成学习率选择、解释工具结果，再由 PSRL 收集轨迹并更新策略。新适配器调用 `CommandToolPool`，每条命令恢复任务独立的检查点。正式通用 agent shell 的自动状态恢复继续单独验收。

| 对照组 | GPU 准入与分区 | 容器生命周期 |
|---|---|---|
| Episode 静态主基线 | 固定环境池，整轨迹持卡 | 每条轨迹创建和销毁 |
| Command 静态消融 | 固定环境池，逐命令归还 | 每条轨迹创建和销毁 |
| 原完整方案 | 逐命令归还、推理余量共享、整卡借用 | 每条轨迹创建和销毁 |
| 完整方案＋命令容器池 | 相同完整调度策略 | 多轨迹共用有界池，每命令借还 |

同轮冻结当前工作树代码，固定两张训练卡、三张推理卡、三张环境卡，独立环境卡每卡最多四条命令；所有组每个 unit 均最多四个容器。池按需增长，动态组的可用 host unit 随调度配置确定。这个主机容量条件与此前每卡十六个 Command 容器的历史轮次不同，应比较本轮内部四组。初始化、工具执行和收尾都纳入完整作业计时。旧三组通过 Harbor／Compose 创建轨迹容器，新池使用原生 EnvWorker 提供者，两者共用受管 GPU 执行与 EnvRouter 准入归还。因此本轮量出“原生提供者＋容器池＋命令借还”的整体接入收益，单独归因容器借用期限还需同提供者消融。详见[比较范围](../../env-service-verification/results/psrl-command-pool-training-20261207-r2/comparison-scope.json)。

每组 **2 个 PSRL step × 20 个题目组 × 每组 2 条轨迹 = 80 条完整轨迹**；每条轨迹有 2 条 GPU 命令、3 次真实模型请求，因此累计 160 条命令、240 次请求。每条训练工具命令执行 128 次视觉模型更新，共 10,240 次环境内部更新。上述数量是累计工作量，实际并发受容器、GPU、推理与版本边界约束。

[![真实训练中的供样等待与优先优化位置](../../env-service-verification/results/psrl-command-pool-training-20261207/training-supply.png)](../../env-service-verification/results/psrl-command-pool-training-20261207/training-supply.svg)

上图审计的是已完成的历史十步对照，用来解释本轮优先优化容器的原因；新四组的速度以本轮完成记录为准。完整方案历史十步十次都在等待批次就绪，实际等待合计 1,130.784 秒，策略更新约 247 秒。容器复用若让最后几条轨迹更早完成，就有机会缩短训练器等样本的时间。训练增卡的判断、FSDP2 与 Megatron 的区别见[训练侧排队与增卡条件](../../../psrl/推理与训练/03-训推协作_异步流水线与版本协调.md#训练侧也会排队吗何时值得增加训练卡)。

新服务适配器的检查点恢复、输入约束和已有池生命周期共 26 项 CPU 回归通过，真实依赖下的 position_ids 往返检查 3 项通过。每组最长 2,700 秒，轨迹最长 1,800 秒，GPU 准入最长 1,200 秒，每组一次尝试；整队列最多四小时，首次失败即停止。后台进程与终端断开解耦，组间复核物理释放和外部占用。首轮完成 48 次模型请求后，因容器服务与训练 driver 位于不同 Ray 命名空间，底层 GPU 命令找不到 EnvRouter 而退出；0 条 GPU 命令完成，物理释放通过。修正版显式统一命名空间，跨进程 CPU 验证通过，详见[故障证据](../../env-service-verification/results/psrl-command-pool-training-20261207/failure-analysis.json)。

[实时实验报告](../../env-service-verification/results/psrl-command-pool-training-20261207-r2/REPORT.md) · [实验协议](../../env-service-verification/results/psrl-command-pool-training-20261207-r2/g20-2/protocol.json) · [后台状态](../../env-service-verification/results/psrl-command-pool-training-20261207-r2/poll-queue.json) · [真实命令服务适配器](../../env-service-verification/scripts/science_command_service.py) · [准备与共同补丁](../../env-service-verification/scripts/prepare_command_pool_training.py)。

## 7. 后续修复优先级与生命周期故障复现

原 `8d4de8f` 的提前 ready 和清理失败复现已移至[修复前档案](../../experiments/history/09-历史故障_原生后端修复前生命周期.md)。当前 [start](../../../../psrl/workers/env_worker/harbor.py#L146) 在准备完成后才发布可用状态，失败时撤销就绪并尝试所属资源清理。[原生后端修复报告](../../experiments/05-容器后端_原生实现修复与Science验证.md)记录 CPU 回归及真实 oracle 验证，后续[GPU 接入结果](../../experiments/gpu-benchmarks/01-任务验收_结果与证据导航.md)覆盖原生 GPU 路径，不能再列成“待接 GPU”。

同容器受管并发需要区分 direct 与 MPS，见[当前设计](01-Env架构_现状与完整执行流程.md)。队列回填、自动卸载及长期故障恢复范围仍按[工程审查](06-工程审查_待修复问题与优先级.md)核对，不能因为旧启动缺陷已修复就把其他能力也标成完成。
