# 高速传输：NIXL内存搬运机制

**NIXL负责搬数据，PSRL决定搬哪个版本、什么时候搬、何时恢复推理。** 当前核对的`nixl_cpu`路径是“训练GPU → PS的CPU主存 → 推理GPU”，在线权重更新不必先写磁盘。NIXL全称为NVIDIA Inference Xfer Library，是供应用调用的传输库。

[下载六页图解PDF](../_static/img/nixl/NIXL图解.pdf) · [图源、生成方法与逐图核对](../_static/img/nixl/README.md)

## 目录

- [为什么需要专门的数据通道](#为什么需要专门的数据通道)
- [一次权重更新怎样传过去](#一次权重更新怎样传过去)
- [什么时候才算真正完成](#什么时候才算真正完成)
- [NIXL与底层链路的关系](#nixl与底层链路的关系)
- [KV缓存为什么也需要搬运](#kv缓存为什么也需要搬运)
- [与Env共卡时谁决定等待](#与env共卡时谁决定等待)
- [部署与证据范围](#部署与证据范围)
- [进一步阅读](#进一步阅读)

## 为什么需要专门的数据通道

**大块权重直接在已登记的缓冲区间传输，小份版本和位置消息另行协调。** 这样可避免把每次权重同步都当作普通远程调用的大对象参数处理。

[![PSRL中的控制消息、权重字节与存储位置](../_static/img/nixl/01-roles.png)](../_static/img/nixl/01-roles.svg)

图中每个进程调用自己的NIXL传输对象。PS管理进程负责协调，PS存储进程保管张量，两者职责不同。当前单机实验的实际位置及首次模型文件加载见[PS部署与内存路径](推理与训练/03-训推协作_异步流水线与版本协调.md#61-权重同步与-resharding)。

## 一次权重更新怎样传过去

沿图中的4 GB教学算例看：**分配内存 → 登记范围 → 交换访问所需信息 → 真正搬运**。

[![4GB权重中拉取2GB分片的登记与传输过程](../_static/img/nixl/02-registration.png)](../_static/img/nixl/02-registration.svg)

登记让后端能够访问指定内存，元数据描述连接和范围，都不等于已经复制权重。缓冲区和登记仍有效时可复用这些准备，降低后续传输开销。[官方机制说明](https://github.com/ai-dynamo/nixl/blob/main/docs/nixl.md)

**与借卡直接相关：vLLM睡眠后再唤醒，原地址背后的实际内存可能已变化。** 本地唤醒路径会重新登记模型缓冲区，不能仅凭“地址一样”继续使用旧登记。另一个容易混淆的点是，NIXL内存登记和PyTorch的`pin_memory=True`属于不同层，本地CPU缓冲区不能仅凭名字就认定经过了后者。

## 什么时候才算真正完成

**提交返回、传输完成、模型可用，是三个不同的时刻。**

[![异步提交与完成、临时缓冲区回填和模型恢复的时间线](../_static/img/nixl/03-completion.png)](../_static/img/nixl/03-completion.svg)

本地实现会查询传输状态。部分不连续的模型张量需要先接收到连续临时缓冲区，再复制回模型真正使用的位置。vLLM拉取路径还会等待GPU操作完成。某次搬运完成不能独自证明整个模型的版本已一致，仍需要PSRL协调。

## NIXL与底层链路的关系

**NIXL提供搬运接口，UCX对接通信能力，实际字节经过机器支持的互连或网络。**

[![NIXL、UCX与同机和跨机硬件路径的层次](../_static/img/nixl/04-transports.png)](../_static/img/nixl/04-transports.svg)

RDMA让网卡访问已登记内存，减少CPU参与搬运。是否走这条路，取决于两端、网络、后端与配置。本次未测定实验实际使用的底层链路。NIXL也支持存储相关后端，图中聚焦PSRL权重传输。[官方架构](https://github.com/ai-dynamo/nixl/blob/main/docs/nixl.md) · [官方后端接口](https://github.com/ai-dynamo/nixl/blob/main/docs/python_api.md)

## KV缓存为什么也需要搬运

**权重同步改变策略，KV迁移复用某个请求已经做过的计算。**

[![权重同步与KV迁移的对象、结果和当前配置对照](../_static/img/nixl/05-payloads.png)](../_static/img/nixl/05-payloads.svg)

图右是用途示意：实例乙接收请求A的历史缓存后，可能省去重新处理20,000个token的计算。是否值得迁移还要比较传输与重算成本，并满足模型版本和缓存格式等兼容条件。

**核对的2026-11-26高显存10步episode组启用了NIXL权重同步，但LMCache及其P2P开关均关闭。** 这组实验不能作为跨实例KV搬运收益的证据。缓存机制与接入边界见[KV缓存设计](../design/kv_cache.md)。

## 与Env共卡时谁决定等待

**环境独立的张量不会被vLLM权重更新覆盖，因而存在重叠的可能。是否允许并行，仍由上层准入和更新保护决定。**

[![同卡内存分区与等待2秒时提高传输带宽的收益](../_static/img/nixl/06-sharing.png)](../_static/img/nixl/06-sharing.svg)

图中只比较PS→vLLM这一跳。教学假设是先等环境2秒，再搬4 GB，省略固定开销：20 GB/s时共2.2秒，40 GB/s时共2.1秒。**带宽翻倍仅省0.1秒，那2秒等待需要靠调度处理。** 允许重叠后也要实测竞争代价，不能假定搬运免费或不影响环境计算。

## 部署与证据范围

核对日期：2026-11-26。本次检查主目录`df5012e`及当时工作区相关源码、已有实验启动配置和NIXL官方文档。图均为自绘机制示意，容量、token数和时间算例不属于新增性能实测。本次仅修改知识文档和绘图资源，未启动GPU实验。

| 要核对什么 | 本地证据 |
|---|---|
| PS缓冲区选择CPU还是GPU | [PS存储客户端初始化](../../psrl/workers/ps/ps_storage_worker.py#L96) |
| 初次读取模型文件，后续在线推送 | [检查点加载](../../psrl/workers/ps/ps_storage_worker.py#L429)、[训练侧推送与等待](../../psrl/workers/train/base_train_worker.py#L294) |
| 地址、长度和设备登记 | [内存登记](../../psrl/utils/nixl/client.py#L301)、[CPU/GPU缓冲区分配](../../psrl/utils/nixl/meta_buffer.py#L24) |
| 完成状态、错误和非连续分片回填 | [客户端等待](../../psrl/utils/nixl/client.py#L1548)、[vLLM拉取并同步](../../psrl/workers/gen/vllm_extension.py#L221) |
| 睡眠唤醒后为什么重新登记 | [调用入口](../../psrl/workers/gen/vllm_async_server.py#L1286)、[重新登记实际内存](../../psrl/workers/gen/vllm_extension.py#L192) |
| 实验中哪些功能真正开启 | 高显存episode组完整启动配置（本地证据 `partition-diverse-10-20261126/high-memory/episode_static/fixed/launcher.log`） |
| 安装版本约定 | [安装脚本](../../scripts/install_nixl.sh#L8)：NIXL `v1.2.0`，UCX至少`1.20.0`，不等同于本次核验了运行时已安装版本 |

PSRL还有`cpu`、`cpu_ref`、`nixl_gpu`等模式，不能将图中的CPU中转路径套用到所有配置。接口名称和可用后端以对应安装版本为准，[官方Python接口](https://github.com/ai-dynamo/nixl/blob/main/docs/python_api.md)用于理解通用能力。

## 进一步阅读

- 回顾“PS到底跑在哪里、磁盘与主存怎样区分”：读[训推协作第6.1节](推理与训练/03-训推协作_异步流水线与版本协调.md#61-权重同步与-resharding)。
- 深入“谁能读写哪个权重版本”：读[参数服务器设计](../design/parameter_server.md)。
- 深入“历史token怎样复用、不同模型版本怎样隔离”：读[KV缓存设计](../design/kv_cache.md)。
- 追溯代码调用链：读[Science训练源码地图](07-源码阅读_从Science脚本到训练流程.md)。
