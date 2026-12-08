# 原生框架对照：完成量与效果

三组使用相同 Science 接口，每轨迹新建容器，最终回复后删除，跨轨迹复用关闭。
DynaRL 组是论文 Algorithm 1 的本地重建，保留作者迁移和扩容，覆盖范围见主报告。

共同条件：DeepSeek-R1-Distill-Qwen-1.5B、FP16、八张 H20、原生 Megatron 0.11／vLLM 0.8.5。
CIFAR-10／COCO 各半，每条工具训练命令 32 epoch。初始训练／生成／前向／环境为 1／2／1／4 卡。
八个工具槽，最多八容器，每容器 2 CPU、8 GiB 主存。每组两步，每步 48 题组、每组两条轨迹。
每组累计 192 条轨迹、384 条 GPU 命令、576 次模型请求。各组一次尝试。

| 方法 | 完成状态 | 完整用时（秒） | 轨迹数 | 新建容器数 |
|---|---|---:|---:|---:|
| RLinf 固定分区 | not_started | — | — | — |
| RLinf 作者动态 | not_started | — | — | — |
| DynaRL 原生框架策略重建 | not_started | — | — | — |

完整用时从该组启动至物理清理，包含模型和工具服务初始化，公共 Docker daemon 准备计在组外。
独立校准使用两步、每步 16 题组，不计入各组测试用时。

校准已完成：2 步、64 条轨迹、128 条 GPU 命令、192 次模型请求，完整用时 361.35 秒；23 条轨迹经过迁移。新建 64 个容器，全部删除=True，GPU 物理释放=True。

| 校准阶段 | 吞吐样本数 | 实测 GPU 数 | 所需范围覆盖 |
|---|---:|---|---|
| rollout | 19 | [2, 3] | False |
| actor | 8 | [1, 2] | False |
| inference | 32 | [1] | True |

生成和训练候选需要覆盖 1—3 卡，前向阶段保持一卡。缺失档位时停止速度对照，避免用未测外推当作论文画像。

本轮没有收齐同工作量的完整对照，因此不计算加速比。

停止原因：`ValueError("Independent profiling has insufficient resource coverage: {'rollout': {'count': 19, 'resources': [2, 3], 'adequate': False}, 'actor': {'count': 8, 'resources': [1, 2], 'adequate': False}, 'inference': {'count': 32, 'resources': [1], 'adequate': True}}.")`。失败与未启动组保留在汇总中。

本轮用于原生接口和论文策略接入验收；我们的完整 Env 方案与容器复用消融未纳入这三组。
[机器可读结果](completed-summary.json) · [冻结条件](evaluation/protocol.json) · [源码变更审计](prelaunch-audit.json)
