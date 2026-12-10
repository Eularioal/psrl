# IDE 语言服务：环境发现与 Python 故障

本目录记录远程 IDE（VS Code Remote 及其衍生客户端，如本机使用的 CodeBuddy CN）里语言服务与 Python 环境发现的排查。两者常被当成一个问题，实际分别由扩展、独立原生进程和许可证策略控制。

先看一图定位现象归属，再按下面表格进入正文。

[![语言服务：PET configure 为什么卡住（1/2）](../../_static/img/document-figures/pet-configure-screen.png)](../../_static/img/document-figures/pet-configure.png)

[![语言服务：PET configure 为什么卡住（2/2）](../../_static/img/document-figures/pet-configure-screen-02.png)](../../_static/img/document-figures/pet-configure.png)

上图复用主文档的机制图，只承担定位作用：上半部分说明扩展宿主与 PET 进程的关系，下半部分说明超时连锁。具体原因、字段来源与实测算例在正文中。完整矢量图见 [`pet-configure.svg`](../../_static/img/document-figures/pet-configure.svg)。

## 现象对照

| 看到的现象 | 大概率归属 | 进入 |
|---|---|---|
| `PET failed after 3 restart attempts`、选解释器报错 | 环境发现（`configure` 超时） | [PET 环境发现与 Python 修复](01-语言服务_PET环境发现与Python修复.md) |
| `No Document Symbol provider available for language "python"` | 语言服务（Pylance 许可证拒绝启动） | [PET 环境发现与 Python 修复](01-语言服务_PET环境发现与Python修复.md#与-pylance-故障的区别) |
| 定位到符号却提示 `Unknown` 类型 | 解释器未传给语言服务 | [修复与验证](01-语言服务_PET环境发现与Python修复.md#修复清空工作区搜索目录) |

## 文件

| 文档 | 内容 |
|---|---|
| [语言服务：PET 环境发现与 Python 修复](01-语言服务_PET环境发现与Python修复.md) | `configure` 的字段与同步阻塞、30 秒超时与三次重启链路、本机实测算例、修复与适用边界 |

## 上级导航

- [开发工具知识索引](../README.md)
- [知识文档总索引](../../README.md)
