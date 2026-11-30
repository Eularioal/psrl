# NIXL图解：图源与生成方法

[知识正文](../../../psrl/04-高速传输_NIXL内存搬运机制.md) · [六页PDF](NIXL图解.pdf) · [上级图片目录](../README.md)

六张图按“职责 → 登记 → 完成 → 链路 → 传输对象 → 调度代价”阅读。图中容量、token数和时长均为教学假设，实际功能开关另有明确标记。没有直接子目录。

![NIXL在PSRL里的权重传输位置](01-roles.png)

## 图源与阅读验收

| 图源 | 单看图应能回答的问题 |
|---|---|
| [01 PNG](01-roles.png) / [SVG](01-roles.svg) | 谁决定版本与时机？权重存在哪里？NIXL与PS、EnvRouter如何分工？ |
| [02 PNG](02-registration.png) / [SVG](02-registration.svg) | 登记哪些范围？元数据是否包含权重？READ搬哪段数据？唤醒后能否复用登记？ |
| [03 PNG](03-completion.png) / [SVG](03-completion.svg) | 返回与完成有何区别？为何会新旧混合？为什么DONE后还要回填和GPU同步？ |
| [04 PNG](04-transports.png) / [SVG](04-transports.svg) | 各名词在哪层？同机和跨机经过哪里？哪些硬件能力不能仅凭NIXL保证？ |
| [05 PNG](05-payloads.png) / [SVG](05-payloads.svg) | 权重与KV各自解决什么？KV需要哪些兼容条件？本次核对的实验实际开启什么？ |
| [06 PNG](06-sharing.png) / [SVG](06-sharing.svg) | 为什么存在并行可能？为什么仍有资源竞争？带宽翻倍为何只省0.1秒？ |

2026-11-26按800×580像素逐张查看PNG，核对字号、箭头、分片、版本与算例。PDF由相同画布直接生成，六页对应六图，也已逐页渲染查看。来源和源码定位集中维护在[正文证据表](../../../psrl/04-高速传输_NIXL内存搬运机制.md#部署与证据范围)。旧的通用登记图保留在`../document-figures/`图集中，正文使用本目录的PSRL专用图。

## 重新生成

前提：激活项目Python环境，安装Matplotlib和Droid Sans Fallback中文字体。使用CPU生成，无需GPU或集群连接。从仓库根目录运行：

```bash
python docs/_static/img/nixl/draw.py
python -I docs/_static/img/document-figures/check.py
```

[draw.py](draw.py)会覆盖本目录六组PNG/SVG及PDF。修改后按正文实际显示宽度重新查看全部改动图，核对教学条件、源码和实验配置。检查器只核对图片路径和文档覆盖，不能代替读图检查。
