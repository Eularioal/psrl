# 语言服务：PET 环境发现与 Python 修复

## 核心结论

- 远程 IDE 里的「选 Python 解释器」不是编辑器自己完成的，它交给一个独立的原生进程 **PET（Python Environment Tools）**。扩展通过 JSON-RPC 把「去哪里找」告诉它，这个请求就是 `configure`。
- `configure` 是**同步阻塞**的：返回之前必须把 `environmentDirectories` 里的通配走成真实目录。在百万文件级的网络盘工作区上走不完，扩展侧 30 秒硬超时后杀进程重启，三次都失败就彻底放弃。
- 台面上看到的是 `PET failed after 3 restart attempts`，实际故障点是「目录搜索范围」而不是 PET 本身：同样的 PET，只做 conda 发现只需 2.8 秒。
- 修复只需一行：把 `python-envs.workspaceSearchPaths` 设为 `[]`，让 `configure` 不再带通配。清空后同一请求 **0.00 秒**返回。
- 这个话题与 Pylance 被许可证拒绝启动是两个独立故障，两者叠加时表现为「Python 既没有语言服务，也没有解释器」。两者的区分方法见下文[与 Pylance 故障的区别](#与-pylance-故障的区别)。

## 目录

- [场景：一选解释器就报错](#场景一选解释器就报错)
- [总览图：一次 configure 经过哪些对象](#总览图一次-configure-经过哪些对象)
- [PET 是什么：被拆出去的独立进程](#pet-是什么被拆出去的独立进程)
- [configure 的四个字段与来源](#configure-的四个字段与来源)
- [为什么它会阻塞到超时](#为什么它会阻塞到超时)
- [失败链路：30 秒、三次重启、放弃](#失败链路30-秒三次重启放弃)
- [本次实测算例](#本次实测算例)
- [修复：清空工作区搜索目录](#修复清空工作区搜索目录)
- [适用条件与边界](#适用条件与边界)
- [复现证据与源码位置](#复现证据与源码位置)

## 场景：一选解释器就报错

远程工作区打开后，点「Python: Select Interpreter」直接弹出：

```text
Python Environment Tools (PET) failed after 3 restart attempts.
Please reload the window or check the output channel for details.
To debug, run "Python Environments: Run Python Environment Tool (PET) in Terminal"
from the Command Palette.
```

扩展的输出通道里对应记录是：

```text
[pet] configure: Sending configuration update: {"workspaceDirectories":[".../lw"],
      "environmentDirectories":[".../lw/**/.venv"], ...}
[pet] configure: Configuration error Request 'configure' timed out after 30000ms
[pet] Restarting Python Environment Tools (attempt 1/3, waiting 1000ms)
[pet] Python Environment Tools exited unexpectedly with code null, signal SIGTERM
```

与此同时解释器选择链也断了：`[interpreterSelection] lw: none (source: defaultEnvManager)`。依赖解释器的功能（Python 扩展选环境、调试、以及向下游语言服务传递解释器）全部降级。

## 总览图：一次 configure 经过哪些对象

先看四个对象之间的关系，再按编号读：①是两个进程和它们之间的通道，②是请求携带的字段，③是真正卡住的位置，④是超时连锁与修复前后的对比。

[![语言服务：PET configure 为什么卡住（1/2）](../../_static/img/document-figures/pet-configure-screen.png)](../../_static/img/document-figures/pet-configure.png)

[![语言服务：PET configure 为什么卡住（2/2）](../../_static/img/document-figures/pet-configure-screen-02.png)](../../_static/img/document-figures/pet-configure.png)

两张分图按从上到下编号阅读，点击可看完整图；完整矢量图见 [`pet-configure.svg`](../../_static/img/document-figures/pet-configure.svg)。图中数字来自下文「本次实测算例」，标注为 reported 的部分是 2026-12-08 的实机观测，不是教学假设。

读图要点：图中两条竖直关系容易被混淆。**扩展宿主**（Node 进程）负责 UI 与设置，**PET server**（Rust 子进程）负责真正去文件系统里找环境。`configure` 是宿主向 PET 下发配置，返回的 `null` 只表示「收到了」，环境清单要等随后的 `refresh` 一条条推回。因此「configure 超时」并不代表找不到环境，而是「连配置都没确认完」。

## PET 是什么：被拆出去的独立进程

PET 是随 `ms-python.vscode-python-envs` 扩展分发的原生二进制，扩展版本 1.20.1 对应 `python-env-tools/bin/pet`，版本号 `0.1.0`，体积约 19 MB。

| 用法 | 命令 | 作用 |
|---|---|---|
| 命令行 | `pet find -l` | 一次性列出发现的全部环境 |
| 命令行 | `pet resolve` | 给出某个解释器的详细信息 |
| 服务模式 | `pet server` | 常驻进程，扩展通过 stdio 上的 JSON-RPC 与其交互 |

为什么要拆成独立进程：查找环境要 fork `conda info`、`poetry`、`pipenv`，还要遍历目录。这些放进写 UI 的 Node 扩展宿主会阻塞主线程，所以微软把它做成独立的本地进程，用消息通信。

它不是 LSP。只是借用了 LSP 的 `Content-Length` 分帧格式，方法名是自己定义的一套：

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}
→ {"error":{"code":-1,"message":"Failed to find handler for request initialize"}}
```

实际存在的方法是 `configure`、`refresh`、`find`、`list`、`resolve`。其中 `refresh` 不是一问一答：服务端会以通知形式逐条推送 `manager` 和 `environment`，最后才结束。

## configure 的四个字段与来源

扩展启动和每次刷新时下发同一份配置，字段与设置项的对应关系如下（取自日志原文与本机 `package.json` 的 defaults）：

| 字段 | 内容 | 来源 |
|---|---|---|
| `workspaceDirectories` | 工作区根目录，用于识别项目内环境 | 当前打开的工作区文件夹 |
| `environmentDirectories` | 额外要搜索的目录，**支持通配** | `python-envs.workspaceSearchPaths`，默认 `["./**/.venv"]` |
| `pipenvExecutable` / `poetryExecutable` | 探测这两类环境管理器的入口 | 对应 `python.pipenvPath` 等设置 |
| `cacheDirectory` | 解释器信息缓存，避免反复 spawn python 取版本 | 扩展 globalStorage 下的 `pythonLocator` |

有两点容易踩：

1. `python-envs.workspaceSearchPaths` **只支持工作区级或工作区文件夹级**。写进用户设置会被忽略——扩展源码里显式记录了这条告警：`python-envs.workspaceSearchPaths is set at the user/global level, but this setting can only be set at the workspace or workspace folder level`。
2. 默认值 `./**/.venv` 会被扩展拼成绝对路径 `<工作区>/**/.venv` 再下发。工作区越大，这个通配对 PET 的代价越大。

## 为什么它会阻塞到超时

关键在 `configure` 是**同步**的：服务端要把 `environmentDirectories` 里的通配先展开成真实目录集合，再回复 `result: null`。这一步就是走文件系统。

本工作区的情况：根目录是项目集合（`models`、`benchmark-sources`、`datasets`、`psrl`、`bk` 等），整体在网络盘上，量级到百万文件。递归找一个 `.venv` 的代价实测为：

```text
$ time timeout 40 find . -type d -name ".venv"
real    0m40.033s        # 40 秒上限到点仍未结束
```

于是同一份配置出现两种结果：

| `environmentDirectories` | `configure` 响应 |
|---|---|
| `[]`（空） | **0.00 秒**返回 `{"result": null}` |
| `[".../lw/**/.venv"]` | **> 60 秒**没有任何响应 |

这就是「PET 本身没问题，但它被要求做一件做不完的事」的完整解释。同一台机器上 `pet find -l` 只要 2.8 秒——因为它找的是 conda 与全局解释器，不扫工作区通配。

## 失败链路：30 秒、三次重启、放弃

```text
第 1 次 configure ──30 秒超时──> 杀掉卡住的 PET 进程
                                      ↓
第 2 次 configure ──30 秒超时──> 再杀、再重启（attempt 2/3）
                                      ↓
第 3 次 configure ──30 秒超时──> 放弃，抛 PET failed after 3 restart attempts
                                      ↓
下游集体降级：Select Interpreter 报错、interpreterSelection 变 none、
             语言服务拿不到解释器、类型解析退化为 Unknown
```

这里的 30 秒是**扩展侧**硬编码的判断（`Request 'configure' timed out after 30000ms`），不是 PET 自己报错。PET 只是慢，然后被父进程 `SIGTERM`：日志里写作 `exited unexpectedly with code null, signal SIGTERM`。

另一个容易误判的点：三次重启是**并发失败**的而不是逐次变慢。三次都卡在同一个位置，说明问题在配置内容，与进程启动是否健康无关。

## 本次实测算例

同一台机器、同一天，四个数字放在一起就能定位问题：

| 观测 | 命令 / 方式 | 结果 |
|---|---|---|
| 工作区递归找 `.venv` | `find . -type d -name .venv` | 40 秒上限到点未结束 |
| 带通配的 configure | 直接对 `pet server` 发 JSON-RPC | > 60 秒无任何响应 |
| 清空目录的 configure | 同上，`environmentDirectories: []` | 0.00 秒返回 `null` |
| PET 自身的环境发现 | `pet find -l` | 2.8 秒，191 个环境（188 conda + 3 global） |

把 2 秒级的「正常发现」和 60 秒以上的「通配展开」放在一起看，结论很明确：超时不是 PET 性能问题，而是搜索范围问题。

## 修复：清空工作区搜索目录

在工作区的 `.vscode/settings.json` 里加一行：

```json
{
    "python-envs.workspaceSearchPaths": []
}
```

为什么是空数组而不是删掉这一项：该设置有默认值 `["./**/.venv"]`，删掉会退回默认；置空后扩展的循环不产生任何条目，`environmentDirectories` 变成 `[]`，`configure` 立刻返回。源码里也确认了空数组不会回退默认值。

修复后的状态需要**重载窗口**才生效。这次修复时 PET 已经「失败三次」退出，设置变更只会让解释器优先级重算，不会重新下发 `configure`；重载后新的配置才会被使用。

验证顺序与预期结果：

1. 重载窗口。
2. 输出通道不再出现 `PET failed after 3 restart attempts`。
3. `Python: Select Interpreter` 能列出 191 个环境，选到目标 conda 环境。
4. 解释器选择成功后，依赖它的语言服务会拿到正确解释器，`Unknown` 类型解析随之消失。

## 适用条件与边界

- **这条修复只针对「工作区通配导致 configure 阻塞」**。如果 PET 失败来自二进制不可执行、平台不匹配或 conda 本身损坏，清空字段不会解决，需要按 PET 输出通道逐项排查。
- 代价是**失去工作区内 `.venv` 的自动发现**。本工作区没有 `.venv`（递归查找 40 秒也没找到任何一个），所以没有损失；如果某个项目确实依赖 `.venv`，应改为显式登记：把具体路径写进 `python-envs.workspaceSearchPaths`，或使用 `python-envs.pythonProjects`。
- 30 秒是扩展侧常量，不同版本可能调整。本文数字来自 python-envs `1.20.1`，不要把这个阈值当作长期契约。
- 数字都在网络盘工作区上测得。本地 SSD 工作区即使包含同样多的文件，耗时也会明显不同；换环境后应重新实测，而不是直接套用 60 秒的结论。

## 与 Pylance 故障的区别

这次排查同时遇到两个独立故障，现象相似但原因无关：

| 故障 | 表现 | 根因 | 处理 |
|---|---|---|---|
| PET configure 超时 | 选解释器弹 PET 报错 | 工作区通配遍历网络盘 | 清空 `workspaceSearchPaths` |
| Pylance 未启动 | `No Document Symbol provider available for language "python"` | 许可证校验在衍生 IDE 中直接退出（0.5 秒退出码 1，stderr 只有微软许可条款） | 安装 basedpyright 并卸载 Pylance |

两者都不修时，Python 表现为「既没有语言服务，也选不出解释器」，容易误判成同一个问题。判断方法很简单：看 `Python 语言服务器` 输出通道是空的（语言服务问题），还是 PET 输出通道在反复超时（环境发现问题）。

## 复现证据与源码位置

| 内容 | 位置 |
|---|---|
| 本图生成脚本（含全部坐标与数字） | [`pet_configure.py`](../../_static/img/document-figures/pet_configure.py) |
| 屏幕版分图渲染器（按面板切分 800px 页） | [`screen.py`](../../_static/img/document-figures/screen.py) |
| 图规格与登记（含哈希） | [`catalog.json`](../../_static/img/document-figures/catalog.json) |
| 图表覆盖与链接检查 | [`check.py`](../../_static/img/document-figures/check.py) |

复现 `configure` 阻塞的最小方式（不依赖编辑器）：向 `pet server` 的 stdin 写入 `Content-Length` 分帧的 JSON-RPC 请求，第一次带 `environmentDirectories: ["<工作区>/**/.venv"]`，第二次带空数组，比较两者返回时间。注意 `initialize` 不存在，直接发 `configure` 即可。

外部依赖位置（不在本仓库内，仅作定位参考）：

```text
<扩展目录>/ms-python.vscode-python-envs-1.20.1-linux-x64/python-env-tools/bin/pet
<扩展目录>/ms-python.vscode-python-envs-1.20.1-linux-x64/dist/extension.js
<用户数据目录>/logs/<会话>/exthost*/ms-python.vscode-python-envs/Python Environments.log
```
