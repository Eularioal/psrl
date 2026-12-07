"""Organize audited scheduling results by question and experimental batch."""

import json
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"
OUTPUT = BASE.parent / "experiments"
ARMS = ("episode_static", "command_static", "command_elastic")
LABELS = ("Episode 静态", "Command 静态", "完整方案")
RECENT = {
    "分卡扩展": ("vision-layout42", "vision-layout51"),
    "同机分卡校准": ("vision-calibration",),
    "机制消融": ("vision-mechanisms",),
    "启动服务优化": ("vision-startup-services",),
    "增加题目组压力": ("vision-queue-g20", "vision-queue-g40"),
    "压力顺序复测": ("vision-queue-g20-repeat",),
}


def read(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def savings(reference, method, metric="launch_to_cleanup_s"):
    return 100 * (reference[metric] - method[metric]) / reference[metric]


def gain(arms, reference, metric="launch_to_cleanup_s"):
    if reference not in arms or "command_elastic" not in arms:
        return "未配齐"
    value = savings(arms[reference], arms["command_elastic"], metric)
    return f"{'少' if value >= 0 else '多'} {abs(value):.2f}%"


def historical():
    sources = [
        ("普通 AIME · 2 步", "partition-short-2-20261126/aime/comparison.json"),
        ("普通 AIME · 10 步", "partition-three-way-20261125/command-static-10-retry/three-way-comparison.json"),
        ("高显存 AIME · 2 步", "partition-short-2-20261126/high-memory/comparison.json"),
        ("高显存 AIME · 10 步", "partition-diverse-10-20261126/high-memory/comparison.json"),
        ("视觉混合 · 2 步", "partition-short-2-20261126/vision-mix/comparison.json"),
        ("视觉混合 · 10 步", "partition-diverse-10-20261126/vision-mix/comparison.json"),
    ]
    cases = []
    for label, source in sources:
        data = read(RESULTS / source)
        arms = data["arms"]
        work = arms[ARMS[0]]["work"]
        if not all(arms[a].get("complete_workload") and arms[a]["work"] == work for a in ARMS):
            raise ValueError(f"Historical comparison is incomplete: {source!r}.")
        cases.append((label, source, arms))
    return cases


def progress(data):
    rows = []
    for label, prefixes in RECENT.items():
        counts = dict(complete=0, interrupted=0, failed=0, pending=0)
        for key, case in data["cases"].items():
            if key.split("/")[0] not in {p + "-20261130" for p in prefixes}:
                continue
            path = RESULTS / key
            for arm in read(path / "protocol.json")["arms"]:
                stamp = read(path / arm / "arm-result.json")
                if arm in case["arms"]:
                    state = "complete"
                elif stamp and (path / arm / "user-stop.json").exists():
                    state = "interrupted"
                elif stamp.get("status") == "failed":
                    state = "failed"
                else:
                    state = "pending"
                counts[state] += 1
        rows.append((label, counts))
    return rows


def select(data, *prefixes):
    return [(case["label"], key + "/comparison.json", case["arms"])
            for key, case in data["cases"].items()
            if any(key.startswith(prefix + "-20261130/") for prefix in prefixes)]


def comparison_table(rows, *, train=False):
    metric = "training_s" if train else "launch_to_cleanup_s"
    lines = [
        "| 批次与档位 | Episode 秒 | Command 秒 | 完整方案秒 | 相对 Episode | 相对 Command |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, source, arms in rows:
        cells = [f"{arms[a][metric]:.2f}" if a in arms else "未完成" for a in ARMS]
        link = f"[{label}](../env-service-verification/results/{source})"
        if not (RESULTS / source).exists():
            link = label
        lines.append(f"| {link} | {' | '.join(cells)} | {gain(arms, ARMS[0], metric)} | {gain(arms, ARMS[1], metric)} |")
    return "\n".join(lines)


def figure(name, caption):
    label, explanation = caption.split("：", 1)
    return f"[![{caption}]({name}.png)]({name}.svg)\n\n**{label}**　{explanation}\n"


def module_report(data):
    history = historical()
    status = progress(data)
    totals = {k: sum(c[k] for _, c in status) for k in status[0][1]}
    planned = sum(totals.values())
    lines = [
        "### 5.1 模块 A：跨任务与模型的正式主对照",
        "",
        "**问题：整套方案是否比两个静态池更早完成同样工作？** 本模块收录 11 月 25 至 27 日形成的八卡正式结果，"
        "三类负载、两档步数、三种策略共 18 次完整运行。普通 AIME 使用 8B 策略与 4B 环境模型，"
        "高显存 AIME 将环境模型增至 8B，并提高单命令预算。视觉混合使用 CIFAR-10 分类与 COCO 图像描述。"
        "高显存同时改变模型与预算，不能只归因于模型大小。",
        "",
        "下表为**启动至物理清理的总时间**。少表示完整方案更快，多表示更慢。每行只比较本场景的相同工作量，跨行不直接排名。",
        "",
        comparison_table(history),
        "",
        figure("report-module-history", "图 A：历史正式两档对照。横轴是完整方案节省的总时间比例，正值更快，负值更慢。每行使用自己的静态基准，不能跨行比较绝对耗时。"),
        "**结论。** 普通 AIME 与高显存 AIME 在两档均观察到完整方案比两个静态池更快。高显存十步实际借出的两张卡分别承接 49、46 条命令，"
        "提供了额外容量被真正使用的证据。视觉两步相对 Command 慢 14.42%，十步只快 1.36%，没有借卡，不能声称视觉稳定提速。",
        "",
        "**限制。** 普通 AIME 十步的 Command 静态来自原配置成功补跑，存在跨运行窗口差异。其请求 P95 从 Command 的 8.75 秒升至完整方案的 11.96 秒，"
        "说明作业提速也有推理尾延迟代价。所有结果是顺序单次测量，没有重复实验置信区间。历史单步仅作先导，"
        "保留在[八卡原始阶段记录](13-扩展对照_八卡单批次与多负载回放.md#单批次补测与十步对照)，不混入正式两档。",
        "",
        "### 5.2 模块 B：容量限制与静态分卡",
        "",
        "**问题：逐命令归还已释放大量资源后，共享和借卡还能提供多少增量？** 本模块使用同一类视觉任务，"
        "每步 10 个题目组、固定两张训练卡。先改变单卡预约上限，再改变独立环境卡与推理卡的数量。"
        "每卡八份与四份批次是受控容量设置，不代表已经学到了最佳并发。不同批次有节点和源码版本差异，不能串成单变量曲线。",
        "",
        "**B1：收紧单卡容量，以及独立节点上的分卡扩展。** 以下均为总时间，秒。",
        "",
        comparison_table(select(data, "vision-cap8", "vision-cap4", "vision-layout42", "vision-layout51")),
        "",
        "每卡八份十步成功借出两卡、承接 93 条命令，却仍比 Command 总时间多 7.50%。其中初始化多 64.59 秒，"
        "训练多约 10 秒。每卡四份十步相对 Episode 快 35.03%，相对 Command 慢 0.77%，说明这次主要收益已被命令归还获得。"
        "四环境两推理十步的完整方案在完成七步后出现批次交接 KeyError，未完成工作量不参加排名。",
        "",
        "**B2：同一节点校准 3 环境＋3 推理、4＋2、5＋1。** 同机校准控制了硬件节点，仍是顺序单次运行。",
        "",
        comparison_table(select(data, "vision-calibration")),
        "",
        figure("report-module-capacity", "图 B：视觉长档容量实验的总时间收益。各行都有完整三组，保持各自条件，不把跨节点差值当成分卡变化的效果。"),
        "同机 3＋3 十步中，从 Episode 的 1688.89 秒到 Command 的 1085.93 秒，再到完整方案的 1019.29 秒，"
        "前一步省 602.96 秒，后一步再省 66.64 秒。完整方案实际借出两卡，相对 Command 的训练阶段也从 804.32 秒降至 725.28 秒，"
        "因此该次增量并非只来自启动差异。另一节点的 5＋1 十步却比 Command 慢 1.11%，并未借卡。",
        "",
        "**能下的结论：** 静态配置会显著改变收益空间，完整方案有正负结果。"
        "同机两步中 4＋2 的完整方案用时最低，但同机 4＋2、5＋1 十步未配齐，尚不能认定长期最佳分卡，更没有完成独立留出任务上的最优静态基线评估。",
        "",
        "### 5.3 模块 C：共享与整卡借用的独立贡献",
        "",
        "**问题：完整方案是否优于其中最简单的组件？** 同一节点、3 环境＋3 推理＋2 训练卡，"
        "两步五种策略全部完成，十步仅三个主策略完成。仅共享保持 vLLM 常驻并关闭整卡借用。"
        "仅借卡禁止向常驻及交接中的推理卡注入新命令，核验进入出借状态后才接新环境命令。",
        "",
        "| 持卡与扩容策略 | 两步训练秒 | 两步总时间秒 | 十步训练秒 | 十步总时间秒 |",
        "|---|---:|---:|---:|---:|",
    ]
    mech = {s: data["cases"][f"vision-mechanisms-20261130/vision-{s}"]["arms"] for s in (2, 10)}
    for arm, label in zip(ARMS + ("command_shared", "command_lending"), LABELS + ("仅余量共享", "仅整卡借用")):
        cells = [f"{mech[s][arm][m]:.2f}" if arm in mech[s] else "未完成"
                 for s in (2, 10) for m in ("training_s", "launch_to_cleanup_s")]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    lines += [
        "",
        "**结论：两步里仅共享最快，尚不能证明机制越多越好。** 完整方案两步比 Command 总时间多 4.18%，"
        "十步则相对 Episode 少 31.18%、相对 Command 少 1.32%。两步完整方案与仅借卡都实际借出两卡。Episode 两步首轮另有冷启动因素，不能把其全部差值归为持卡机制。"
        "十步仅共享在第二步后按要求中止，仅借卡未开始，长期组件排名仍缺证据。",
        "",
        figure("queue-pressure-evidence", "图 C：同一机制消融两步中，命令平均等待减少，但整批只略早完成训练，启动差异抵消了收益。上图单命令均值与下图作业墙钟不是可直接相加的同一种指标。"),
        "80 条命令平均准入等待从 29.22 降至 16.98 秒，同时计算均值从 3.76 增至 6.18 秒。"
        "训练只少 5.57 秒，总时间反而多 20.81 秒。多个命令同时执行，不能将平均等待节省乘以命令数量来预测总时间收益。"
        "该结果也说明负收益不全是没有排队，竞争、准备阶段和最后返回的轨迹都可能限制收益。",
        "",
        "原始证据：[两步五策略](../env-service-verification/results/vision-mechanisms-20261130/vision-2/comparison.json) · "
        "[十步已完成三策略](../env-service-verification/results/vision-mechanisms-20261130/vision-10/comparison.json)。",
        "",
        "### 5.4 模块 D：初始化优化与运行顺序",
        "",
        "**问题：完整方案慢在固有控制逻辑，还是启动和运行窗口？** 这组实验分为两种不同修改。"
        "第一种提前准备控制连接，已进入初始化优化与顺序复测批。第二种把参数服务启动与数据准备重叠，"
        "用同机串行和重叠两种实现专门对照，不能混作同一项优化。",
        "",
        "**D1：控制连接前移后的三策略与顺序复测。** 表内为总时间，秒。",
        "",
        comparison_table(select(data, "vision-startup-optimized", "vision-startup-order")),
        "",
        "初始化优化批十步完整方案比 Command 总时间多 7.45%，初始化却只多 3.06 秒，主要差异转到训练等待。"
        "顺序复测十步完整方案比 Command 少 9.29%，仍没有共享或借卡。正负方向变化说明不能把观察值直接解释成固定调度开销，"
        "也不能将没有实际触发借卡的提速记为借卡收益。这些批次不能作为独立重复样本直接求平均。",
        "",
        "**D2：参数服务启动与数据准备重叠。** 同一策略串行与重叠的两步均完成，正的节省表示重叠更快。",
        "",
        "| 策略 | 串行初始化秒 | 重叠初始化秒 | 初始化节省秒 | 串行总时间秒 | 重叠总时间秒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    startup = {m: data["cases"][f"vision-startup-services-20261130/{m}-2"]["arms"] for m in ("serial", "overlap")}
    for arm, label in zip(ARMS, LABELS):
        a, b = (startup[m][arm] for m in ("serial", "overlap"))
        lines.append(f"| {label} | {a['initialization_s']:.2f} | {b['initialization_s']:.2f} | "
                     f"{a['initialization_s'] - b['initialization_s']:.2f} | {a['launch_to_cleanup_s']:.2f} | {b['launch_to_cleanup_s']:.2f} |")
    lines += [
        "",
        figure("report-module-startup", "图 D：同机两步启动优化。初始化均缩短约 3 至 11 秒，但 Episode 与完整方案的作业总时间略增，训练波动抵消了局部改善。"),
        "完整方案初始化少 11.10 秒，训练多 12.82 秒，最终总时间多 2.75 秒。"
        "这说明局部并行有效并不自动意味着全作业提速。十步串行仅两个静态组完成，完整方案在第四步后中止，重叠十步未开始。",
        "",
        "历史容器查询修复前后的运行另留在[详细报告](13-扩展对照_八卡单批次与多负载回放.md#容器查询修复后的视觉复测)。"
        "修复后十步完整方案曾比 Command 多 6.41%，其中 76.10 秒总差有 71.90 秒落在初始化。"
        "该批没有加载后续初始化优化，不能作为当前版本的初始化成本。",
        "",
        "### 5.5 模块 E：更高到达压力与未完成清单",
        "",
        "**问题：固定卡数，增加每步真实环境需求后，完整方案是否获得更大收益？** 固定 3 环境＋3 推理＋2 训练卡，"
        "每卡四份预约，单命令预算保持不变。每步题目组数从 10 提高到 20、40。这里复制现有任务并赋独立标识，"
        "增加独立执行次数，不是扩大底层图像数据集或宣称新 benchmark。",
        "",
        comparison_table(select(data, "vision-queue-g20", "vision-queue-g40")),
        "",
        "20 组两步的 Command 比 Episode 总时间少 19.31%，完整方案运行中被人工停止。40 组两步只有 Episode 完成。"
        "因此新增高压力数据目前支持命令归还的局部比较，**尚不能证明完整方案在该压力下比 Command 更快**。"
        "两个压力档的十步都未完成。20 组逆序复测原计划完整方案先跑，但停止前还在等待资源，六次均未开始。",
        "",
        f"**最近扩展批的停止时快照：{totals['complete']}/{planned} 次运行完整完成。** "
        f"另有 {totals['interrupted']} 次人工中止、{totals['failed']} 次代码异常、{totals['pending']} 次未启动。"
        "一次运行指一种策略跑完一个 2 步或 10 步档位，不是一个训练 step。这个分母只覆盖下表六类最近批次，"
        "不包含模块 A 的 18 次历史正式结果，也不包含较早的容量和初始化批，不能理解成全项目只有 42 次成功。",
        "",
        "| 最近批次 | 计划运行 | 完成 | 人工中止 | 代码异常 | 未启动 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, counts in status:
        lines.append(f"| {label} | {sum(counts.values())} | {counts['complete']} | {counts['interrupted']} | {counts['failed']} | {counts['pending']} |")
    lines += [
        "",
        figure("report-module-progress", "图 E：最近 70 次计划运行的完成度。人工让卡中止与代码故障分开统计，未完整完成的运行不计性能收益。"),
        "全部队列已于 11 月 30 日按要求停止并核验所属物理资源释放，自动接续关闭。本次仅整理已有证据，没有启动训练。"
        "四环境两推理十步的批次交接竞态已修复并通过两项针对性和十八项关联回归，新压力批已有三次短档静态运行完成正常链路，"
        "失败配置本身的完整长档回归尚未补齐。",
        "",
        "下一次获准恢复时，优先补 20 组两步完整方案、40 组两步 Command 与完整方案，再补高压力十步、同机分卡长档及机制消融长档。"
        "中止组重新完整执行，已完成且协议相同的静态组保留。若改代码或预算，需要重新冻结并说明配对边界。",
    ]
    return "\n".join(lines) + "\n"


def plot_modules(data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Droid Sans Fallback", "svg.fonttype": "none", "font.size": 12,
                         "axes.unicode_minus": False})

    def save(fig, name):
        for ext in ("png", "svg"):
            fig.savefig(OUTPUT / f"{name}.{ext}", dpi=100)
        plt.close(fig)

    def gain_chart(rows, name, title, foot):
        fig, ax = plt.subplots(figsize=(8, 5.6))
        fig.subplots_adjust(left=0.27, right=0.87, top=0.78, bottom=0.2)
        for i, arm in enumerate(ARMS[:2]):
            values = [savings(arms[arm], arms[ARMS[2]]) for _, _, arms in rows]
            y = [j + (i - 0.5) * 0.32 for j in range(len(rows))]
            ax.barh(y, values, height=0.3, color=("#d9973b", "#257da8")[i], label=f"相对 {LABELS[i]}")
            for yy, value in zip(y, values):
                ax.text(value + (0.6 if value >= 0 else -0.6), yy, f"{value:+.1f}%",
                        va="center", ha="left" if value >= 0 else "right", fontsize=11)
        ax.set_yticks(range(len(rows)), [label for label, _, _ in rows])
        ax.invert_yaxis()
        ax.axvline(0, color="#445566", linewidth=1)
        ax.set_xlim(-23, 49)
        ax.set_xlabel("启动至清理：完整方案节省比例（%）")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(loc="lower left", bbox_to_anchor=(-0.4, 1.04), ncol=2, frameon=False)
        fig.suptitle(title, fontsize=17, y=0.97)
        fig.text(0.04, 0.065, "← 负值更慢                  0                  正值更快 →", fontsize=12)
        fig.text(0.04, 0.02, foot, fontsize=11)
        save(fig, name)

    gain_chart(historical(), "report-module-history", "模块 A：正式主对照的收益与负结果",
               "各行三组同工作量，历史冻结代码，顺序单次测量。不是跨场景平均收益。")
    chosen = [
        ("单卡 8 份", "vision-cap8-20261130/vision-10"),
        ("单卡 4 份", "vision-cap4-20261130/vision-10"),
        ("同机校准 3＋3", "vision-calibration-20261130/e3r3-10"),
        ("另一节点 5＋1", "vision-layout51-20261130/vision-10"),
    ]
    gain_chart([(label, key, data["cases"][key]["arms"]) for label, key in chosen],
               "report-module-capacity", "模块 B：视觉十步，静态配置改变收益空间",
               "分卡数字为环境＋推理，另有两张训练卡。不同批次不能跨节点选最优。")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.subplots_adjust(left=0.23, right=0.89, top=0.73, bottom=0.21)
    for j, metric in enumerate(("initialization_s", "launch_to_cleanup_s")):
        for i, arm in enumerate(ARMS):
            a = data["cases"]["vision-startup-services-20261130/serial-2"]["arms"][arm]
            b = data["cases"]["vision-startup-services-20261130/overlap-2"]["arms"][arm]
            value = a[metric] - b[metric]
            y = i + (j - 0.5) * 0.32
            ax.barh(y, value, height=0.3, color=("#257da8", "#3e9671")[j],
                    label=("初始化节省", "全作业节省")[j] if i == 0 else None)
            ax.text(value + (0.35 if value >= 0 else -0.35), y, f"{value:+.2f}", va="center",
                    ha="left" if value >= 0 else "right", fontsize=11)
    ax.set_yticks(range(3), LABELS)
    ax.invert_yaxis()
    ax.set_xlim(-7, 28)
    ax.axvline(0, color="#445566", linewidth=1)
    ax.set_xlabel("串行时间减去重叠时间（秒），正值表示重叠更快")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.2, 1.04), ncol=2, frameon=False)
    fig.suptitle("模块 D：启动节省不等于作业总时间节省", fontsize=17, y=0.97)
    fig.text(0.035, 0.04, "同机、同策略两步对照。初始化改善 3 至 11 秒，训练波动可能抵消它。", fontsize=11)
    save(fig, "report-module-startup")
    rows = progress(data)
    fig, ax = plt.subplots(figsize=(8, 5.4))
    fig.subplots_adjust(left=0.25, right=0.93, top=0.76, bottom=0.18)
    names = ("complete", "interrupted", "failed", "pending")
    for i, (label, counts) in enumerate(rows):
        start = 0
        for state, color, desc in zip(names, ("#328568", "#d5a03c", "#c95351", "#ccd6df"), ("完成", "人工中止", "代码异常", "未启动")):
            value = counts[state]
            ax.barh(i, value, left=start, color=color, height=0.6, label=desc if i == 0 else None)
            if value:
                ax.text(start + value / 2, i, str(value), ha="center", va="center", fontsize=12)
            start += value
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_xlabel("一次运行 = 一种策略完成一个 2 步或 10 步档位")
    ax.set_xticks(range(0, 19, 3))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.32, 1.04), ncol=4, frameon=False, fontsize=11)
    fig.suptitle("最近扩展批：42 完成 / 70 计划，全部已停止", fontsize=17, y=0.97)
    fig.text(0.035, 0.04, "截至 2026-11-30 停止时。历史已完成实验另列，不在这 70 次的分母中。", fontsize=11)
    save(fig, "report-module-progress")
