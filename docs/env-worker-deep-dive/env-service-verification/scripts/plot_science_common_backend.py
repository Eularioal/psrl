"""Explain common training assets and reversible environment ownership."""

from plot_science_integration_failures import arrow, box, canvas, label, save


def main():
    fig, ax = canvas("共同底座：同一批 Science 轨迹，分别交给两套调度")
    label(ax, .25, 4.87, "共同条件：1.5B 策略模型 · Megatron · CIFAR-10＋COCO · 8 张 H20", 11)
    box(ax, .3, 3.94, 7.35, .64, "#e4eff9", "2 step × 16 题组 × 2 轨迹＝64 轨迹；每条 2 工具命令＋3 模型请求")
    label(ax, .3, 3.58, "初始物理分区（数字是 GPU 编号）", 12)
    for i in range(8):
        color = "#ebdff4" if i in (0, 3) else "#dbeafa" if i in (1, 2) else "#dff0d8"
        text = f"{i}\n" + ("训练" if i == 0 else "重算" if i == 3 else "推理" if i < 3 else "环境")
        box(ax, .32 + i * .93, 2.64, .79, .68, color, text)
    box(ax, .3, 1.35, 3.48, .95, "#dbeafa", "RLinf 原生动态\n请求迁移＋训练在线扩容\n作者调度目录逐文件保持一致")
    box(ax, 4.05, 1.35, 3.6, .95, "#dff0d8",
        "完整 Env 实验适配\n正式准入＋容器复用＋GPU 归还\n共享推理余量＋临时借整卡")
    arrow(ax, (1.7, 2.58), (1.7, 2.35))
    arrow(ax, (5.9, 2.58), (5.9, 2.35))
    label(ax, .3, .94, "共同计时：本组入口 → 模型与服务准备 → 两步训练 → 容器与显存释放", 11)
    label(ax, .3, .56, "另列 Episode 静态、Command 静态：量出持卡粒度与动态调度的增量。", 11)
    label(ax, .3, .22, "实现边界：原生 Megatron／vLLM 后端适配；生产 PSRL 的 SMG、NIXL 链路另行验证。", 10)
    save(fig, "science-common-backend")

    fig, ax = canvas("接线难点：GPU2 借给环境后，轨迹 A 的下一次请求去哪？")
    label(ax, .3, 4.86, "教学时序：A 的状态与检查点保留在主机／任务目录；每次生成可以选推理副本。", 11)
    stages = [("① 正常", "#dbeafa"), ("② 交接", "#fff0c8"), ("③ 借出", "#dff0d8"), ("④ 归还", "#eadff5")]
    for i, (title, color) in enumerate(stages):
        x = 1.35 + i * 1.59
        box(ax, x, 4.05, 1.43, .45, color, title)
    label(ax, .3, 3.51, "GPU1\n推理", 11)
    label(ax, .3, 2.65, "GPU2\n可借副本", 11)
    label(ax, .3, 1.8, "环境 A\n两条命令", 11)
    texts = [
        ["处理请求", "接收新请求", "处理 A 后续请求", "继续推理"],
        ["推理＋余量共享", "等在途生成结束", "权重备份至 CPU", "等命令归还→恢复"],
        ["独立卡排队", "余量足则先运行", "可用借出的容量", "完成后撤销权限"],
    ]
    for row, values in enumerate(texts):
        for col, value in enumerate(values):
            box(ax, 1.35 + col * 1.59, 3.23 - row * .85, 1.43, .53,
                stages[col][1], value)
    label(ax, .3, .91, "临时借用保存本轮权重；阶段结束的原生卸载允许下一轮重新同步权重。", 11)
    label(ax, .3, .53, "版本检查与归还确认决定何时恢复推理；显存账本始终跟随实际 GPU。", 11)
    label(ax, .3, .19, "实验适配已实现；上图表达机制与顺序，阶段宽度并非实测耗时。", 10)
    save(fig, "science-common-handoff")


if __name__ == "__main__":
    main()
