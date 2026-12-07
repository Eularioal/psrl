"""Plot measured control preparation with explicitly simulated model and weight work."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
EVIDENCE = BASE / "results/initialization-focus-20261203/control-runtime-matched-probe.json"
FIGURES = BASE.parent / "experiments"


def main():
    result = json.loads(EVIDENCE.read_text())
    if result.get("status") != "complete":
        raise ValueError("A complete CPU control probe is required.")
    model = result["synthetic_model_preparation_s"]
    weights = result["synthetic_weight_preparation_s"]
    late, early = [result["arms"][key] for key in ("overlap", "early_runtime")]
    late_end, early_end = [arm["through_activated_s"] for arm in (late, early)]
    imported = early["runtime_preparation"]["elapsed_s"]
    plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), sharex=True)
    fig.subplots_adjust(left=.19, right=.95, top=.80, bottom=.24, hspace=.62)
    for index, (axis, end) in enumerate(zip(axes, (late_end, early_end))):
        weight_start = model if index == 0 else max(model, imported)
        axis.barh(0, model, color="#5473b8", height=.6)
        axis.barh(0, weights, left=weight_start, color="#49a68b", height=.6)
        control_start = model if index == 0 else 0
        control_duration = late_end - model if index == 0 else imported
        axis.barh(1, control_duration, left=control_start, color="#da8740", height=.6)
        axis.text(model / 2, 0, f"模型准备 {model:g}s", ha="center", va="center", color="white")
        axis.text(weight_start + weights / 2, 0, f"权重\n{weights:g}s", ha="center", va="center", color="white", fontsize=10)
        axis.text(control_start + control_duration / 2, 1, f"导入与连接 {control_duration:.1f}s",
                  ha="center", va="center", color="white", fontsize=11)
        axis.axvline(end, color="#ab3c3c", linestyle="--", linewidth=1.5)
        axis.text(end + 1, .5, f"{end:.2f}s\n才可开放", va="center", color="#ab3c3c", fontsize=11)
        axis.set(yticks=[0, 1], yticklabels=["共同准备", "Router准备"], ylim=(1.7, -.7),
                 xlim=(0, max(late_end, early_end) + 20))
        axis.set_title("① 原顺序：模型就绪后才导入" if index == 0 else "② 新顺序：模型准备期间先导入",
                       loc="left", fontsize=12)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.grid(axis="x", alpha=.15)
    axes[-1].set_xlabel("从 Router 就绪起的秒数（局部区间，非整个作业）")
    fig.suptitle(f"提前导入后，控制准备少等 {late_end - early_end:.2f} 秒", fontsize=16)
    fig.text(.04, .86, "真实 Ray＋真实 vLLM 控制类型；无 GPU 模型和训练。", fontsize=12)
    fig.text(.04, .055,
             "蓝、绿段为固定等待模拟，橙段来自实际进程测量。\n"
             "两组均在准备结束、显存检查通过后才开放共享，未提前执行命令。\n"
             "两组使用正式实验相同的依赖扫描补丁；整个作业是否持平仍待实机验证。",
             fontsize=11)
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"initialization-control-preparation.{extension}", dpi=100)
    plt.close(fig)


def plot_manager_order():
    """Explain manager preparation order with teaching durations, not measured speedup."""
    plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), sharex=True)
    fig.subplots_adjust(left=.17, right=.95, top=.80, bottom=.23, hspace=.7)
    for ax, early in zip(axes, (False, True)):
        manager_start = 0 if early else 160
        end = 180 if early else 200
        ax.barh(0, 160, height=.55, color="#5473b8")
        ax.barh(0, 20, left=160, height=.55, color="#49a68b")
        ax.text(80, 0, "模型加载 160s", color="white", va="center", ha="center")
        ax.text(170, -.45, "权重20s", va="center", ha="center", fontsize=11)
        ax.barh(1, 40, left=manager_start, height=.55, color="#89599c")
        ax.text(manager_start+20, 1, "准备\n40s", color="white", va="center", ha="center", fontsize=11)
        if early:
            ax.plot([40, 180], [1, 1], color="#89599c", linestyle="--", linewidth=2)
            ax.text(110, .65, "已准备好，等权重就绪", ha="center", fontsize=11)
        ax.axvline(end, color="#ae4545", linestyle="--")
        ax.text(end+3, .6, f"{end}s\n可派发", va="center", fontsize=11, color="#ae4545")
        ax.set(yticks=[0, 1], yticklabels=["模型与权重", "CPU管理器"], ylim=(1.7, -.7), xlim=(0, 230))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.15)
        ax.set_title("② 当前改动：服务句柄齐备就准备" if early else "① 上一版：模型加载后才准备", loc="left", fontsize=13)
    axes[-1].set_xlabel("从模型加载开始的秒数（教学假设，非实测）")
    fig.suptitle("提前创建管理器，为什么可能少等一段？", fontsize=16)
    fig.text(.04, .86, "两个顺序完成相同准备工作；初始权重与准入检查完成后才派发。", fontsize=12)
    fig.text(.04, .045,
             "上：160＋max(20,40)＝200s；下：max(160＋20,40)＝180s。\n"
             "假设并行不拖慢模型，最多省20s。实测若增加CPU或文件等待，收益会减少。\n"
             "三策略共用改动；同机新旧完整方案检验净收益，新三策略检验相对差距。", fontsize=11)
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"initialization-manager-order.{extension}", dpi=100)
    plt.close(fig)


def plot_control_transport():
    """Show why a control client does not need the inference implementation."""
    from matplotlib.patches import FancyBboxPatch

    evidence = BASE / "results/control-rpc-startup-20261203/real-ray-probe.json"
    result = json.loads(evidence.read_text())
    old, new = [result["arms"][key]["ready_s"] for key in ("ray_handle", "json_endpoint")]
    plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.subplots_adjust(left=.02, right=.98, top=.91, bottom=.02)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def box(x, y, w, h, text, color, size=12):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.5", facecolor=color,
                                   edgecolor="#526776", linewidth=.8))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=size)

    fig.suptitle("只发控制消息，为什么会加载一套推理依赖？", fontsize=16)
    ax.text(2, 97, "① 旧连接：Ray 接收句柄时还原工作类", fontsize=13, weight="bold")
    box(2, 64, 39, 28, "", "#eaf0f5")
    ax.text(21.5, 89, "Router：CPU 调度进程", ha="center", fontsize=12)
    box(5, 68, 33, 13, "额外导入 Torch／vLLM\n没有在这里加载模型权重", "#f7d3a6", 11)
    ax.text(21.5, 84, "只想查询余量、申请与归还", ha="center", fontsize=11)
    box(62, 64, 36, 28, "已有推理进程\nvLLM 实现＋GPU 模型\n持有原来的准入锁与状态", "#dbe9f6", 12)
    ax.annotate("句柄携带类引用", xy=(42, 82), xytext=(61, 82), ha="right", fontsize=10,
                arrowprops={"arrowstyle":"->", "color":"#bc7840"})
    ax.text(50, 71, f"局部就绪\n{old:.2f} 秒", ha="center", color="#a35b22", fontsize=12)
    ax.text(2, 55, "② 新连接：地址＋凭据＋JSON，原控制函数继续执行", fontsize=13, weight="bold")
    box(2, 22, 39, 28, "", "#eaf0f5")
    ax.text(21.5, 47, "Router：CPU 调度进程", ha="center", fontsize=12)
    box(5, 26, 33, 13, "轻量客户端\n实测未导入 Torch／vLLM", "#cde8dc", 11)
    ax.text(21.5, 42, "同样查询余量、申请与归还", ha="center", fontsize=11)
    box(62, 22, 36, 28, "同一个推理进程\n复用 gRPC 服务\n同一组校验、锁和归还状态", "#dbe9f6", 12)
    ax.annotate("小型控制消息", xy=(61, 40), xytext=(42, 40), ha="left", fontsize=10,
                arrowprops={"arrowstyle":"->", "color":"#2f876a"})
    ax.text(50, 29, f"局部就绪\n{new:.2f} 秒", ha="center", color="#2f876a", fontsize=12)
    ax.text(2, 13, "数值：实际 Ray／gRPC 连接探针；没有加载 GPU 模型或派发任务。", fontsize=11)
    ax.text(2, 7, "减少重复依赖，不省略安全检查；40秒不能直接从整段初始化中扣除。", fontsize=11)
    ax.text(2, 1, "探针两组完成并保存记录；外层退出码137，原因未定，详见正文边界。", fontsize=10)
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"initialization-control-rpc.{extension}", dpi=100)
    plt.close(fig)


def plot_semantic_boundary():
    """Separate live measurements and training semantics from import preparation."""
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams.update({"font.family": "Droid Sans Fallback", "font.size": 12, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(8, 5.9))
    fig.subplots_adjust(left=.025, right=.975, bottom=.035, top=.91)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def box(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.4", facecolor=color,
                                   edgecolor="#52687a", linewidth=1))
        ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=12)

    def arrow(a, b, label, y):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": "#426d88", "lw": 1.8})
        ax.text((a[0]+b[0])/2, y, label, ha="center", va="center", fontsize=11)

    fig.suptitle("减少准备工作，怎样保留真实负载和训练规则？", fontsize=16)
    ax.text(1, 98, "① 负载采样仍走原路径；请求数变化来自活跃引擎", va="top", fontsize=13)
    box(1, 70, 29, 19, "vLLM真实请求集合\n已接收、尚未完成\n示例：3条 → 7条", "#dbe9f5")
    box(43, 70, 25, 19, "协调器\n每轮重新查询\n结合SMG排队量", "#d6eee5")
    box(80, 70, 19, 19, "借还决策\n原阈值\n原观察窗口", "#e6e0f2")
    arrow((30, 79), (43, 79), "原Ray调用", 92)
    arrow((68, 79), (80, 79), "本轮观测", 92)
    ax.text(1, 64, "取不到状态：跳过决策、重置低负载窗口；不补成0。\n"
            "请求数是真实统计，但不是SM利用率或显存占用率。", va="top", fontsize=12)
    ax.text(1, 48, "② 修改的是控制消息与类型依赖，原有检查和评分继续执行", va="top", fontsize=13)
    box(1, 22, 29, 19, "Router轻量客户端\n发送申请与归还\n不导入推理实现", "#d6eee5")
    box(48, 22, 51, 19, "已有vLLM进程中的原控制锁\n权重就绪＋同步状态＋显存余量\n通过才准入；归还确认后释放", "#dbe9f5")
    arrow((30, 31), (48, 31), "新gRPC消息", 43)
    ax.text(1, 16, "评分侧：类型标注不再加载模型部署代码；评分函数与奖励张量不变。\n"
            "CPU回归验证状态变化与评分；异步顺序可变，不承诺最终参数逐位一致。\n"
            "3→7是CPU状态测试的算例；真实GPU与训练验证另见对应实验记录。",
            va="top", fontsize=11)
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"initialization-semantic-boundary.{extension}", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manager-order", action="store_true")
    parser.add_argument("--control-rpc", action="store_true")
    parser.add_argument("--semantic-boundary", action="store_true")
    args = parser.parse_args()
    if args.semantic_boundary:
        plot_semantic_boundary()
    elif args.control_rpc:
        plot_control_transport()
    elif args.manager_order:
        plot_manager_order()
    else:
        main()
