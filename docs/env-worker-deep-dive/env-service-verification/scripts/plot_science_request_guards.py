"""Explain caller timeout and incomplete engine abort using a CPU audit scenario."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

def main(output):
 font=FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
 fig,ax=plt.subplots(figsize=(8,5.6),dpi=100)
 fig.patch.set_facecolor("#f5f8fc")
 ax.set(xlim=(0,10),ylim=(0,8))
 ax.axis("off")
 def text(x,y,s,size=12,color="#22354c"):
  ax.text(x,y,s,fontproperties=font,fontsize=size,color=color)
 text(.15,7.55,"边界审查：等待结束，与远端执行结束是两件事",16)
 text(.15,7.03,"① 同一请求：调用方超时断连，远端处理仍继续",13)
 for x,label in [(2,"发出请求"),(4,"调用方超时"),(8,"远端完成")]:
  ax.plot([x,x],[4.9,6.6],color="#bec9d5",linestyle="--")
  text(x-.35,6.7,label,10.5)
 text(.15,6.12,"调用方",12)
 text(.15,5.4,"服务端",12)
 ax.add_patch(Rectangle((2,5.93),2,.45,color="#397cb6"))
 ax.add_patch(Rectangle((2,5.2),2,.45,color="#3b947f"))
 ax.add_patch(Rectangle((4,5.2),4,.45,color="#df9853"))
 text(4.15,6.03,"停止等待、关闭连接",11)
 text(4.15,5.29,"仍在执行，取消信号没有传到这里",11)
 text(.15,4.56,"CPU真实Unix连接已复现；时间轴仅示意先后，无实测比例。",11)
 text(.15,3.94,"② 中止调用失败后：当前账本与引擎状态出现缺口",13)
 for x,w,title,value,color in [(0.2,2.9,"活动计数","0","#dfeaf6"),(3.4,2.9,"流式请求记录","仍有1条","#ffe3c8"),(6.6,3.1,"可接收请求","ready = true","#f9d8db")]:
  ax.add_patch(Rectangle((x,2.48),w,1.05,color=color))
  text(x+.15,3.16,title,12)
  text(x+.15,2.72,value,13)
 text(.15,1.96,"中止失败意味着远端停止尚未确认，计数归零不足以认定已空闲。",11.5)
 ax.add_patch(Rectangle((.15,.72),9.55,.88,color="#e0e8f4"))
 text(.35,1.24,"建议：记录失败并关闭该引擎准入；确认中止后再允许归还。",11.5)
 text(.35,.89,"上图为r7冻结版缺口；主目录修复见下一图，外层仍失败停止并清理。",10.5)
 text(.15,.2,"审查范围：实验共同底座。CPU注入缺口不等于本轮GPU任务已触发。",10.5)
 fig.subplots_adjust(left=.02,right=.99,top=.99,bottom=.02)
 output.mkdir(parents=True,exist_ok=True)
 for suffix in ("png","svg"):fig.savefig(output/f"science-request-guards.{suffix}")
 plt.close(fig)


def repaired(output):
    font = FontProperties(fname="/usr/share/fonts/google-droid/DroidSansFallback.ttf")
    fig, ax = plt.subplots(figsize=(8, 5.4), dpi=100)
    fig.patch.set_facecolor("#f5f8fc")
    ax.set(xlim=(0, 10), ylim=(0, 8))
    ax.axis("off")

    def text(x, y, value, size=12, color="#22354c"):
        ax.text(x, y, value, fontproperties=font, fontsize=size, color=color)

    text(.15, 7.55, "补齐后的保护：取消传到执行端，失败保留禁入", 15)
    text(.15, 7.0, "同一生成请求的取消流程（顺序示意，非实测耗时）", 12)
    for y, label, width, color in [(6.1, "调用方等待", 2.8, "#3b7db5"),
                                   (5.3, "RPC处理链", 4.8, "#d79645"),
                                   (4.5, "引擎生成", 4.3, "#379b82")]:
        text(.15, y + .1, label, 12)
        ax.add_patch(Rectangle((2, y), width, .45, color=color))
    ax.plot([4.8, 4.8], [4.4, 6.7], color="#a25a40", linestyle="--")
    text(4.95, 6.22, "超时断连", 11.5)
    text(7.0, 5.42, "确认收尾后结束", 11.5)
    text(6.45, 4.62, "中止流程完成或超时", 11.5)
    text(.15, 3.86, "控制操作另行处理：睡眠、唤醒、换权重完成本次收尾，失败则禁入。", 11)
    for x, color, title, lines in [
        (.2, "#deeee5", "中止成功", ["释放本地请求记录", "借卡前仍核实GPU物理状态"]),
        (5.1, "#f8dfdc", "中止失败 / 超时", ["保留未确认记录，ready=false", "设备隔离，状态查询报错终止本组"]),
    ]:
        ax.add_patch(Rectangle((x, 1.6), 4.65, 1.75, color=color))
        text(x + .15, 2.95, title, 13)
        for i, line in enumerate(lines):
            text(x + .15, 2.43 - i * .47, line, 11.5)
    text(.15, 1.05, "普通生成结束再核版本；总上下文限制同时约束输出与最少生成长度。", 11)
    text(.15, .43, "主目录已实现并通过CPU故障回归；实际GPU验收单列，r7保持原冻结版。", 10.5)
    fig.subplots_adjust(left=.02, right=.99, top=.99, bottom=.02)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"science-request-guards-repair.{suffix}")
    plt.close(fig)


if __name__=="__main__":
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--output",type=Path,required=True)
 args=parser.parse_args()
 main(args.output)
 repaired(args.output)
