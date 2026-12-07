"""Draw measured container occupancy and durable artifact handoff for pooled commands."""

import argparse
import json
from pathlib import Path


def main(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Patch

    data = json.loads((root / 'comparison.json').read_text())
    assert data['completed'], 'Timeline evidence requires the complete comparison.'
    selected = [next(row for row in data['results']
                     if row['settings']['strategy'] == strategy and row['settings']['inter_command_delay_s'] == 12)
                for strategy in ('trajectory', 'command')]
    font = FontProperties(fname=str(root / 'DroidSansFallback.ttf'))
    task_ids = [task['id'] for task in selected[0]['settings']['tasks']]
    names = dict(zip(task_ids, 'ABCD'))
    colors = dict(zip(task_ids, ['#5485ba', '#4b9f85', '#b884b5', '#d7a356']))
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), dpi=100, sharex=True)
    latest = 0
    for ax, row, title in zip(axes, selected, ('轨迹借容器：灰色期间仍占槽位', '命令借容器：等待时可服务其他任务')):
        start = min(task['queued_at'] for task in row['trajectories'])
        containers = list(dict.fromkeys(command['container'] for command in row['commands']))
        for task in task_ids:
            commands = sorted((c for c in row['commands'] if c['task'] == task), key=lambda c: c['submitted_at'])
            train, verify = commands
            if row['settings']['strategy'] == 'trajectory':
                y = containers.index(train['container'])
                ax.barh(y, verify['submitted_at'] - train['finished_at'], left=train['finished_at'] - start,
                        color='#d6d9df', height=.65)
            for command in commands:
                y = containers.index(command['container'])
                left = command['submitted_at'] - start
                width = command['finished_at'] - command['submitted_at']
                latest = max(latest, left + width)
                ax.barh(y, width, left=left, color=colors[task], height=.65)
                text = names[task] + ('训' if command['mode'] == 'train' else '评')
                ax.text(left + width / 2, y, text, ha='center', va='center', color='white',
                        fontproperties=font, fontsize=11)
        ax.set_yticks(range(len(containers)), [f'容器 {i+1}' for i in range(len(containers))],
                      fontproperties=font, fontsize=12)
        ax.set_ylim(1.6, -.6)
        ax.set_title(title, fontproperties=font, fontsize=14)
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1].set_xlim(0, latest + 3)
    axes[-1].set_xlabel('从本组轨迹派发开始计时 / 秒', fontproperties=font, fontsize=12)
    fig.suptitle('同四条轨迹：让容器跨过模型等待去执行其他命令', fontproperties=font, fontsize=16)
    fig.legend(handles=[Patch(color=colors[t], label=names[t]) for t in task_ids]
               + [Patch(color='#d6d9df', label='等待 12 秒及相邻调度开销')],
               loc='lower center', ncol=5, prop=font, frameon=False, bbox_to_anchor=(.5, .07))
    fig.text(.04, .045, '彩色条为 GPU 命令提交至返回；留白还包括绑定与重置开销。',
             fontproperties=font, fontsize=10)
    fig.text(.04, .015, '训练产物在任务独立目录，评分前核对身份和哈希；上下两组共用数据、代码和容量。',
             fontproperties=font, fontsize=10)
    fig.subplots_adjust(left=.13, right=.98, top=.85, bottom=.27, hspace=.5)
    for suffix in ('png', 'svg'):
        fig.savefig(root / f'container-timeline.{suffix}')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
