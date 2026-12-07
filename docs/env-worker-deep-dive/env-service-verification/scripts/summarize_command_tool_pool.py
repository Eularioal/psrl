"""Summarize GPU tools with trajectory versus command scoped container borrowing."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def main(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    data = json.loads((root / 'comparison.json').read_text())
    assert data['completed'], 'All paired arms must complete.'
    grouped = defaultdict(list)
    for row in data['results']:
        grouped[(row['settings']['inter_command_delay_s'], row['settings']['strategy'])].append(row)
    summaries = []
    for (delay, strategy), rows in sorted(grouped.items()):
        changed = total = 0
        for row in rows:
            per_task = defaultdict(dict)
            for command in row['commands']:
                per_task[command['task']][command['mode']] = command.get('container')
            for containers in per_task.values():
                if containers.get('train') and containers.get('verify'):
                    total += 1
                    changed += containers['train'] != containers['verify']
        summaries.append({
            'delay_s': delay, 'strategy': strategy,
            **{key: mean(row[key] for row in rows) for key in ('setup_s', 'work_s', 'cleanup_s', 'total_s')},
            'runs_s': [row['total_s'] for row in rows],
            'container_changes': changed, 'tracked_trajectories': total,
        })
    (root / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    font = FontProperties(fname=str(root / 'DroidSansFallback.ttf'))
    labels = {'trajectory': 'Env 轨迹借容器', 'command': 'Env 命令借容器', 'rlinf': 'RLinf 工具池'}
    colors = {'trajectory': '#5d87b4', 'command': '#4eaa88', 'rlinf': '#d9a25c'}
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), dpi=100)
    for ax, delay in zip(axes, sorted({row['delay_s'] for row in summaries})):
        rows = [next(r for r in summaries if r['delay_s'] == delay and r['strategy'] == strategy)
                for strategy in labels]
        for i, row in enumerate(rows):
            ax.barh(i, row['total_s'], color=colors[row['strategy']], height=.6)
            ax.plot(row['runs_s'], [i] * len(row['runs_s']), '|', color='#28313b', markersize=13)
            ax.text(max(row['runs_s']) + 1, i, f"{row['total_s']:.2f}s", va='center', fontsize=12)
        ax.set_yticks(range(3), labels.values(), fontproperties=font, fontsize=12)
        ax.invert_yaxis()
        ax.set_xlim(0, max(row['total_s'] for row in rows) * 1.22)
        ax.set_title(f'命令间等待 {delay} 秒', fontproperties=font, fontsize=15)
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1].set_xlabel('总秒数含准备与清理；柱为平均，短竖线为两次测量', fontproperties=font, fontsize=12)
    fig.suptitle('容器借用粒度：连续命令与模拟模型等待', fontproperties=font, fontsize=16)
    fig.text(.02, .01, '真实 CIFAR-10 / COCO GPU 训练与评分；每组四轨迹、八命令；0 PSRL 策略 step。',
             fontproperties=font, fontsize=10)
    fig.subplots_adjust(left=.26, right=.98, top=.86, bottom=.14, hspace=.5)
    for suffix in ('png', 'svg'):
        fig.savefig(root / f'comparison.{suffix}')
    plt.close(fig)
    lines = ['# 命令级容器复用：真实 GPU 工具对照', '',
             '本轮保留同一 GPU、两个容器、9 GiB 总预算和每命令 4 GiB 预约。改变容器借用范围，'
             '并对照本地接入的 RLinf 工具池。模型回复等待使用明确的 0／12 秒延时模拟。', '',
             '![容器借用粒度对比](comparison.png)', '',
             '每组四条轨迹，CIFAR-10、COCO 各两条。每条执行一次视觉训练和一次评分，共八条 GPU 命令。'
             '每次训练 32 epoch、128 次环境模型更新。PSRL 策略训练与模型请求均为零。'
             '两种等待场景、三种执行策略、正反两次，共十二组、48 条轨迹、96 条 GPU 命令。', '',
             '| 命令间等待 | 容器借用方式 | 准备秒 | 执行与等待秒 | 收尾秒 | 全程秒 | 两次全程秒 |',
             '|---|---|---:|---:|---:|---:|---|']
    for row in summaries:
        lines.append(f"| {row['delay_s']} 秒 | {labels[row['strategy']]} | {row['setup_s']:.2f} | "
                     f"{row['work_s']:.2f} | {row['cleanup_s']:.2f} | {row['total_s']:.2f} | "
                     + ' / '.join(f'{value:.2f}' for value in row['runs_s']) + ' |')
    lines += ['', '所有组逐任务核对评分和更新次数。检查点比较：'
              + json.dumps(data['checkpoint_comparison'], ensure_ascii=False) + '。', '',
              'Env 命令组每次重新绑定任务、核对外置模型文件身份，命令结束并重置后即归还容器。'
              '同一任务的命令串行，失败或取消通过池删除故障容器。'
              'Env 轨迹组在模拟模型等待期间保留容器，GPU 仍按命令归还。', '',
              '原始结果：[comparison.json](comparison.json)。配置与边界：[protocol.json](protocol.json)。'
              '各组 artifact-manifest.json 保存任务、代码数据版本和 checkpoint 哈希，'
              'physical-release.json 保存组间清理证据。完整 PSRL 训练和任意 agent shell 的接入待验证。', '']
    (root / 'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
