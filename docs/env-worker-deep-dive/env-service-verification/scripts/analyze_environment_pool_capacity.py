"""Explain completed tool comparisons using admission evidence and matched task times."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def analyze(root):
    data = json.loads((root / 'comparison.json').read_text())
    assert data['completed'], 'The comparison must complete before analysis.'
    grouped = defaultdict(list)
    for result in data['results']:
        settings = result['settings']
        commands = result['commands']
        phases = defaultdict(list)
        for command in commands:
            phases['command_latency_s'].append(command['finished_at'] - command['submitted_at'])
            phases['program_s'].append(command['result']['task_wall_s'])
            for stage in command.get('admission', {}).get('phases', []):
                phases[stage['phase']].append(stage['elapsed_s'])
        folder = Path(settings['output']).parent
        observation = folder / 'admission-observations.json'
        samples = json.loads(observation.read_text()) if observation.exists() else []
        waiting = [request['admission_memory'] for sample in samples for request in sample['requests']
                   if request.get('state') == 'waiting' and request.get('admission_memory')]
        row = {
            'folder': folder.name,
            'unit_gpu_memory_mb': settings.get('unit_gpu_memory_mb') if settings['arm'] != 'rlinf_pool' else None,
            'total_s': result['total_s'],
            'setup_s': result['setup_s'],
            'work_s': result['work_s'],
            'mean_command_phases_s': {name: mean(values) for name, values in phases.items()},
            'max_observed_admitted': max((sum(r.get('state') == 'active' for r in sample['requests'])
                                         for sample in samples), default=None),
            'first_wait_memory': waiting[0] if waiting else None,
        }
        grouped[settings['arm']].append(row)
    report = {
        'groups': dict(grouped),
        'summary': {name: {key: mean(row[key] for row in rows) for key in ('total_s', 'setup_s', 'work_s')}
                    for name, rows in grouped.items()},
        'checkpoint_comparison': data['checkpoint_comparison'],
    }
    (root / 'capacity-analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def draw(root, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle

    font = FontProperties(fname=str(root / 'DroidSansFallback.ttf'))
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), dpi=120, gridspec_kw={'height_ratios': [1.15, 1]})
    ax = axes[0]
    colors = ['#5186b8', '#53a78c', '#f0d3a3']
    for y, capacity, label in [(1, 8, '原配置：总预算 8 GiB'), (0, 9, '调整后：总预算 9 GiB')]:
        for left, width, color, text in [(0, 4, colors[0], 'A 预约 4 GiB'), (4, 4, colors[1], 'B 预约 4 GiB')]:
            ax.add_patch(Rectangle((left, y), width, .62, color=color))
            ax.text(left + width / 2, y + .31, text, ha='center', va='center',
                    fontproperties=font, color='white', fontsize=12)
        if capacity == 9:
            ax.add_patch(Rectangle((8, y), 1, .62, color=colors[2]))
            ax.text(8.5, y + .31, '余量', ha='center', va='center', fontproperties=font, fontsize=12)
        ax.text(0, y + .71, label, fontproperties=font, fontsize=12)
    ax.annotate('另有 0.1875 MiB 实测占用，\n第二条预约略超 8 GiB，持续等待', xy=(8, 1.3), xytext=(5, 2.05),
                fontproperties=font, fontsize=11, color='#a84141', arrowprops={'arrowstyle': '->', 'color': '#a84141'})
    ax.set(xlim=(0, 10), ylim=(-.15, 2.6))
    ax.axis('off')
    ax = axes[1]
    labels = {'env_pool': 'Env 池 · 8 GiB', 'env_pool_headroom': 'Env 池 · 9 GiB', 'rlinf_pool': 'RLinf 工具池'}
    for i, (name, label) in enumerate(labels.items()):
        value = report['summary'][name]['total_s']
        ax.barh(i, value, color=colors[i], height=.6)
        ax.text(value + 1.5, i, f'{value:.2f} s', va='center', fontsize=12)
    ax.set_yticks(range(3), labels.values(), fontproperties=font, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, max(r['total_s'] for r in report['summary'].values()) * 1.22)
    ax.set_xlabel('含准备和清理的总时间；每组两次平均', fontproperties=font, fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('两个槽位能否同时开工，取决于实际准入容量', fontproperties=font, fontsize=16)
    fig.text(.025, .015,
             '实测：同一张 H20、每组 8 条轨迹 / 16 条 GPU 命令。保留预约、遥测与归还检查。',
             fontproperties=font, fontsize=10)
    fig.subplots_adjust(left=.23, right=.98, top=.9, bottom=.14, hspace=.35)
    for suffix in ('png', 'svg'):
        fig.savefig(root / f'capacity-explanation.{suffix}')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    draw(args.root, analyze(args.root))
