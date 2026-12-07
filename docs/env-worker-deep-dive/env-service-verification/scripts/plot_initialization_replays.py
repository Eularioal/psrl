"""Draw the historical startup replay scope and the observed sleep failure boundary."""

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

OUT = Path(__file__).resolve().parents[2] / 'experiments'
plt.rcParams.update({'font.family': 'Droid Sans Fallback', 'font.size': 12, 'svg.fonttype': 'none'})
fig,ax=plt.subplots(figsize=(8,5.8));fig.subplots_adjust(left=.27,right=.94,top=.78,bottom=.29)
labels=['视觉20组·90GiB','视觉20组·16GiB','原视觉10组','视觉40组·5＋1','视觉每卡8份','AIME普通','AIME高显存']
values=[181.53,137.46,101.85,70.54,64.59,44.58,34.96]
ax.barh(range(len(values)),values,color=['#be6661','#298a9b','#298a9b','#5473b8','#5473b8','#aa8740','#aa8740'])
for i,v in enumerate(values):ax.text(v+2,i,f'+{v:.1f}s',va='center',fontsize=12)
ax.set(yticks=range(len(values)),yticklabels=labels,xlim=(0,210),xlabel='历史完整方案比 Command 静态多用的初始化秒数');ax.invert_yaxis();ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.15)
fig.suptitle('重放旧慢例：保持配置，再换成当前代码',fontsize=17)
fig.text(.035,.86,'先前的差距用于选案例，不能当成本次优化净收益。',fontsize=12)
fig.text(.035,.14,'90GiB：两步三策略真实训练。其他六种配置：三策略初始化专项。\n16GiB：单列容量对照，禁止冒充90GiB原案例。高显存历史一档为1步配置，\n本次实际0步；三种旧配置替换缺失的预检镜像，并记录偏差。',fontsize=11,va='top')
for ext in ('png','svg'):fig.savefig(OUT/f'initialization-replay-plan.{ext}',dpi=100)
plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5.8));ax.set(xlim=(0,800),ylim=(580,0));ax.axis('off');fig.subplots_adjust(0,0,1,1)
ax.text(25,32,'CUDA 错误出现在哪里，哪些原因还未证实？',fontsize=17)
ax.text(25,69,'真实故障：停止推理并排空请求后，vLLM 开始把权重搬到主存。',fontsize=12)
ax.add_patch(Rectangle((30,108),235,158,facecolor='#dceafa',edgecolor='#486582'));ax.text(48,135,'GPU：策略权重',fontsize=13)
for i in range(4):ax.add_patch(Rectangle((48+49*i,155),39,58,facecolor='#5473b8'));ax.text(67+49*i,185,str(i+1),ha='center',color='white')
ax.text(48,242,'NIXL 已登记这些内存区域',fontsize=12)
ax.add_patch(Rectangle((454,108),308,158,facecolor='#e1f0e9',edgecolor='#47745d'));ax.text(470,135,'CPU 主存：准备权重备份',fontsize=13)
ax.add_patch(Rectangle((474,155),105,58,facecolor='#49a68b'));ax.text(526,184,'锁页缓冲区',ha='center',color='white',fontsize=12)
ax.add_patch(Rectangle((598,155),139,58,facecolor='#fae0dc',edgecolor='#b34d45'));ax.text(667,178,'分配时报错',ha='center',color='#a13932',fontsize=12);ax.text(667,199,'invalid argument',ha='center',fontsize=10)
ax.text(470,242,'这种主存分配仍要调用 CUDA',fontsize=12)
ax.add_patch(FancyArrowPatch((268,183),(449,183),arrowstyle='-|>',mutation_scale=15,color='#486582',linewidth=2));ax.text(357,164,'复制到 CPU 后腾卡',ha='center',fontsize=11)
ax.text(25,306,'事后核验：基础分配能力正常',fontsize=13,color='#24745e');ax.text(25,336,'事后主存充足，锁页限额无限制，小型锁页分配通过。\n这些证据还不能排除引擎内部状态或更早的异步 CUDA 错误。',fontsize=12,linespacing=1.5,va='top')
ax.text(25,402,'生命周期顺序对照：两种顺序都通过小型 GPU 探针',fontsize=13,color='#996b20')
ax.text(25,435,'现有：NIXL 保持登记 → 休眠释放显存 → 撤销登记',fontsize=12)
ax.text(25,465,'对照：先撤销 NIXL 登记 → 休眠 → 唤醒并校验恢复的数据',fontsize=12)
ax.text(25,522,'实测64／256MiB，各两轮，张量恢复正确、物理释放通过。\n未复现原错误；未覆盖完整引擎与在途传输，生产顺序未改。',fontsize=11,va='top')
for ext in ('png','svg'):fig.savefig(OUT/f'initialization-sleep-failure.{ext}',dpi=100)
plt.close(fig)
