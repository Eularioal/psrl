from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=Path(__file__).resolve().parents[2] / 'experiments'
plt.rcParams.update({'font.family':'Droid Sans Fallback','font.size':13})
f,ax=plt.subplots(figsize=(10,6))
for y,pressure in enumerate([0,80,84]):
 ax.barh(y,pressure,color='#6c7a89',height=.55,label='注入的常驻显存' if y==0 else None)
 ax.barh(y,95-pressure,left=pressure,color='#72c3a6',height=.55,label='剩余容量（扣驱动和安全余量前）' if y==0 else None)
 ax.text(max(pressure/2,2),y, f'{pressure} GiB',va='center',ha='center' if pressure else 'left',color='white' if pressure else 'black')
 ax.text(pressure+(95-pressure)/2,y,f'约{95-pressure} GiB',va='center',ha='center')
ax.set_yticks([0,1,2],['无注入','中压力','高压力']);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('每张独立环境 GPU 的物理显存（GiB，95 GiB示意）');ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=1,frameon=False)
f.suptitle('固定工作量，改变剩余显存，观察排队与作业总时间',fontsize=17)
f.subplots_adjust(left=.13,right=.95,top=.73,bottom=.35)
f.text(.06,.08,'三档都跑 Episode 静态、Command 静态、完整方案，各2步。\n修正矩阵每命令申报4 GiB、设备预算90 GiB、并发上限4一致。\n实际准入还扣安全余量；图中剩余容量不等于可准入数量。',fontsize=12)
for ext in ['png','svg']:f.savefig(p/f'memory-pressure-plan.{ext}',dpi=100)
