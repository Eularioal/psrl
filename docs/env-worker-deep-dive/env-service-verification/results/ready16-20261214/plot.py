from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
b=Path(__file__).resolve().parent
out=b.parents[3]/'_static/img'
data=json.loads((b/'ready-table.json').read_text())
img=Image.new('RGB',(1600,1160),'#f5f8fc')
d=ImageDraw.Draw(img)
def txt(x,y,t,s=16,c='#173551',anchor='lm'):
 f=ImageFont.truetype('/usr/share/fonts/google-droid/DroidSansFallback.ttf',s*2)
 d.text((x*2,y*2),t,font=f,anchor=anchor,fill=c)
def box(x,y,w,h,c):
 d.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
txt(20,27,'Env 的十步优势主要从哪里来？',23)
txt(20,56,'八张 H20，16 个容器上限，每组 320 条轨迹、640 条 GPU 命令，单次全程秒数',16)
colors=['#8baecc','#16857e','#db843c','#afbbd2']
for j,(x,l) in enumerate(zip([20,176,435,598],['首个工具请求前','首个请求至首步训练完成','后九步训练','最后回调至清理'])):
 box(x,77,16,15,colors[j]);txt(x+23,85,l,15)
for j,(name,label) in enumerate([('Mix10','混合四任务'),('Lang10','语言双任务')]):
 y0=120+j*209
 box(13,y0-14,768,28,'#e0eaf2')
 txt(23,y0,label,17)
 txt(180,y0,'首步工具阶段',15)
 txt(375,y0,'后九步',15)
 txt(680,y0,'总时间（秒）',15)
 for i,(k,label) in enumerate(zip(['rlinf_author','dynarl_author','command_static','same_command_static','env_full'],['RLinf','DynaRL','Command','Command 同池','Env 同池'])):
  y=y0+34+i*32
  txt(18,y,label,16)
  x=151
  row=data[name][k]
  for idx,key in enumerate(['entry','first','rest','tail']):
   w=row[key]*.665
   box(x,y-11,w,22,colors[idx])
   if idx in (1,2):
    txt(x+w/2,y,f"{row[key]:.0f}",15,'#ffffff' if idx==1 else '#202934','mm')
   x+=w
  txt(747,y,f"{row['total']:.2f}",16,'#193548','rm')
txt(19,535,'同池表示请求可以使用最先准备好的容器。两场景中，Command 换池各节省 87 和 65 秒。',15)
txt(19,560,'换池后，Env 比 Command 分别快 14 和 41 秒。差值含选卡、余量共享与运行波动。',15)
img.resize((800,580),Image.Resampling.LANCZOS).save(out/'science-author-pool-audit.png')
img=Image.new('RGB',(1600,1060),'#f5f8fc')
d=ImageDraw.Draw(img)
roles=json.loads((b/'roles.json').read_text())
txt(20,29,'等一次独立卡归还，命令最后去了哪里？',23)
txt(20,61,'每行 640 条 GPU 命令，柱内为条数，右侧是十步全程耗时。每种配置单次运行。',16)
for x,c,l in [(22,'#477ab1','独立环境卡 4～7'),(249,'#137760','推理卡 1、2 共享'),(514,'#d67625','训练卡 0 借出')]:
 box(x,83,17,15,c);txt(x+23,91,l,15)
for j,(name,label) in enumerate([('Mix10','四任务混合'),('Lang10','语言双任务')]):
 y0=126+159*j
 box(15,y0-14,770,28,'#e0eaf2');txt(22,y0,label,17);txt(680,y0,'全程（秒）',15)
 for i,(k,title) in enumerate([('env_full','直接共享'),('grace','等待时发借卡信号'),('split','等归还后再发信号')]):
  y=y0+37+40*i;txt(19,y,title,15)
  r=roles[name+'-'+('ready-env_full' if k=='env_full' else k)]
  s=sum(v for l,v in r['extra'].items() if l.endswith('resident'))
  tr=r['extra'].get('0-tool',0)
  assert s+tr==data[name][k]['other']
  x=178
  for v,c in zip((640-s-tr,tr,s),('#477ab1','#d67625','#137760')):
   w=.746*v
   if not v:continue
   box(x,y-13,w,26,c)
   txt(x+w/2 if w>28 else x+w+15,y,str(v),15,'white' if w>28 else '#137760','mm')
   x+=w
  txt(753,y,'%.2f'%data[name][k]['total'],16,'#173551','rm')
txt(22,450,'独立卡都满时，中间行一边等归还、一边允许借训练卡，两项任务都实际借了 8 次。',15)
txt(22,478,'下行先等一次预计归还间隔，仍然拥堵再请求额外资源。两项任务都没有借训练卡。',15)
txt(22,506,'相对直接共享，推理卡命令各少 93 和 95 条，全程一快一慢。',16,'#137760')
img.resize((800,530),Image.Resampling.LANCZOS).save(out/'science-resident-wait-audit.png')

replay=json.loads((b/'replay.json').read_text())
img=Image.new('RGB',(1600,920),'#f5f8fc')
d=ImageDraw.Draw(img)
txt(20,28,'独立卡排队越多，越值得让环境用推理卡吗？',22)
txt(20,62,'十步实测 · 每组 640 条 GPU 命令 · 右侧为完整 Env 相对自研 Command 的全程变化',15)
txt(20,105,'对照条件',16)
txt(183,105,'四卡都有命令且仍有人等待的时间占比',15)
txt(560,105,'全程用时减少',16)
for idx,(key,title,base,total) in enumerate([
 ('mixed_placement','混合 · 选卡也对齐',605.81,620.51),
 ('mixed_pool','混合 · 同池',607.84,593.69),
 ('language_pool','语言 · 同池',678.07,637.17),
 ('language_placement','语言 · 选卡也对齐',795.28,636.18)]):
 y=150+idx*56
 frac=replay[key]['all_busy_wait_fraction']
 txt(18,y,title,16)
 box(185,y-12,272,24,'#dce4ed')
 box(185,y-12,272*frac,24,'#427ca7')
 txt(466,y,'%.1f%%'%(100*frac),16)
 diff=100*(1-total/base)
 box(575,y-16,1,32,'#657886')
 box(575+min(diff,0)*7,y-10,7*abs(diff),20,'#b95d28' if diff<0 else '#128371')
 txt(781,y,('%.1f%%'%diff if diff>=0 else '慢 %.1f%%'%abs(diff)),15,anchor='rm')
txt(18,356,'左侧按 Command 的工具窗口计时，多个等待只算一次。四卡有工作时仍可能放得下新命令。',15)
txt(18,392,'两组同池实验还改变选卡顺序。选卡也对齐的两组使用不同任务与压力条件。',15)
txt(18,428,'各组仅测一次。柱长说明四个已观测场景，压力对收益的单独作用仍需固定任务后验证。',15)
img.resize((800,460),Image.Resampling.LANCZOS).save(out/'science-queue-feedback.png')
