import re, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R='/home/balls/Documents/class-assignments/cs49394/ai-music-recommender/'
BG='#FAFAFA'; INK='#1F1F1F'; GREY='#9AA0A6'; BLUE='#2E75B6'; ORANGE='#E4572E'; GREEN='#5FA052'; PINK='#D9649A'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.edgecolor':'#888','axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'figure.facecolor':BG,'axes.facecolor':BG,'hatch.linewidth':0.8})
def pm(x): m,s=x.split('±'); return float(m),float(s)
def style_labels(ax,base,axis='y'):
    labs=ax.get_yticklabels() if axis=='y' else ax.get_xticklabels()
    for t in labs:
        if t.get_text() in base: t.set_style('italic'); t.set_color('#6B6B6B')
        else: t.set_fontweight('bold')
def bar(ax,i,v,color,base,horiz=True,**kw):
    f=dict(color='#C9CCD0',hatch='///',edgecolor='#7A7F85',linewidth=0.8) if base else dict(color=color,edgecolor=color)
    return (ax.barh if horiz else ax.bar)(i,v,**f,**kw)

# 1 main
d=pd.read_csv(R+'evaluation/results/user_split_ablation_summary.csv',index_col=0)
rows=[('LSTM only','LSTM',BLUE,0),('CF + Audio + LSTM + CNN','Hybrid (CF+Audio+LSTM+CNN)',ORANGE,0),('EASE','EASE',0,1),('CF only','CF',BLUE,0),('Popularity','Popularity',0,1),('Audio only','Audio (musicnn)',0,1),('CNN only','CNN',BLUE,0),('Random','Random',0,1)]
fig,ax=plt.subplots(figsize=(6.0,4.0))
base=set()
for k,(key,lab,c,b) in enumerate(rows):
    m,s=pm(d.loc[key,'NDCG@10']); bar(ax,k,m,c,b); ax.errorbar(m,k,xerr=s,color=INK,capsize=3,lw=1.2)
    ax.text(m+s+0.003,k,f'{m:.3f}',va='center',fontsize=11,color=INK,style='italic' if b else 'normal')
    if b: base.add(lab)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows]); ax.invert_yaxis(); style_labels(ax,base)
ax.set_xlabel('NDCG@10 on unseen test users (higher is better)',fontsize=11); ax.set_ylabel('Model',fontsize=11)
ax.set_xlim(0,0.175); ax.spines[['top','right']].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE,label='Our models'),Patch(color=ORANGE,label='Hybrid'),Patch(facecolor='#C9CCD0',edgecolor='#7A7F85',hatch='///',label='Baselines')],loc='lower right',frameon=False,fontsize=10)
ax.set_title('Mean ± std over 3 seeds',fontsize=11,color='#555',loc='left')
fig.tight_layout(); fig.savefig('c_main.png',dpi=250); plt.close()

# 2a cold start
c=pd.read_csv(R+'evaluation/results/cold_start_summary.csv',index_col=0)
order=[('Random','Random',1),('CF','CF',0),('LSTM','LSTM',0),('CNN','CNN',0),('Audio (musicnn)','Audio (musicnn)',1)]
fig,ax=plt.subplots(figsize=(4.4,3.35)); base=set()
for k,(key,lab,b) in enumerate(order):
    m,s=pm(c.loc[key,'NDCG@10']); bar(ax,k,m,BLUE,b,horiz=False); ax.errorbar(k,m,yerr=s,color=INK,capsize=3,lw=1.2)
    ax.text(k,m+s+0.0015,f'{m:.3f}',ha='center',fontsize=10,style='italic' if b else 'normal'); 
    if b: base.add(lab)
ax.set_xticks(range(len(order))); ax.set_xticklabels(['Random','CF','LSTM','CNN','Audio\n(musicnn)']); 
for t,(key,lab,b) in zip(ax.get_xticklabels(),order):
    if b: t.set_style('italic'); t.set_color('#6B6B6B')
    else: t.set_fontweight('bold')
ax.set_ylabel('NDCG@10',fontsize=11); ax.set_xlabel('Model',fontsize=11); ax.set_ylim(0,0.036); ax.spines[['top','right']].set_visible(False)
ax.set_title('New songs with no listens',fontsize=12,color=INK)
fig.tight_layout(); fig.savefig('c_cold.png',dpi=250); plt.close()

# 2b history length
h=pd.read_csv(R+'evaluation/results/user_split_slice_history_length.csv',index_col=0)
ser=[('Popularity','Popularity',1,'#E0E2E5'),('EASE','EASE',1,'#B8BCC1'),('CF only','CF',0,'#7FC4F2'),('LSTM only','LSTM / Hybrid',0,BLUE),('CNN only','CNN',0,PINK)]
fig,ax=plt.subplots(figsize=(4.4,3.35)); w=0.16
for j,(key,lab,b,col) in enumerate(ser):
    x=np.arange(3)+(j-2)*w; v=h.loc[key].values
    if b: ax.bar(x,v,w,color=col,hatch='///',edgecolor='#7A7F85',linewidth=0.6,label=lab)
    else: ax.bar(x,v,w,color=col,label=lab)
ax.set_xticks(range(3)); ax.set_xticklabels(['Short','Medium','Long'])
ax.set_xlabel('User history length',fontsize=11); ax.set_ylabel('NDCG@10',fontsize=11); ax.set_ylim(0,0.19); ax.spines[['top','right']].set_visible(False)
lg=ax.legend(ncol=3,fontsize=8.5,frameon=False,loc='upper center',columnspacing=0.8,handlelength=1.2)
for t in lg.get_texts():
    if t.get_text() in ('Popularity','EASE'): t.set_style('italic'); t.set_color('#6B6B6B')
ax.set_title('By user history length',fontsize=12,color=INK)
fig.tight_layout(); fig.savefig('c_hist.png',dpi=250); plt.close()

# 3 RLHF
g=pd.read_csv(R+'rlhf/gain_vs_baseline.csv'); p=pd.read_csv(R+'rlhf/policy_gradient_results.csv')
B=0.0833
items=[]
def row(df,col,key,n=40):
    r=df[(df[col]==key)&(df.interactions==n)].iloc[0]; return r
for lab,df,col,key,color,gb in [('Pointwise\n(like / skip)',g,'condition','pointwise',BLUE,0),('Pairwise\n(A or B)',g,'condition','pairwise',BLUE,0),('Pairwise,\nactive',g,'condition','pairwise-active',BLUE,0),('REINFORCE\n(policy gradient)',p,'method','REINFORCE',ORANGE,0),('PPO\n(policy gradient)',p,'method','PPO',ORANGE,0)]:
    r=row(df,col,key); gcol='gain' if 'gain' in r else 'gain_vs_hybrid'
    gv=r[gcol]; items.append((lab,gv/B*100,r.ci_low/B*100,r.ci_high/B*100,r.p,color))
fig,ax=plt.subplots(figsize=(5.4,3.85))
for k,(lab,v,lo,hi,pv,col) in enumerate(items):
    ax.bar(k,v,color=col,width=0.62); ax.errorbar(k,v,yerr=[[v-lo],[hi-v]],color=INK,capsize=4,lw=1.2)
    ax.text(k,hi+0.2,f'{v:+.1f}%\np={pv:.3f}'.replace('p=0.000','p<0.001'),ha='center',va='bottom',fontsize=9.5)
ax.axhline(0,color='#555',lw=1); ax.set_xticks(range(len(items))); ax.set_xticklabels([i[0] for i in items],fontsize=9.5)
ax.set_ylabel('NDCG@10 gain over no-feedback hybrid (%)',fontsize=10); ax.set_xlabel('Feedback method (after 40 user answers)',fontsize=11)
ax.set_ylim(-1.8,5.6); ax.spines[['top','right']].set_visible(False)
ax.legend(handles=[Patch(color=BLUE,label='Direct re-rank'),Patch(color=ORANGE,label='Policy gradient')],frameon=False,fontsize=10,loc='upper left')
ax.set_title('Bars: mean gain; whiskers: 95% CI',fontsize=10,color='#555',loc='left')
fig.tight_layout(); fig.savefig('c_rlhf.png',dpi=250); plt.close()
for it in items: print(it)
