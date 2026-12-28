"""在项目根目录运行，所有曲线使用逐步或逐轮真实日志。"""
import matplotlib
matplotlib.use('Agg')
import numpy as np, pandas as pd, torch,json,sys
import matplotlib.pyplot as plt,seaborn as sns
from pathlib import Path
from HW5.model import Translator
sns.set_theme(style='whitegrid',palette='deep',font_scale=1.12)
out=Path('figures')
out.mkdir(exist_ok=True)
def end(name):
    plt.tight_layout()
    plt.savefig(out/(name+'.png'),bbox_inches='tight',dpi=165)
    plt.close()
    print(name)
def heat(data,title,file,x,y):
    plt.figure(figsize=(7.5,4.2))
    sns.heatmap(data,cmap='Blues',xticklabels=max(1,data.shape[1]//10),yticklabels=max(1,data.shape[0]//7))
    plt.xlabel(x);plt.ylabel(y);plt.title(title);end(file)
def curves(d,names,cols,labels,file):
    fig,axes=plt.subplots(1,len(cols),figsize=(10,3.8),squeeze=False)
    for ax,k,lab in zip(axes[0],cols,labels):
        for df,tag in zip(d,names):
            ax.plot(df.epoch,df[k],label=tag)
        ax.set(xlabel='Epoch',ylabel=lab)
        ax.legend(fontsize=9)
    end(file)
def mt(base):
    p=Path(base)/'HW5'
    prefix='full' if base!='.' else 'med'
    m=Translator()
    m.load_state_dict(torch.load(p/'T.pt',map_location='cpu',weights_only=True))
    u=torch.nn.functional.normalize(m.pe,dim=1)
    sim=u@u.T
    print('position similarity',sim[0,[0,1,4,16,32,64,127]])
    heat(sim.numpy(),'Sinusoidal position cosine similarity','positions','Position j','Position i')
    g=pd.read_csv(p/'T.csv')
    print(g.loc[g.before.nlargest(2).index],(g.before>1).sum(),len(g))
    fig,axes=plt.subplots(2,1,figsize=(9,5),sharex=True)
    for col in ['before','after']:axes[0].plot(g.step,g[col],label=col,linewidth=.65)
    for rank,row in enumerate(g.nlargest(2,'before').itertuples()):
        axes[0].scatter(row.step,row.before,s=100,facecolor='none',edgecolor='#C36B41',zorder=4)
        axes[0].annotate(f'step {row.step}: {row.before:.2f}',(row.step,row.before),
           xytext=(.30+.23*rank,.85-.21*rank),textcoords='axes fraction',
           arrowprops=dict(arrowstyle='->',color='#8A573B'),fontsize=10)
    axes[0].legend();axes[0].set_ylabel('Global L2 norm')
    axes[1].plot(g.step,g.lr)
    axes[1].set(xlabel='Optimizer step',ylabel='Learning rate')
    end(prefix+'grad')
    d=[pd.read_json(q) for q in ['HW5/R.epochs.json','HW5/T.epochs.json']]
    names=['GRU 80k','Transformer 80k']
    if prefix=='full':d.append(pd.read_json(p/'T.epochs.json'));names.append('Transformer 363k')
    curves(d,names,['train','valid','bleu'],['Train CE','Valid CE','Valid BLEU'],prefix+'learn')
    heat(np.array(json.load(open(p/'cross.json'))),'Validation 0 | decoder 1 | head 1',prefix+'cross','English key index','Target query index')
    scores=json.load(open(p/'T.scores.json'))
    print(scores)
    for split in ['valid','test']:
        plt.plot([1,3,5],[scores[split+str(k)][0] for k in (1,3,5)],'o-',label=split)
    plt.xticks([1,3,5]);plt.xlabel('Beam width');plt.ylabel('SacreBLEU (zh)');plt.legend()
    end(prefix+'beam')
def audio(tag):
    p=Path('HW4')
    data=json.load(open(p/'Dataset/metadata.json'))['speakers']
    lens=[r['mel_len'] for rows in data.values() for r in rows]
    print(len(data),len(lens),np.percentile(lens,[0,25,50,75,95,100]),sum(n<128 for n in lens))
    pred=pd.read_csv(p/(tag+'.pred.csv'))
    f=pred.path[0]
    x=torch.load(p/'Dataset'/f,weights_only=True)
    print(f,x.shape)
    heat(x.T.numpy(),'Validation 0 | '+pred.label[0],'mel','Frame','Mel band')
    plt.figure(figsize=(8,3.5))
    plt.hist(lens,bins=65);plt.axvline(128,color='darkorange',label='Crop = 128')
    plt.xlabel('Frames per utterance');plt.ylabel('Utterances');plt.legend();end('length')
    heat(torch.load(p/(tag+'.weights'),weights_only=True).numpy(),tag+' | validation 0 | layer 1 | head 1','att','Key frame','Query frame')
    tags=[t for t in 'ABCDEFG' if (p/(t+'.json')).exists()]
    d=[pd.read_json(p/(t+'.json')) for t in tags]
    for a,b,c in [('trainloss','valloss','CE'),('trainacc','valacc','Accuracy')]:
        curves(d,tags,[a,b],['Train '+c,'Valid '+c],c)
    scores=[df.valacc.max()*100 for df in d]
    bars=plt.bar(tags,scores)
    plt.bar_label(bars,fmt='%.2f')
    plt.ylim(0,max(scores)*1.16);plt.ylabel('Best validation accuracy (%)');end('comparison')
    ids=pred.label.unique()[:8]
    subset=pred[pred.label.isin(ids)]
    counts=pd.crosstab(subset.label,subset.prediction.where(subset.prediction.isin(ids),'other')).reindex(index=ids,columns=[*ids,'other'],fill_value=0)
    plt.figure(figsize=(9,5))
    sns.heatmap(counts,annot=True,cmap='Blues',fmt='d',cbar=False)
    plt.xticks(rotation=35);plt.yticks(rotation=0);end('confusion')
if __name__=='__main__':
    if sys.argv[1]=='audio':audio(sys.argv[2])
    else:mt(sys.argv[1])