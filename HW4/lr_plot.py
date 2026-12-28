import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns,pandas as pd
sns.set_theme(style='whitegrid',palette='deep',font_scale=1.05)
fig,axes=plt.subplots(1,2,figsize=(9,3.6))
for name in ['C','lowC']:
    df=pd.read_json('HW4/'+name+'.json')
    print(name,df.loc[df.valacc.idxmax()].to_dict())
    for ax,k,title in zip(axes,['valloss','valacc'],['Validation CE','Validation accuracy']):
        ax.plot(df.epoch,df[k],label=f"lr = {df.lr.iloc[0]:g}")
        ax.set(xlabel='Epoch',ylabel=title)
        ax.legend()
plt.tight_layout()
fig.savefig('figures/learning_rate_control.png',dpi=170,bbox_inches='tight')