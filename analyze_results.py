"""Recreate tables/plots and evaluate saved checkpoints under held-out perturbations."""
from run_experiments import ROOT, SEEDS, FRACTIONS, split_data, forward, augment
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

NAMES = {
    "random_frozen":"Random frozen",
    "ssl_noise":"SSL: noise",
    "ssl_shift_noise":"SSL: shift + noise",
    "ssl_shift_noise_mask":"SSL: shift + noise + mask",
    "supervised_noise":"Supervised: noise",
    "supervised_shift_noise_mask":"Supervised: shift + noise + mask",
}
COLORS = ["#8592a3","#2474b5","#138a80","#d79927","#253955","#a05c8d"]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.labelcolor":"#26354a","text.color":"#26354a","axes.grid":True,
                     "grid.alpha":.19,"figure.facecolor":"white","savefig.bbox":"tight"})
FIG = ROOT/"figures"
RES = ROOT/"results"

def parameters(file,prefix):
    return {k[len(prefix):]:file[k] for k in file.files if k.startswith(prefix)}

def predict(name,seed,fraction,x):
    path=ROOT/"checkpoints"
    p=int(fraction*100)
    if name.startswith("supervised"):
        with np.load(path/f"{name}_{seed}_{p}.npz") as model:
            h=forward(x,parameters(model,"encoder_"),2)[0]
            return forward(h,parameters(model,"head_"),1)[0].argmax(axis=1)
    with np.load(path/f"{name}_probe_{seed}_{p}.npz") as probe:
        if name=="random_frozen":
            enc=parameters(probe,"encoder_")
        else:
            with np.load(path/f"{name}_{seed}.npz") as model:
                enc=parameters(model,"encoder_")
        h=forward(x,enc,2)[0]
        return probe["classes"][(h@probe["coef"].T+probe["intercept"]).argmax(axis=1)]

def main():
    data=pd.read_csv(RES/"metrics.csv")
    preds=pd.read_csv(RES/"predictions.csv")
    hist=pd.read_csv(RES/"ssl_history.csv")
    summary=data.groupby(["method","labeled_fraction"]).agg(
        n_labels=("n_labels","first"),test_mean=("test_accuracy","mean"),test_sd=("test_accuracy","std"),
        validation_mean=("validation_accuracy","mean"),macro_f1=("test_macro_f1","mean"),
        avg_fit_seconds=("fit_seconds","mean")).reset_index()
    summary.to_csv(RES/"summary.csv",index=False)
    x,y,tr,va,te=split_data()
    robust=[]
    for seed in SEEDS:
        copies={"clean":x[te]}
        for p in ("noise","shift_noise","shift_noise_mask"):
            copies[p]=augment(x[te],p,np.random.default_rng(seed+500))
        for name in NAMES:
            for f in FRACTIONS:
                for condition, images in copies.items():
                    p=predict(name,seed,f,images)
                    if condition=="clean":
                        ref=preds[(preds.seed==seed)&(preds.method==name)&(preds.labeled_fraction==f)]
                        assert np.array_equal(p,ref.predicted.to_numpy()), (name,seed,f)
                    robust.append((seed,name,f,condition,np.mean(p==y[te])))
    robust=pd.DataFrame(robust,columns=["seed","method","labeled_fraction","test_condition","accuracy"])
    robust.to_csv(RES/"robustness.csv",index=False)
    # Figure 1: labeled data sweep, uncertainty from the three seeds.
    fig,ax=plt.subplots(figsize=(8,4.2))
    for i,(name,label) in enumerate(NAMES.items()):
        s=summary[summary.method==name].sort_values("labeled_fraction")
        ax.errorbar(100*s.labeled_fraction,100*s.test_mean,yerr=100*s.test_sd,marker="o",
                    capsize=3,lw=1.8,color=COLORS[i],label=label)
    ax.set(xlabel="Labeled training images (%)",ylabel="Clean test accuracy (%)",xticks=[10,25,50,100],ylim=(77,100))
    ax.legend(loc="lower right",fontsize=8,ncol=2,frameon=False)
    fig.tight_layout();fig.savefig(FIG/"label_budget.png",dpi=220);plt.close(fig)
    # Figure 2: SSL loss.
    fig,ax=plt.subplots(figsize=(8,3.2))
    for i,name in enumerate(("noise","shift_noise","shift_noise_mask"),1):
        s=hist[hist.policy==name].groupby("epoch").loss.agg(["mean","std"])
        ax.plot(s.index,s["mean"],lw=2,label=NAMES["ssl_"+name],color=COLORS[i])
        ax.fill_between(s.index,s["mean"]-s["std"],s["mean"]+s["std"],alpha=.13,color=COLORS[i])
    ax.set(xlabel="Pretraining epoch",ylabel="NT-Xent loss");ax.legend(frameon=False,fontsize=9)
    fig.tight_layout();fig.savefig(FIG/"loss.png",dpi=220);plt.close(fig)
    # Figure 3: perturbation robustness using 25% labels.
    fig,ax=plt.subplots(figsize=(8,3.8))
    conditions=["clean","noise","shift_noise","shift_noise_mask"]
    condlabels=["Clean","Noise","Shift + noise","Shift + noise + mask"]
    names=["supervised_noise","supervised_shift_noise_mask","ssl_noise","ssl_shift_noise","ssl_shift_noise_mask"]
    vals=robust[robust.labeled_fraction==.25].groupby(["method","test_condition"]).accuracy.agg(["mean","std"])
    for i,name in enumerate(names):
        m=[100*vals.loc[(name,c),"mean"] for c in conditions];std=[100*vals.loc[(name,c),"std"] for c in conditions]
        ax.bar(np.arange(4)+(i-2)*.15,m,width=.14,yerr=std,capsize=2,label=NAMES[name],color=COLORS[list(NAMES).index(name)])
    ax.set_xticks(range(4),condlabels);ax.set(ylabel="Test accuracy (%)",ylim=(0,105))
    ax.legend(fontsize=7.5,ncol=3,frameon=False,loc="lower center",bbox_to_anchor=(.5,1.02))
    fig.tight_layout();fig.savefig(FIG/"robustness.png",dpi=220);plt.close(fig)
    # Figure 4: errors for the predetermined 25% seed 11 comparison.
    f=.25; seed=11
    a=predict("ssl_shift_noise_mask",seed,f,x[te]);b=predict("supervised_noise",seed,f,x[te])
    cm=confusion_matrix(y[te],a,labels=np.arange(10))
    pd.DataFrame(cm,index=np.arange(10),columns=np.arange(10)).to_csv(RES/"confusion_seed11_ssl_mask_25.csv")
    fig,ax=plt.subplots(figsize=(4.5,3.7))
    im=ax.imshow(cm,cmap="Blues");ax.grid(False)
    for i in range(10):
        for j in range(10):
            if cm[i,j]: ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=8,color="white" if cm[i,j]>20 else "#21354b")
    ax.set(xticks=range(10),yticks=range(10),xlabel="Predicted digit",ylabel="True digit")
    fig.colorbar(im,ax=ax,shrink=.85);fig.tight_layout();fig.savefig(FIG/"confusion.png",dpi=220);plt.close(fig)
    a_only=np.flatnonzero((a!=y[te])&(b==y[te]))[:4]
    b_only=np.flatnonzero((b!=y[te])&(a==y[te]))[:4]
    fail=np.concatenate([a_only,b_only])
    fig,axs=plt.subplots(2,4,figsize=(8,4))
    for ax in axs.flat:ax.axis("off")
    for row,indices in enumerate((a_only,b_only)):
        for col,i in enumerate(indices):
            ax=axs[row,col];ax.imshow(x[te[i]].reshape(8,8),cmap="gray",vmin=0,vmax=1)
            ax.set_title(f"True {y[te[i]]} | SSL {a[i]} | Sup {b[i]}",fontsize=9)
    fig.tight_layout();fig.savefig(FIG/"errors.png",dpi=220);plt.close(fig)
    pd.DataFrame({"sample_index":te[fail],"true":y[te[fail]],"ssl":a[fail],"supervised":b[fail]}).to_csv(RES/"error_examples.csv",index=False)
    # Sample views using a fixed training digit; all transforms shown on same original.
    sample=x[tr[0]:tr[0]+1]
    fig,axs=plt.subplots(1,4,figsize=(7,2))
    for ax,policy,label in zip(axs,("clean","noise","shift_noise","shift_noise_mask"),condlabels):
        arr=sample if policy=="clean" else augment(sample,policy,np.random.default_rng(42))
        ax.imshow(arr.reshape(8,8),cmap="gray",vmin=0,vmax=1);ax.set_title(label,fontsize=8);ax.axis("off")
    fig.tight_layout();fig.savefig(FIG/"views.png",dpi=220);plt.close(fig)
    print("Verified all 72 saved checkpoint predictions against original test predictions.")
    print("Generated robustness results, summary tables and 6 figures.")
if __name__=="__main__":main()
