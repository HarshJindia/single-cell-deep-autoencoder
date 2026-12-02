"""Train and evaluate a donor-split deep autoencoder on synthetic count data."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from autoencoder import DenseAutoencoder


def simulate(seed=42,donors=12,cells_per_donor=120,features=48):
    """Arbitrary synthetic features, classes and donor effects; no biological data."""
    rng=np.random.default_rng(seed)
    donor=np.repeat(np.arange(donors),cells_per_donor)
    group=rng.integers(0,4,len(donor))
    class_centers=rng.normal(0,.7,(4,5)); latent=class_centers[group]+rng.normal(0,.6,(len(donor),5))
    w=rng.normal(0,.5,(5,features)); donor_offsets=rng.normal(0,.17,(donors,features))
    log_rate=.9+.7*np.tanh(latent@w)+.25*np.sin(latent@(w*.8))+donor_offsets[donor]
    counts=rng.poisson(np.exp(log_rate)*rng.lognormal(0,.2,(len(donor),1)))
    return counts,group,donor


def donor_split(donors,seed=42):
    ids=np.unique(donors)
    if len(ids)<6:raise ValueError('At least six donors are required')
    rng=np.random.default_rng(seed);ids=rng.permutation(ids)
    n_hold=max(1,len(ids)//5);tr=ids[:len(ids)-2*n_hold];va=ids[len(ids)-2*n_hold:-n_hold];te=ids[-n_hold:]
    return tuple(np.isin(donors,x) for x in (tr,va,te))


def log_normalize(x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or (x<0).any() or not np.isfinite(x).all():raise ValueError('Expected finite nonnegative counts')
    totals=x.sum(axis=1,keepdims=True)
    if (totals==0).any():raise ValueError('Zero-library cells must be handled before normalization')
    return np.log1p(1e4*x/totals)


def run(out,seed=42):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    raw,y,donor=simulate(seed);tr,va,te=donor_split(donor,seed)
    x=log_normalize(raw);scaler=StandardScaler().fit(x[tr]);xt,xv,xe=(scaler.transform(x[i]) for i in (tr,va,te))
    model=DenseAutoencoder(x.shape[1],hidden=32,latent=8,seed=seed)
    hist=pd.DataFrame(model.fit(xt,xv));hist.to_csv(out/'training_history.csv',index=False)
    pca=PCA(n_components=8,random_state=seed).fit(xt)
    ae_train,ae_test=model.encode(xt),model.encode(xe);p_train,p_test=pca.transform(xt),pca.transform(xe)
    rows=[]
    for name,latent_tr,latent_te,recon in [('Deep autoencoder',ae_train,ae_test,model.reconstruct(xe)),('PCA',p_train,p_test,pca.inverse_transform(p_test))]:
        probe=LogisticRegression(max_iter=1000,random_state=seed).fit(latent_tr,y[tr]);pred=probe.predict(latent_te)
        rows.append({'model':name,'latent_dimensions':latent_te.shape[1],'test_reconstruction_mse':np.mean((xe-recon)**2),'test_reconstruction_mae':np.mean(np.abs(xe-recon)),'heldout_donor_probe_balanced_accuracy':balanced_accuracy_score(y[te],pred)})
    metrics=pd.DataFrame(rows);metrics.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame([{'split':name,'n_cells':int(mask.sum()),'n_donors':len(np.unique(donor[mask]))} for name,mask in [('train',tr),('validation',va),('test',te)]]).to_csv(out/'split_summary.csv',index=False)
    proj=PCA(n_components=2).fit(ae_train).transform(ae_test)
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained');fig.suptitle('Donor-aware single-cell representation learning | synthetic demonstration',fontsize=14,fontweight='bold')
    axes[0].plot(hist.epoch,hist.train_mse,label='Training');axes[0].plot(hist.epoch,hist.validation_mse,label='Validation');axes[0].axvline(model.best_epoch,ls='--',color='gray',lw=.8);axes[0].set(title='Reconstruction learning',xlabel='Epoch',ylabel='MSE');axes[0].legend(frameon=False)
    for g in np.unique(y[te]):
        ix=y[te]==g;axes[1].scatter(proj[ix,0],proj[ix,1],s=10,alpha=.65,label=f'Class {g}')
    axes[1].set(title='Held-out latent embedding',xlabel='Latent PC1',ylabel='Latent PC2');axes[1].legend(fontsize=7,frameon=False)
    axes[2].bar(metrics.model,metrics.test_reconstruction_mse,color=['#236b8e','#c47850']);axes[2].set(title='Held-out reconstruction',ylabel='MSE (lower is better)');axes[2].tick_params(axis='x',rotation=15)
    plt.rcParams['svg.fonttype']='none';plt.rcParams['svg.hashsalt']='autoencoder';fig.savefig(out/'overview.svg',metadata={'Date':None});plt.close(fig)
    return metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',default='results');args=parser.parse_args();print(run(args.out).to_string(index=False))
