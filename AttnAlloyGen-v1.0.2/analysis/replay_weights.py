"""CPU replay of archived CombinedNet weights. No fitting or optimization."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import al_year_split as a
from sklearn.metrics import r2_score

@torch.no_grad()
def sample(net, x, z, scaler, seed):
    torch.manual_seed(seed)
    net.train()
    draws = np.stack([scaler.inverse_transform(net(x,z).numpy()).ravel() for _ in range(30)])
    net.eval()
    return draws.mean(0), draws.std(0)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--repeats',type=int,default=50)
    opt=parser.parse_args()
    if opt.repeats<2: parser.error('Use at least two repeats')
    torch.set_num_threads(1)
    out=Path('results')
    out.mkdir(exist_ok=True)
    base=a.load_and_preprocess('data/database_colab_text_new1.xlsx')
    train=base[base.year<2025].copy()
    test=base[base.year>=2025].copy()
    frames=[]; scores=[]
    for k,ordinal in enumerate(['Baseline','1st','2nd','3rd','4th']):
        name=ordinal if not k else ordinal+' Iteration'
        if k:
            new=a.load_iteration_data('data/iterations/'+ordinal+'_iteration.xlsx')
            train=pd.concat([train,new],ignore_index=True)
        full=pd.concat([train,test],ignore_index=True)
        enc=a.encode_split(train,test,full,'cpu')
        p=a.FIXED_ITER_PARAMS[name+'_cutoff2025'] if k else a.BASELINE_PARAMS[2025]
        path=Path('weights')/(ordinal+'_iteration_model.pth' if k else 'model_cutoff2025.pth')
        net=a.CombinedNet(enc['input_size'],enc['categorical_info'],p['hidden_size'],p['dropout_rate'])
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        net.eval()
        x,z,sy=enc['X_te_t'],enc['X_cat_te_t'],enc['scaler_y']
        y=enc['y_te_orig']
        pred=sy.inverse_transform(net(x,z).detach().numpy()).ravel()
        draws=np.array([sample(net,x,z,sy,opt.seed+j) for j in range(opt.repeats)])
        mu,sigma=draws[0]
        frame=pd.DataFrame(dict(model=name,year=test.year.values,doi=test[a.DOI_COL].values,observed=y,predicted=pred,
            mc_raw=mu,mc_mean=np.maximum(0,mu),sigma=sigma,repeat_mean_sigma=draws[:,1].mean(0),
            sigma_p025=np.quantile(draws[:,1],.025,axis=0),sigma_p975=np.quantile(draws[:,1],.975,axis=0)))
        frames.append(frame)
        scores.append(dict(name=name,n_train=len(train),r2=r2_score(y,pred),rmse=np.sqrt(np.mean((y-pred)**2)),mean_sigma=sigma.mean()))
    pd.concat(frames).to_csv(out/'temporal_mc.csv',index=False)
    pd.DataFrame(scores).to_csv(out/'checkpoint_scores.csv',index=False)
    print(pd.DataFrame(scores).to_string(index=False))

if __name__=='__main__':
    main()
