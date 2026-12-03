import argparse, json, zipfile, urllib.request, time, hashlib, shutil
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from tqdm.auto import tqdm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
from threadpoolctl import threadpool_limits

class Spectral(BaseEstimator, TransformerMixin):
    def __init__(self, rank=12, mode='contrast', seed=42):
        self.rank=rank; self.mode=mode; self.seed=seed
    def fit(self,X,y=None):
        n,p=X.shape; k=min(self.rank,n-1,p-1); Q=np.empty((p,0))
        if self.mode in ('contrast','centroid'):
            mu=np.asarray(X.mean(axis=0)).ravel()
            M=np.stack([np.asarray(X[y==c].mean(axis=0)).ravel()-mu for c in np.unique(y)],axis=1)
            U,s,_=np.linalg.svd(M,full_matrices=False)
            q=min(len(np.unique(y))-1,int(np.sum(s>max(M.shape)*np.finfo(float).eps*s[0])))
            Q=U[:,:q]
            if q>k: raise ValueError('Rank must exceed contrast dimension')
        if self.mode=='centroid':
            self.basis_=Q if Q.shape[1] else np.zeros((p,1)); return self
        d=k-Q.shape[1]
        if d:
            def proj(A): return A-Q@(Q.T@A)
            G=proj(np.random.default_rng(self.seed).normal(size=(p,min(p,d+8))))
            H=X@G
            for _ in range(3):
                H=np.linalg.qr(H,mode='reduced')[0]
                G=np.linalg.qr(proj(X.T@H),mode='reduced')[0]; H=X@G
            H=np.linalg.qr(H,mode='reduced')[0]
            _,s,Vt=np.linalg.svd(proj(X.T@H).T,full_matrices=False)
            W=proj(Vt[:min(d,int(np.sum(s>max(n,p)*np.finfo(float).eps*s[0])))].T)
            W=np.linalg.qr(W,mode='reduced')[0] if W.shape[1] else W
            Q=np.column_stack([Q,W])
        self.basis_=Q; return self
    def transform(self,X): return X@self.basis_

def synthetic(seed,signal,n=600):
    rng=np.random.default_rng(seed); y=np.tile(np.arange(3),n//3); rng.shuffle(y); docs=[]
    for c in y:
        topic=rng.integers(12); tokens=[]
        for _ in range(60):
            u=rng.random()
            if u<signal: tokens.append(f'class{c}word{rng.integers(8)}')
            elif u<signal+.65: tokens.append(f'topic{topic}word{rng.integers(20)}')
            else: tokens.append(f'noise{rng.integers(250)}')
        docs.append(' '.join(tokens))
    return np.array(docs),y

def models(seed,rf):
    yield 'Majority',DummyClassifier(strategy='most_frequent'),{}
    specs=[('Sparse SVM',None,False),('LSA SVM','lsa',False),('Contrast SVM','contrast',False),('Centroid SVM','centroid',False)]
    if rf: specs += [('LSA RF','lsa',True),('Contrast RF','contrast',True)]
    for name,mode,isrf in specs:
        steps=[('tfidf',TfidfVectorizer(sublinear_tf=True,min_df=2,max_features=20000))]; grid={}
        if mode:
            steps.append(('spectral',Spectral(mode=mode,seed=seed)))
            if mode!='centroid': grid['spectral__rank']=[8,16,32]
        steps.append(('clf',RandomForestClassifier(n_estimators=80,random_state=seed,n_jobs=1) if isrf else LinearSVC(dual='auto',random_state=seed)))
        grid.update({'clf__min_samples_leaf':[1,4]} if isrf else {'clf__C':[.1,1,10]})
        yield name,Pipeline(steps),grid

def evaluate(docs,y,group,seed,rows,preds,rf):
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
    cv=StratifiedKFold(3,shuffle=True,random_state=seed)
    for name,model,grid in tqdm(list(models(seed,rf)),desc=f'{group} seed={seed}',leave=False):
        start=time.perf_counter(); search=GridSearchCV(model,grid,scoring='f1_macro',cv=cv,n_jobs=1,error_score='raise'); search.fit(docs[tr],y[tr]); pred=search.predict(docs[te]); elapsed=time.perf_counter()-start
        rows.append(dict(dataset=group,seed=seed,model=name,accuracy=accuracy_score(y[te],pred),macro_f1=f1_score(y[te],pred,average='macro'),kappa=cohen_kappa_score(y[te],pred),seconds=elapsed,params=json.dumps(search.best_params_),n_train=len(tr),n_test=len(te)))
        preds.extend(dict(dataset=group,seed=seed,model=name,index=int(i),actual=int(a),predicted=int(b)) for i,a,b in zip(te,y[te],pred))

def real_data(path):
    url='https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip'
    if not path.exists():
        with urllib.request.urlopen(url,timeout=60) as r: path.write_bytes(r.read())
    print('Dataset SHA256:',hashlib.sha256(path.read_bytes()).hexdigest())
    with zipfile.ZipFile(path) as z:
        for domain in ['amazon','imdb','yelp']:
            name=next(n for n in z.namelist() if n.endswith(domain+'_labelled.txt'))
            rows=[line.rsplit('\t',1) for line in z.read(name).decode('utf-8-sig').splitlines() if line.strip()]
            df=pd.DataFrame(rows,columns=['text','label']); df['label']=df.label.astype(int)
            df['key']=df.text.str.lower().str.split().str.join(' ')
            df=df[df.groupby('key').label.transform('nunique')==1].drop_duplicates('key')
            yield domain,df.text.to_numpy(),df.label.to_numpy()

def save(rows,preds,out):
    df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False); pd.DataFrame(preds).to_csv(out/'predictions.csv',index=False)
    summary=df.groupby(['dataset','model']).agg(mean_f1=('macro_f1','mean'),sd_f1=('macro_f1','std'),accuracy=('accuracy','mean'),kappa=('kappa','mean'),seconds=('seconds','mean'),runs=('seed','count')).reset_index(); summary.to_csv(out/'summary.csv',index=False)
    for group,g in summary.groupby('dataset'):
        fig,ax=plt.subplots(figsize=(7,3.5)); ax.barh(g.model,g.mean_f1,xerr=g.sd_f1.fillna(0),color='#376b8c',capsize=3); ax.set(xlim=(0,1),xlabel='Macro-F1 (mean ± split SD)',title=group); fig.tight_layout(); fig.savefig(out/(group+'.pdf')); plt.close(fig)
    wide=df.pivot(index=['dataset','seed'],columns='model',values='macro_f1'); wide['contrast_minus_lsa']=wide['Contrast SVM']-wide['LSA SVM']; wide.to_csv(out/'paired.csv')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--reps',type=int,default=10); ap.add_argument('--real',action='store_true'); ap.add_argument('--real-only',action='store_true'); ap.add_argument('--no-rf',action='store_true'); ap.add_argument('--out',default='results'); ap.add_argument('--archive',default='uci_sentiment.zip'); a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]; preds=[]
    if (out/'metrics.csv').exists() and (out/'predictions.csv').exists():
        rows=pd.read_csv(out/'metrics.csv').to_dict('records'); preds=pd.read_csv(out/'predictions.csv').to_dict('records')
    def run(docs,y,group,seed):
        expected=5 if a.no_rf else 7
        old=[r for r in rows if r['dataset']==group and r['seed']==seed]
        if len(old)==expected: return
        rows[:]=[r for r in rows if not(r['dataset']==group and r['seed']==seed)]; preds[:]=[r for r in preds if not(r['dataset']==group and r['seed']==seed)]
        evaluate(docs,y,group,seed,rows,preds,not a.no_rf); save(rows,preds,out)
    with threadpool_limits(limits=1):
        if not a.real_only:
            for signal in tqdm([0,.025,.075],desc='Simulation scenarios'):
                for seed in tqdm(range(a.reps),desc=f'Signal {signal}',leave=False): run(*synthetic(seed,signal),f'sim_{signal:g}',seed)
        if a.real or a.real_only:
            for group,docs,y in real_data(Path(a.archive)):
                for seed in tqdm(range(a.reps),desc=group): run(docs,y,group,seed)
    shutil.make_archive(str(out)+'_bundle','zip',out)
if __name__=='__main__': main()
