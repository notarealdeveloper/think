"""Sensitivity to the split seed, reusing the same files for every run."""
from run import K, LinearSVC, collect, folds, macro, np, tokenize, train_c

y,g,prefix=zip(*collect())
y,g=np.array(y),np.array(g)
x,fixed=tokenize(prefix)
X=np.unpackbits(x.astype('<u8').view(np.uint8).reshape(-1,8),axis=1,bitorder='little').astype(np.int32)
res=[]
for seed in range(42,62):
    fold=folds(y,g,seed)
    pred=np.empty_like(y)
    svm=np.empty_like(y)
    for f in range(K):
        tr,te=fold!=f,fold==f
        pred[te]=train_c(x,y,tr,te)[1]
        model=LinearSVC(random_state=42,class_weight='balanced',dual='auto',max_iter=5000)
        svm[te]=model.fit(X[tr],y[tr]).predict(X[te])
    res.append([100*macro(y,pred).mean(),100*macro(y,svm).mean(),100*np.mean(y==pred),100*np.mean(y==svm)])
r=np.array(res)
print('macro hybrid, macro SVM, micro hybrid, micro SVM')
print('min mean median max',r.min(0),r.mean(0),np.median(r,0),r.max(0),'wins',sum(r[:,0]>r[:,1]))
