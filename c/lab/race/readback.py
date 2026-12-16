"""What survives compression? Read back known attributes without training."""
from words import np, project
from dictionary import definitions

def signs(codes):
    raw=codes.astype('<u8',copy=False).view('u1').reshape(-1,8)
    return np.unpackbits(raw,axis=1,bitorder='little').astype('f')*2-1

def probe(mode,seed,d):
    terms=sorted({word for definition in d.values() for word in definition})
    heads=sorted(d)
    vocab=sorted(set(heads)|set(terms))
    ix={w:i for i,w in enumerate(vocab)}
    key={w:i for i,w in enumerate(terms)}
    # Candidate symbols are the original random labels, before composition.
    base=signs(project(vocab,{},'random',seed))[[ix[w] for w in terms]]
    rows=signs(project(vocab,d,mode,seed))[[ix[w] for w in heads]]
    similarity=rows@base.T
    # Each distinct member gets one comparison against all nonmembers
    # of that definition. Omit the headword from membership queries.
    auc=[]
    positions=[]
    for i,w in enumerate(heads):
        cols={key[v] for v in d[w]}
        invalid=cols | ({key[w]} if w in key else set())
        neg=np.delete(similarity[i],list(invalid))
        for j in cols:
            if terms[j]!=w:
                pos=similarity[i,j]
                auc.append(((pos>neg).sum()+.5*(pos==neg).sum())/len(neg))
        for j,v in enumerate(d[w]):
            positions.append((i,j,key[v]))
    i,j,y=np.array(positions).T
    # Undo the rotation and rank candidates, splitting ties uniformly.
    q=rows[i[:,None],(np.arange(64)+17*j[:,None]+1)%64]
    score=q@base.T
    hits=(score[np.arange(len(i)),y]==score.max(axis=1))
    acc=hits/(score==score.max(axis=1,keepdims=True)).sum(axis=1)
    return np.mean(auc),np.mean(acc),len(auc),len(y),len(terms)

if __name__=='__main__':
    d=definitions()
    for mode in ('random','order','both','contains','shuffled'):
        runs=np.array([probe(mode,seed,d) for seed in range(20,25)])
        a,t,m,p,n=runs.mean(0)
        print('%10s membership_auc %.5f position_top1 %.5f n_member %d n_position %d alphabet %d'%(mode,a,t,m,p,n))
