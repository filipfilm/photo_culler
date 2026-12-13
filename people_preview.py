"""Reversible similarity-based browse groups, without touching saved memberships."""
import heapq
import numpy as np
from people import VERSION
from provenance import source_matches

MAX_FACES=5000

def preview_groups(cat, cutoff):
    """Return anonymous face-ID clusters with average-link and pair-floor checks."""
    cutoff=float(cutoff)
    if not 0. <= cutoff <= 1.:
        raise ValueError("Similarity cutoff must be between 0 and 1")
    rows=cat.db.execute("""SELECT f.id,f.photo_id,f.feature,p.path,p.source_fingerprint,p.version
        FROM faces f JOIN photos p ON p.id=f.photo_id WHERE f.confirmed_name IS NULL ORDER BY f.id""").fetchmany(MAX_FACES+1)
    if len(rows)>MAX_FACES:
        raise ValueError("Live regrouping is limited to 5,000 unnamed faces. Use saved groups for larger archives.")
    ids=[];photos=[];vectors=[];invalid=[];current={}
    for fid,pid,raw,path,fp,version in rows:
        if pid not in current:current[pid]=source_matches(path,fp)
        if version!=VERSION or not current[pid] or not isinstance(raw,bytes) or len(raw)!=512:
            invalid.append([fid]);continue
        v=np.frombuffer(raw,np.float32)
        norm=np.linalg.norm(v)
        if not np.isfinite(norm) or norm<1e-8:
            invalid.append([fid]);continue
        ids.append(fid);photos.append(pid);vectors.append(v/norm)
    n=len(ids)
    if n==0:return invalid
    mat=np.stack(vectors)
    avg=np.clip(mat@mat.T,-1.,1.)
    low=avg.copy()
    floor=cutoff-.20
    a,b=np.where(np.triu(avg>=cutoff,1))
    heap=[(-float(avg[i,j]),int(i),int(j),0,0) for i,j in zip(a,b) if photos[i]!=photos[j]]
    heapq.heapify(heap)
    members={i:[ids[i]] for i in range(n)}
    pids={i:{photos[i]} for i in range(n)}
    rev=[0]*n
    active=np.ones(n,dtype=bool)
    while heap:
        neg,i,j,vi,vj=heapq.heappop(heap)
        if not active[i] or not active[j] or rev[i]!=vi or rev[j]!=vj:continue
        if pids[i]&pids[j] or low[i,j]<floor or avg[i,j]<cutoff:continue
        ni,nj=len(members[i]),len(members[j])
        avg[i]=(avg[i]*ni+avg[j]*nj)/(ni+nj)
        avg[:,i]=avg[i]
        low[i]=np.minimum(low[i],low[j]);low[:,i]=low[i]
        members[i].extend(members.pop(j));pids[i].update(pids.pop(j))
        active[j]=False;rev[i]+=1
        for k in np.flatnonzero(active & (avg[i]>=cutoff) & (low[i]>=floor)):
            k=int(k)
            if k==i or pids[i]&pids[k]:continue
            u,v=sorted((i,k))
            heapq.heappush(heap,(-float(avg[u,v]),u,v,rev[u],rev[v]))
    groups=[sorted(v) for v in members.values()]+invalid
    return sorted(groups,key=lambda g:(-len(g),g[0]))
