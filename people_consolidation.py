"""Constrained average-link consolidation of anonymous face groups.

This is a review aid, never identity assignment. The initial import remains
conservative. Repeated consolidation does not change any confirmed group.
"""
from collections import defaultdict, Counter
import heapq
import numpy as np
from people import VERSION
from provenance import source_matches

MAX_FACES = 5000
PROFILES = {"moderate": (.55, .35), "balanced": (.50, .30), "broad": (.42, .22)}

def consolidate(cat, profile="balanced", *, apply=False, similarity=None):
    if profile not in PROFILES:
        raise ValueError("Unknown consolidation profile")
    threshold,floor=PROFILES[profile]
    if similarity is not None:
        if type(similarity) not in (int,float) or not .40 <= similarity <= .85:
            raise ValueError("Similarity must be between 0.40 and 0.85")
        threshold=float(similarity)
        floor=round(threshold-.20,4)
        profile=f"custom:{threshold:.2f}"
    with cat.db:
        # Keep the proposal and application on one consistent database revision.
        cat.db.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
        before=[(gid,n) for gid,n in cat.db.execute("SELECT group_id,COUNT(*) FROM faces GROUP BY group_id")]
        raw=cat.db.execute("""SELECT f.id,f.group_id,f.photo_id,f.feature,p.path,p.source_fingerprint,p.version,
            f.confirmed_name,g.label FROM faces f JOIN photos p ON p.id=f.photo_id JOIN groups g ON g.id=f.group_id
            ORDER BY f.id""")
        # This bounded exact algorithm is deliberately not a 100k-photo ANN engine.
        rows=raw.fetchmany(MAX_FACES+1)
        if len(rows)>MAX_FACES:
            raise ValueError(f"Exact consolidation is limited to {MAX_FACES:,} face observations; use folder-scoped or indexed clustering for a larger archive.")
        invalid=set()
        paths={}
        for fid,gid,pid,blob,path,fp,version,label,group_label in rows:
            if pid not in paths:paths[pid]=source_matches(path,fp)
            if label is not None or group_label is not None or version!=VERSION or not paths[pid]:
                invalid.add(gid)
            elif not isinstance(blob,bytes) or len(blob)!=512:
                invalid.add(gid)
            else:
                v=np.frombuffer(blob,np.float32);norm=np.linalg.norm(v)
                if not np.isfinite(norm) or norm<1e-8:invalid.add(gid)
        usable=[r for r in rows if r[1] not in invalid]
        groups=defaultdict(list)
        for i,r in enumerate(usable):groups[r[1]].append(i)
        groups=dict(groups)
        photos={g:{usable[i][2] for i in v} for g,v in groups.items()}
        for g in list(groups):
            if len(photos[g])!=len(groups[g]):
                del groups[g];del photos[g];invalid.add(g)
        merged=0
        if groups:
            mat=np.stack([np.frombuffer(r[3],np.float32) for r in usable])
            # Excluded malformed groups were removed before constructing the matrix.
            mat/=np.linalg.norm(mat,axis=1,keepdims=True)
            sim=mat@mat.T
            gids=list(groups)
            means=np.stack([mat[v].mean(0) for v in groups.values()])
            average=means@means.T
            a,b=np.where(np.triu(average>=threshold,1))
            revisions={g:0 for g in groups}
            heap=[(-float(average[i,j]),gids[i],gids[j],0,0) for i,j in zip(a,b)]
            heapq.heapify(heap)
            while heap:
                neg,i,j,vi,vj=heapq.heappop(heap)
                if i not in groups or j not in groups or revisions[i]!=vi or revisions[j]!=vj or photos[i]&photos[j]:continue
                cross=sim[np.ix_(groups[i],groups[j])]
                if cross.min()<floor or cross.mean()<threshold:continue
                groups[i]+=groups.pop(j);photos[i]|=photos.pop(j)
                revisions[i]+=1;del revisions[j];merged+=1
                mean=mat[groups[i]].mean(0)
                for k,v in groups.items():
                    if k==i or photos[k]&photos[i]:continue
                    score=float(mean@mat[v].mean(0))
                    if score>=threshold:
                        lo,hi=sorted((i,k))
                        heapq.heappush(heap,(-score,lo,hi,revisions[lo],revisions[hi]))
        moved=[]
        for gid,idxs in groups.items():
            for i in idxs:
                fid,old,*_=usable[i]
                if old!=gid:moved.append((fid,old,gid))
        sizes=[len(v) for v in groups.values()]+[n for gid,n in before if gid in invalid]
        summary={"profile":profile,"before_groups":len(before),"before_singletons":sum(n==1 for _,n in before),
                 "after_groups":len(sizes),"after_singletons":sizes.count(1),
                 "merged_groups":merged,"moved_faces":len(moved),"protected_groups":len(invalid),
                 "largest_groups":sorted(sizes,reverse=True)[:12],
                 "visible_at_2":sum(n>=2 for n in sizes),"visible_at_5":sum(n>=5 for n in sizes),
                 "visible_at_10":sum(n>=10 for n in sizes),"applied":apply}
        if apply and moved:
            # Recheck source identity before modifying the anonymous suggestions.
            touched={r[2]:(r[4],r[5]) for r in usable if r[1] not in invalid}
            if not all(source_matches(p,f) for p,f in touched.values()):
                raise ValueError("Source changed during consolidation; retry")
            cat.db.execute("""CREATE TABLE IF NOT EXISTS consolidation_runs(
                id INTEGER PRIMARY KEY,profile TEXT NOT NULL,created TEXT DEFAULT CURRENT_TIMESTAMP)""")
            cat.db.execute("""CREATE TABLE IF NOT EXISTS consolidation_moves(
                run_id INTEGER NOT NULL REFERENCES consolidation_runs(id),
                face_id INTEGER NOT NULL,old_group INTEGER NOT NULL,new_group INTEGER NOT NULL,
                PRIMARY KEY(run_id,face_id))""")
            run=cat.db.execute("INSERT INTO consolidation_runs(profile) VALUES(?)",(profile,)).lastrowid
            cat.db.executemany("INSERT INTO consolidation_moves VALUES(?,?,?,?)",[(run,*m) for m in moved])
            changed=cat.db.executemany("UPDATE faces SET group_id=? WHERE id=? AND group_id=? AND confirmed_name IS NULL",
                [(new,fid,old) for fid,old,new in moved])
            if changed.rowcount!=len(moved):raise ValueError("Group membership changed; retry")
            summary["run_id"]=run
    if apply:cat.reload()
    return summary
