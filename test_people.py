from provenance import source_fingerprint
import numpy as np
from people import Catalogue, unit

def face(v):
    return dict(feature=unit(v),box=[.1,.1,.2,.2],score=.99,thumb=b"test",eye_detail=12.)

def test_groups_are_suggestions_and_names_explicit(tmp_path):
    c=Catalogue(tmp_path/"p.db")
    a=np.eye(128,dtype=np.float32)[0];b=np.eye(128,dtype=np.float32)[1]
    p=tmp_path/"a.jpg";p.touch();assert c.add_photo(p,[face(a),face(a)],fingerprint=source_fingerprint(p))
    assert c.summary()==dict(photos=1,faces=2,groups=2,confirmed_faces=0)
    q=tmp_path/"b.jpg";q.touch();assert c.add_photo(q,[face(b)],fingerprint=source_fingerprint(q))
    assert c.already_scanned(q)
    r=tmp_path/"c.jpg";r.touch();c.add_photo(r,[face(b)],fingerprint=source_fingerprint(r))
    gid=[g[0] for g in c.groups() if g[2]==2][0]
    rows=c.faces(gid);c.name_faces([rows[0][0]],"Test name")
    assert c.summary()["confirmed_faces"]==1
    assert [f[2] for f in c.faces(gid)].count(None)==1
    s=tmp_path/"d.jpg";s.touch();c.add_photo(s,[face(b)],fingerprint=source_fingerprint(s))
    assert c.summary()["confirmed_faces"]==1
    new=c.split([rows[1][0]])
    assert new!=gid
    c.clear_names([rows[0][0]])
    assert c.summary()["confirmed_faces"]==0
