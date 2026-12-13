import numpy as np
from people_archive import PeopleArchive
from test_people_archive import add,V
from collections import Counter

def test_consolidation_and_visibility(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,a=add(c,tmp_path,"a.jpg",[V[0]])
    q,b=add(c,tmp_path,"b.jpg",[.55*V[0]+np.sqrt(1-.55**2)*V[1]])
    r,z=add(c,tmp_path,"c.jpg",[V[2]])
    assert len(c.groups())==3
    assert c.visible_groups()==[]
    c.confirm(z,"Example")
    assert len(c.visible_groups())==1
    preview=c.consolidate()
    assert preview["after_groups"]==2
    assert len(c.groups())==3
    result=c.consolidate(apply=True)
    assert result["after_groups"]==2
    assert c.summary()["faces"]==3 and c.summary()["confirmed_faces"]==1
    assert len(c.visible_groups())==2
    assert c.db.execute("SELECT COUNT(*) FROM consolidation_moves").fetchone()[0]==1
    c.db.close()

def test_never_merge_cooccurring_or_confirmed_groups(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,ids=add(c,tmp_path,"a.jpg",[V[0],V[0]])
    q,z=add(c,tmp_path,"b.jpg",[.55*V[0]+np.sqrt(1-.55**2)*V[1]])
    c.confirm(z,"Example")
    assert c.consolidate(apply=True)["after_groups"]==3
    assert c.summary()["faces"]==3
    c.db.close()

def test_no_single_link_chaining(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    # A and C are orthogonal; B resembles both, but all three cannot merge.
    add(c,tmp_path,"a.jpg",[V[0]])
    add(c,tmp_path,"b.jpg",[.6*V[0]+.6*V[1]+np.sqrt(.28)*V[2]])
    add(c,tmp_path,"c.jpg",[V[1]])
    assert c.consolidate(apply=True)["after_groups"]==2
    assert sorted(g[2] for g in c.groups())==[1,2]
    c.db.close()


def test_custom_similarity_preview_is_read_only(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    add(c,tmp_path,"a.jpg",[V[0]])
    add(c,tmp_path,"b.jpg",[.55*V[0]+np.sqrt(1-.55**2)*V[1]])
    assert c.consolidate(similarity=.60)["after_groups"]==2
    assert c.consolidate(similarity=.50)["after_groups"]==1
    assert len(c.groups())==2
    c.db.close()
