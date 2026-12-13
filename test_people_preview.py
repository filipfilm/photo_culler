import numpy as np
from people_archive import PeopleArchive
from people_preview import preview_groups
from test_people_archive import add,V

def test_preview_changes_both_directions_without_writes(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,a=add(c,tmp_path,"a.jpg",[V[0]])
    q,b=add(c,tmp_path,"b.jpg",[.60*V[0]+.8*V[1]])
    r,z=add(c,tmp_path,"c.jpg",[V[2]])
    c.confirm(z,"Example")
    before=c.db.execute("SELECT id,group_id,confirmed_name FROM faces ORDER BY id").fetchall()
    assert preview_groups(c,.45)==[a+b]
    assert preview_groups(c,.80)==[a,b]
    assert preview_groups(c,.45)==[a+b]
    assert c.db.execute("SELECT id,group_id,confirmed_name FROM faces ORDER BY id").fetchall()==before
    c.db.close()

def test_preview_never_merges_cooccurring_faces(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,ids=add(c,tmp_path,"a.jpg",[V[0],V[0]])
    q,b=add(c,tmp_path,"b.jpg",[V[0]])
    groups=preview_groups(c,.4)
    assert sorted(map(len,groups))==[1,2]
    assert all(not set(ids).issubset(g) for g in groups)
    c.db.close()
