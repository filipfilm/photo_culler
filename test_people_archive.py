import csv,json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from people import unit
from people_archive import PeopleArchive,PERSON_PREFIX
from provenance import source_fingerprint
from models import CullResult,ImageMetrics
from sidecars import WriteOptions,write_sidecar,read_existing_xmp

V=np.eye(128,dtype=np.float32)

def add(cat,folder,name,vectors):
    p=folder/name
    Image.new("RGB",(32,32),(20,30,40)).save(p)
    cat.add_photo(p,[dict(feature=unit(v),box=[.1,.1,.2,.2],score=.99,thumb=b"fixture",eye_detail=1.) for v in vectors],fingerprint=source_fingerprint(p))
    ids=[r[0] for r in cat.db.execute("SELECT f.id FROM faces f JOIN photos p ON p.id=f.photo_id WHERE p.path=? ORDER BY f.id",(str(p),))]
    return p,ids

def test_persistent_suggestions_require_explicit_confirmation(tmp_path):
    db=tmp_path/"people.db";c=PeopleArchive(db)
    p,a=add(c,tmp_path,"one.jpg",[V[0]])
    q,b=add(c,tmp_path,"two.jpg",[V[0]+.1*V[2]])
    r,z=add(c,tmp_path,"three.jpg",[V[1]])
    c.confirm(a,"Example One")
    c.confirm(z,"Example Two")
    assert [row[0] for row in c.suggestions("example one")]==b
    assert c.summary()["confirmed_faces"]==2
    c.reject_suggestions(b,"example one")
    assert not c.suggestions("Example One")
    c.db.close();c=PeopleArchive(db)
    assert not c.suggestions("Example One")
    c.confirm(b,"EXAMPLE ONE")
    assert c.identities()==[["Example One",2,2],["Example Two",1,1]]
    assert c.summary()["confirmed_faces"]==3
    c.db.close()

def test_competing_people_same_photo_and_stale_sources(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,a=add(c,tmp_path,"one.jpg",[V[0]])
    q,b=add(c,tmp_path,"two.jpg",[V[1]])
    c.confirm(a,"A");c.confirm(b,"B")
    r,ids=add(c,tmp_path,"ambiguous.jpg",[V[0]+V[1]])
    s,dup=add(c,tmp_path,"same.jpg",[V[0],V[0]])
    t,match=add(c,tmp_path,"match.jpg",[V[0]])
    assert [row[0] for row in c.suggestions("A")]==match
    with pytest.raises(ValueError):c.confirm(dup,"A")
    assert c.summary()["confirmed_faces"]==2
    c.confirm(dup[:1],"A")
    with pytest.raises(ValueError):c.confirm(dup[1:],"A")
    with pytest.raises(ValueError):c.confirm(a,"B")
    Image.new("RGB",(40,40),"red").save(t)
    assert not c.suggestions("A")
    with pytest.raises(ValueError,match="changed"):c.confirm(match,"A")
    c.db.close()

def test_csv_exports_only_confirmed_current_names(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,a=add(c,tmp_path,"a.jpg",[V[0],V[1]])
    q,b=add(c,tmp_path,"b.jpg",[V[0]])
    c.confirm(a[:1],"A");c.confirm(a[1:],"B")
    dest=tmp_path/"names.csv"
    assert c.export_csv(dest)=={"photos":2,"tagged":1}
    rows=list(csv.DictReader(dest.open()))
    assert json.loads(rows[0]["people_keywords_json"])==["CullerPerson:A","CullerPerson:B"]
    assert json.loads(rows[1]["people_keywords_json"])==[]
    with pytest.raises((ValueError,FileExistsError)):c.export_csv(dest)
    Image.new("RGB",(40,40),"red").save(p)
    assert [r[0] for r in c.keyword_rows()]==[q]
    c.db.close()

def test_xmp_sync_preserves_photographer_metadata_and_removes_cleared_names(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,a=add(c,tmp_path,"a.jpg",[V[0],V[1]])
    q,b=add(c,tmp_path,"b.jpg",[V[0]])
    r=CullResult(p,"Keep",.9,ImageMetrics(.9,.9,.9,.9,keywords=["My own tag"],description="Existing caption"),source_fingerprint=source_fingerprint(p))
    assert write_sidecar(r,"xmp",options=WriteOptions(rating=4))
    before=p.read_bytes()
    c.confirm(a[:1],"A");c.confirm(a[1:],"B")
    assert c.publish(tmp_path)["written"]==1
    x=p.with_suffix(".xmp")
    data=read_existing_xmp(x)
    assert set(["My own tag","CullerPerson:A","CullerPerson:B"]).issubset(data["keywords"])
    assert data["description"]=="Existing caption" and str(data["rating"])=="4"
    assert not q.with_suffix(".xmp").exists()
    assert p.read_bytes()==before
    # Regular quality updates cannot remove or invent People keywords.
    r.metrics.keywords=["New tag","CullerPerson:Invented"]
    assert write_sidecar(r,"xmp",override=True)
    data=read_existing_xmp(x)
    assert "CullerPerson:A" in data["keywords"] and "CullerPerson:Invented" not in data["keywords"]
    c.clear_names(a)
    assert c.publish(tmp_path)["written"]==1
    assert not any(t.startswith(PERSON_PREFIX) for t in read_existing_xmp(x)["keywords"])
    c.db.close()

def test_on1_people_sync_preserves_exact_other_metadata(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,a=add(c,tmp_path,"a.jpg",[V[0]])
    x=p.with_suffix(".on1")
    original={"photos":{"1":{"name":p.name,"metadata":{"Keywords":["Handmade"],"Description":"Caption","Rating":3}}}}
    x.write_text(json.dumps(original))
    c.confirm(a,"A")
    assert c.publish(tmp_path,"on1")["written"]==1
    metadata=json.loads(x.read_text())["photos"]["1"]["metadata"]
    assert metadata["Keywords"]==["Handmade","CullerPerson:A"] and metadata["Description"]=="Caption" and metadata["Rating"]==3
    c.clear_names(a)
    assert c.publish(tmp_path,"on1")["written"]==1
    after=json.loads(x.read_text())["photos"]["1"]["metadata"]
    assert {k:v for k,v in after.items() if k not in ("MetadataDate","MetadataDateOffset")}==original["photos"]["1"]["metadata"]
    c.db.close()


def test_naming_queue_hides_confirmed_faces_and_syncs_metadata(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,a=add(c,tmp_path,"a.jpg",[V[0]])
    q,b=add(c,tmp_path,"b.jpg",[V[0]])
    gid=c.groups()[0][0]
    assert len(c.available_groups())==1
    assert c.available_count(gid)==2
    assert c.confirm(a,"Example",queue_metadata=True)==1
    assert [r[0] for r in c.available_faces(gid)]==b
    assert len(c.available_groups())==1
    assert c.pending_count()==1
    c.db.close();c=PeopleArchive(tmp_path/"p.db")
    assert c.sync_pending()=={"written":1,"failed":0,"remaining":0}
    assert read_existing_xmp(p.with_suffix(".xmp"))["keywords"]==["CullerPerson:Example"]
    c.confirm(b,"Example",queue_metadata=True)
    assert c.available_groups(1)==[] and c.available_count(gid)==0
    assert c.sync_pending()["written"]==1
    assert len(c.identity_rows("Example"))==2
    c.clear_and_queue(a)
    assert c.available_count(gid)==1
    assert c.sync_pending()["remaining"]==0
    assert read_existing_xmp(p.with_suffix(".xmp"))["keywords"]==[]
    c.db.close()


def test_pending_metadata_safe_failure_and_retry(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,a=add(c,tmp_path,"a.jpg",[V[0]])
    # An existing ambiguous same-stem file must never be overwritten.
    sibling=tmp_path/"a.nef";sibling.write_bytes(b"fixture")
    c.confirm(a,"Example",queue_metadata=True)
    assert c.sync_pending()=={"written":0,"failed":1,"remaining":1}
    assert c.available_groups(1)==[]
    assert not p.with_suffix(".xmp").exists()
    sibling.rename(tmp_path/"different.nef")
    assert c.sync_pending()["remaining"]==0
    assert "CullerPerson:Example" in read_existing_xmp(p.with_suffix(".xmp"))["keywords"]
    c.db.close()


def test_automatic_existing_on1_and_xmp_sync(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,a=add(c,tmp_path,"a.jpg",[V[0]])
    x=p.with_suffix(".on1")
    x.write_text(json.dumps({"photos":{"1":{"name":p.name,"metadata":{"Keywords":["Handmade"],"Rating":3}}}}))
    c.confirm(a,"Example",queue_metadata=True)
    assert c.pending_count()==2
    assert c.sync_pending()=={"written":2,"failed":0,"remaining":0}
    assert json.loads(x.read_text())["photos"]["1"]["metadata"]["Keywords"]==["Handmade","CullerPerson:Example"]
    assert read_existing_xmp(p.with_suffix(".xmp"))["keywords"]==["CullerPerson:Example"]
    c.db.close()


def test_select_all_ids_excludes_named_and_other_groups(tmp_path):
    c=PeopleArchive(tmp_path/"p.db")
    p,a=add(c,tmp_path,"a.jpg",[V[0]])
    q,b=add(c,tmp_path,"b.jpg",[V[0]])
    r,z=add(c,tmp_path,"c.jpg",[V[1]])
    gid=c.groups()[0][0]
    assert c.available_ids(gid)==a+b
    c.confirm(a,"Example")
    assert c.available_ids(gid)==b
    assert c.identity_ids("example")==a
    assert c.identity_ids("unknown")==[]
    c.db.close()


def test_people_sync_preserves_existing_rdf_sequence(tmp_path):
    from xml.dom import minidom
    from sidecars import RDF, DC, XMP, read_existing_xmp
    c=PeopleArchive(tmp_path/"p.db")
    p,ids=add(c,tmp_path,"sequence.jpg",[V[0]])
    sidecar=p.with_suffix(".xmp")
    sidecar.write_text(f"""<x:xmpmeta xmlns:x="adobe:ns:meta/">
    <rdf:RDF xmlns:rdf="{RDF}">
      <rdf:Description rdf:about="" xmlns:dc="{DC}" xmlns:xmp="{XMP}" xmp:Rating="4">
        <dc:subject><rdf:Seq><rdf:li>Vancouver</rdf:li><rdf:li>flowers</rdf:li></rdf:Seq></dc:subject>
        <dc:description><rdf:Alt><rdf:li xml:lang="x-default">Original caption</rdf:li></rdf:Alt></dc:description>
      </rdf:Description>
    </rdf:RDF></x:xmpmeta>""")
    c.confirm(ids,"Example",queue_metadata=True)
    assert c.sync_pending()=={"written":1,"failed":0,"remaining":0}
    assert read_existing_xmp(sidecar)["keywords"]==["Vancouver","flowers","CullerPerson:Example"]
    doc=minidom.parse(str(sidecar))
    assert len(doc.getElementsByTagNameNS(RDF,"Seq"))==1
    assert not doc.getElementsByTagNameNS(RDF,"Bag")
    assert doc.getElementsByTagNameNS(RDF,"Description")[0].getAttributeNS(XMP,"Rating")=="4"
    assert read_existing_xmp(sidecar)["description"]=="Original caption"
    c.clear_and_queue(ids)
    assert c.sync_pending()["remaining"]==0
    assert read_existing_xmp(sidecar)["keywords"]==["Vancouver","flowers"]
    c.db.close()


def test_people_sync_still_rejects_mixed_sequence_and_bag(tmp_path):
    from sidecars import RDF, DC
    c=PeopleArchive(tmp_path/"p.db")
    p,ids=add(c,tmp_path,"mixed.jpg",[V[0]])
    sidecar=p.with_suffix(".xmp")
    original=f"""<rdf:RDF xmlns:rdf="{RDF}" xmlns:dc="{DC}">
      <rdf:Description rdf:about=""><dc:subject>
      <rdf:Bag><rdf:li>original</rdf:li></rdf:Bag>
      <rdf:Seq><rdf:li>second</rdf:li></rdf:Seq>
      </dc:subject></rdf:Description></rdf:RDF>"""
    sidecar.write_text(original)
    c.confirm(ids,"Example",queue_metadata=True)
    assert c.sync_pending()=={"written":0,"failed":1,"remaining":1}
    assert sidecar.read_text()==original
    c.db.close()
