"""Local desktop review. No automatic identity assignments."""
import io
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk
from people import Catalogue

def run(db):
    cat=Catalogue(db)
    root=tk.Tk(); root.title("Photo Culler • People");root.geometry("1150x800")
    left=ttk.Frame(root,padding=10);left.pack(side="left",fill="y")
    right=ttk.Frame(root,padding=10);right.pack(side="right",fill="both",expand=True)
    ttk.Label(left,text="Suggested groups (not identities)").pack(anchor="w")
    groups=tk.Listbox(left,width=34,height=30,exportselection=False);groups.pack(fill="both",expand=True)
    search=tk.StringVar();ttk.Entry(left,textvariable=search).pack(fill="x")
    ttk.Label(left,text="Filter by confirmed name").pack()
    state={"groups":[],"faces":[],"page":0,"selected":set(),"images":[]}
    heading=ttk.Label(right,text="Select a group");heading.pack(anchor="w")
    grid=ttk.Frame(right);grid.pack(fill="both",expand=True)
    nav=ttk.Frame(right);nav.pack(fill="x")
    name=tk.StringVar();ttk.Entry(nav,textvariable=name,width=24).pack(side="left")
    def refresh_groups(*_):
        rows=cat.groups();q=search.get().casefold().strip()
        state["groups"]=[r for r in rows if not q or (r[1] and q in r[1].casefold())]
        groups.delete(0,"end")
        for gid,label,n,confirmed in state["groups"]:
            groups.insert("end",f"{label or 'Unknown'} #{gid}  •  {n} ({confirmed} named)")
    def render():
        for w in grid.winfo_children():w.destroy()
        state["images"]=[]
        gid = state.get("gid")
        count = cat.face_count(gid) if gid is not None else 0
        state["page"] = min(state["page"], max(0, (count - 1) // 20))
        start = state["page"] * 20
        rows = cat.faces(gid, limit=20, offset=start) if count else []
        state["faces"] = rows
        heading.config(text=f"Group {state.get('gid','—')}  |  {start+1 if rows else 0}–{start+len(rows)} of {count}  |  {len(state['selected'])} selected")
        for j,(fid,blob,label,path,score,detail) in enumerate(rows):
            frame=ttk.Frame(grid,padding=3);frame.grid(row=j//5,column=j%5,sticky="nsew")
            im=Image.open(io.BytesIO(blob));im.thumbnail((135,115));photo=ImageTk.PhotoImage(im);state["images"].append(photo)
            var=tk.BooleanVar(value=fid in state["selected"])
            def toggle(f=fid,v=var):
                if v.get():state["selected"].add(f)
                else:state["selected"].discard(f)
            ttk.Checkbutton(frame,image=photo,variable=var,command=toggle).pack()
            ttk.Label(frame,text=(label or "Unnamed"),wraplength=130).pack()
            ttk.Label(frame,text=path.rsplit("/",1)[-1],wraplength=130).pack()
        for col in range(5):grid.columnconfigure(col,weight=1)
    def choose(_=None):
        idx=groups.curselection()
        if not idx:return
        gid=state["groups"][idx[0]][0]
        state.update(gid=gid,page=0,selected=set());render()
    def page(delta):
        state["page"]=max(0,state["page"]+delta);render()
    def select_page():
        state["selected"].update(r[0] for r in state["faces"]);render()
    def apply(action):
        ids=list(state["selected"])
        if not ids:return
        try:
            if action=="name":
                if not messagebox.askyesno("Confirm names",f"Assign {name.get()} to {len(ids)} explicitly selected faces?"):return
                cat.name_faces(ids,name.get())
            elif action=="clear":cat.clear_names(ids)
            else:cat.split(ids)
            gid=state["gid"];refresh_groups();state.update(selected=set(),page=0);render()
        except Exception as e:messagebox.showerror("People",str(e))
    for label,cb in [("Name selected",lambda:apply("name")),("Clear names",lambda:apply("clear")),("Split selected",lambda:apply("split")),("Select page",select_page),("‹",lambda:page(-1)),("›",lambda:page(1))]:
        ttk.Button(nav,text=label,command=cb).pack(side="left",padx=2)
    def merge():
        if "gid" not in state:return
        target=simpledialog.askinteger("Merge group","Target group number:",parent=root)
        if target is None:return
        if messagebox.askyesno("Confirm merge","Merge suggested groups? No new names will be assigned."):
            try:
                cat.merge(state["gid"],target)
                refresh_groups();state.update(gid=target,page=0,selected=set());render()
            except Exception as e:messagebox.showerror("People",str(e))
    ttk.Button(left,text="Merge current group into…",command=merge).pack(fill="x")
    groups.bind("<<ListboxSelect>>",choose);search.trace_add("write",refresh_groups)
    ttk.Button(left,text="Refresh catalogue",command=refresh_groups).pack(fill="x")
    refresh_groups();root.mainloop()
