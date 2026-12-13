"""Private desktop manager for explicitly confirmed identities and suggestions."""
import io
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
from PIL import Image, ImageTk
from people_archive import PeopleArchive
from people import scan

PAGE=250


def run(db):
    cat=PeopleArchive(db)
    root=tk.Tk(); root.title("Photo Culler • People Archive"); root.geometry("1220x850")
    left=ttk.Frame(root,padding=10);left.pack(side="left",fill="y")
    right=ttk.Frame(root,padding=10);right.pack(side="right",fill="both",expand=True)
    stats=ttk.Label(left,text="",wraplength=275);stats.pack(anchor="w",pady=(0,8))
    mode=tk.StringVar(value="groups")
    ttk.Label(left,text="Browse catalogue").pack(anchor="w")
    selector=ttk.Frame(left);selector.pack(fill="x")
    list_frame=ttk.Frame(left);list_frame.pack(fill="both",expand=True)
    listing=tk.Listbox(list_frame,width=35,height=10,exportselection=False)
    list_scroll=ttk.Scrollbar(list_frame,orient="vertical",command=listing.yview)
    listing.configure(yscrollcommand=list_scroll.set)
    list_scroll.pack(side="right",fill="y");listing.pack(side="left",fill="both",expand=True)
    search=tk.StringVar();ttk.Entry(left,textvariable=search).pack(fill="x")
    ttk.Label(left,text="Filter groups or people").pack(anchor="w")
    minimum=tk.IntVar(value=2)
    similarity=tk.DoubleVar(value=.62)
    filters=ttk.LabelFrame(left,text="Browse & match filters",padding=5)
    filters.pack(fill="x",pady=4)
    occurrence_row=ttk.Frame(filters);occurrence_row.pack(fill="x")
    ttk.Label(occurrence_row,text="Minimum appearances").pack(side="left")
    minimum_text=tk.StringVar(value=str(minimum.get()))
    minimum_entry=ttk.Entry(occurrence_row,textvariable=minimum_text,width=7)
    minimum_apply=ttk.Button(occurrence_row,text="Apply",width=5)
    minimum_apply.pack(side="right")
    minimum_entry.pack(side="right",padx=3)
    ttk.Label(filters,text="Type a number and press Return or Apply.",wraplength=245).pack(anchor="w")
    minimum_slider=tk.Scale(filters,variable=minimum,from_=1,to=50,resolution=1,
                            orient="horizontal",showvalue=True,length=245)
    minimum_slider.pack(fill="x")
    ttk.Label(filters,text="Similarity cutoff (not a probability)").pack(anchor="w")
    similarity_slider=tk.Scale(filters,variable=similarity,from_=0.,to=1.,resolution=.01,
                               orient="horizontal",showvalue=True,length=245)
    similarity_slider.pack(fill="x")
    ttk.Label(filters,text="Lower = broader groups; higher = stricter. Preview only.",wraplength=245).pack(anchor="w")
    heading=ttk.Label(right,text="Select a suggested group",wraplength=850);heading.pack(anchor="w")
    ttk.Label(right,text="Select only faces you have personally verified. Similarity scores are not probabilities.",
              wraplength=850).pack(anchor="w",pady=(4,6))
    # Put controls at the bottom first, so the grid cannot push them offscreen.
    viewport=ttk.Frame(right)
    canvas=tk.Canvas(viewport,highlightthickness=0,yscrollincrement=20)
    scroll=ttk.Scrollbar(viewport,orient="vertical",command=canvas.yview)
    canvas.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right",fill="y");canvas.pack(side="left",fill="both",expand=True)
    grid=ttk.Frame(canvas)
    window=canvas.create_window(0,0,window=grid,anchor="nw")
    grid.bind("<Configure>",lambda _:canvas.configure(scrollregion=canvas.bbox("all")))
    def resize_grid(event):
        if event.width>1 and int(float(canvas.itemcget(window,"width")))!=event.width:
            canvas.itemconfigure(window,width=event.width)
    canvas.bind("<Configure>",resize_grid)

    def wheel(event):
        # Tk on macOS reports small deltas, including trackpad gestures.
        delta=getattr(event,"delta",0)
        if getattr(event,"num",0)==4:units=-3
        elif getattr(event,"num",0)==5:units=3
        elif delta:units=-(1 if delta>0 else -1)*max(1,min(6,abs(delta)//40))
        else:return
        canvas.yview_scroll(units,"units")
        return "break"

    def bind_grid_wheel(widget):
        for sequence in ("<MouseWheel>","<Button-4>","<Button-5>"):
            widget.bind(sequence,wheel)
        for child in widget.winfo_children():bind_grid_wheel(child)
    bind_grid_wheel(canvas)
    nav=ttk.Frame(right);nav.pack(side="bottom",fill="x")
    name=tk.StringVar()
    ttk.Label(nav,text="Person:").pack(side="left")
    combo=ttk.Combobox(nav,textvariable=name,width=24);combo.pack(side="left",padx=4)
    state={"items":[],"faces":[],"page":0,"selected":set(),"images":[],"target":None,
           "suggestions":[],"busy":False,"preview":None,"preview_cutoff":None}
    buttons=[]
    messages=queue.Queue()
    status=ttk.Label(right,text="Ready",wraplength=850);status.pack(side="bottom",fill="x",pady=6)

    def set_busy(value):
        # Keep callbacks suppressed while Tk reconfigures scale widgets.
        state["busy"]=True
        for button in buttons:button.configure(state="disabled" if value else "normal")
        listing.configure(state="disabled" if value else "normal")
        combo.configure(state="disabled" if value else "normal")
        minimum_slider.configure(state="disabled" if value else "normal")
        minimum_entry.configure(state="disabled" if value else "normal")
        minimum_apply.configure(state="disabled" if value else "normal")
        similarity_slider.configure(state="disabled" if value else "normal")
        state["busy"]=value

    def refresh(*_,reset=False):
        if state["busy"]:return
        summary=cat.summary()
        identities=cat.identities()
        stats.config(text=f"{summary['photos']:,} photos • {summary['faces']:,} faces\n"
                          f"{len(identities):,} people • {summary['confirmed_faces']:,} confirmed faces\n{cat.pending_count()} metadata writes pending")
        combo["values"]=[x[0] for x in identities]
        q=search.get().casefold().strip()
        if mode.get()=="groups":
            if state["preview"] is not None:
                clusters=state["preview"]
                items=[(key,f"Preview {key} • {len(ids)} unnamed")
                       for key,ids in clusters.items() if len(ids)>=minimum.get()]
                hidden=len(clusters)-len(items)
                stats.config(text=stats.cget("text")+f"\n{len(items):,} preview groups • {hidden:,} hidden")
            else:
                visible=cat.available_groups(int(minimum.get()))
                hidden=len(cat.available_groups(1))-len(visible)
                stats.config(text=stats.cget("text")+f"\n{len(visible):,} groups shown • {hidden:,} hidden")
                items=[(gid,f"Group #{gid} • {n-confirmed} unnamed / {n}")
                       for gid,label,n,confirmed in visible]
        else:
            items=[(label,f"{label} • {faces} faces / {photos} photos") for label,faces,photos in identities]
        new_items=[row for row in items if not q or q in row[1].casefold()]
        if new_items!=state["items"]:
            state["items"]=new_items
            listing.delete(0,"end")
            for _,label in new_items:listing.insert("end",label)
        if reset:
            listing.selection_clear(0,"end")
            state.update(target=None,page=0,selected=set(),suggestions=[]);render()
        elif mode.get()=="groups":
            target=state["target"]
            selected_index=next((i for i,(key,_) in enumerate(new_items) if key==target),None)
            if selected_index is not None and listing.curselection()!=(selected_index,):
                listing.selection_clear(0,"end")
                listing.selection_set(selected_index)

    def visible_rows():
        target=state["target"];start=PAGE*state["page"]
        if target is None:return [],0
        if mode.get()=="groups":
            if state["preview"] is not None:
                ids=state["preview"].get(target,[])
                count=len(ids)
                state["page"]=min(state["page"],max(0,(count-1)//PAGE));start=PAGE*state["page"]
                page_ids=ids[start:start+PAGE]
                if not page_ids:return [],count
                marks=",".join("?" for _ in page_ids)
                rows=cat.db.execute(f"""SELECT f.id,f.thumb,f.confirmed_name,p.path,f.score,f.eye_detail
                    FROM faces f JOIN photos p ON p.id=f.photo_id
                    WHERE f.confirmed_name IS NULL AND f.id IN ({marks}) ORDER BY f.id""",page_ids).fetchall()
                return rows,count
            count=cat.available_count(target)
            state["page"]=min(state["page"],max(0,(count-1)//PAGE));start=PAGE*state["page"]
            return cat.available_faces(target,limit=PAGE,offset=start),count
        if mode.get()=="people":
            count=next((x[1] for x in cat.identities() if x[0]==target),0)
            state["page"]=min(state["page"],max(0,(count-1)//PAGE));start=PAGE*state["page"]
            return cat.identity_rows(target,limit=PAGE,offset=start),count
        count=len(state["suggestions"])
        state["page"]=min(state["page"],max(0,(count-1)//PAGE));start=PAGE*state["page"]
        return state["suggestions"][start:start+PAGE],count

    def render(*, preserve_scroll=False):
        position=canvas.yview()[0] if preserve_scroll else 0.0
        for widget in grid.winfo_children():widget.destroy()
        state["images"]=[]
        rows,count=visible_rows();state["faces"]=rows;start=PAGE*state["page"]
        kind={"groups":"Suggested group","people":"Confirmed person","suggestions":"Suggested matches"}[mode.get()]
        heading.config(text=f"{kind}: {state['target'] or '—'}  |  {start+1 if rows else 0}–{start+len(rows)} of {count}  |  {len(state['selected'])} selected")
        for j,row in enumerate(rows):
            fid,blob,label,path,score,detail=row[:6]
            frame=ttk.Frame(grid,padding=4);frame.grid(row=j//5,column=j%5,sticky="nsew")
            try:
                with Image.open(io.BytesIO(blob)) as opened:
                    im=opened.copy();im.thumbnail((150,122));photo=ImageTk.PhotoImage(im)
                state["images"].append(photo)
            except Exception:
                photo=None
            var=tk.BooleanVar(value=fid in state["selected"])
            def toggle(f=fid,v=var):
                if v.get():state["selected"].add(f)
                else:state["selected"].discard(f)
                heading.config(text=f"{kind}: {state['target']}  |  {start+1}–{start+len(rows)} of {count}  |  {len(state['selected'])} selected")
            ttk.Checkbutton(frame,image=photo,text="" if photo else "Preview unavailable",variable=var,command=toggle).pack()
            info=label or "Unnamed"
            if len(row)>6:info=f"Suggested • {row[6]:.3f} similarity"
            ttk.Label(frame,text=info,wraplength=150).pack()
            ttk.Label(frame,text=path.rsplit("/",1)[-1],wraplength=150).pack()
            bind_grid_wheel(frame)
        for col in range(5):grid.columnconfigure(col,weight=1)
        canvas.update_idletasks()
        canvas.configure(scrollregion=canvas.bbox("all"))
        canvas.yview_moveto(position)

    def choose(_=None):
        idx=listing.curselection()
        if not idx or state["busy"] or idx[0]>=len(state["items"]):return
        target=state["items"][idx[0]][0]
        if target==state["target"]:return
        if mode.get()=="suggestions":
            name.set(target);suggest(target);return
        state.update(target=target,page=0,selected=set());render()
        if mode.get()=="people":name.set(target)

    def change_mode():
        cancel_similarity_timer()
        refresh(reset=True)

    def page(delta):
        state["page"]=max(0,state["page"]+delta);render()

    def select_page():
        if state["busy"]:return
        state["selected"].update(r[0] for r in state["faces"]);render(preserve_scroll=True)

    def select_all():
        if state["busy"] or state["target"] is None:return
        if mode.get()=="groups":
            ids=(state["preview"].get(state["target"],[]) if state["preview"] is not None
                 else cat.available_ids(state["target"]))
        elif mode.get()=="people":
            ids=cat.identity_ids(state["target"])
        else:
            ids=[r[0] for r in state["suggestions"]]
        state["selected"]=set(ids)
        render(preserve_scroll=True)

    def clear_selection():
        if state["busy"]:return
        state["selected"].clear();render(preserve_scroll=True)

    def work(label,fn,done):
        if state["busy"]:return
        set_busy(True);status.config(text=label)
        def worker():
            try:messages.put((done,fn(),None))
            except Exception as exc:messages.put((done,None,str(exc)))
        threading.Thread(target=worker,daemon=True).start()

    def poll():
        try:
            while True:
                done,result,error=messages.get_nowait();set_busy(False)
                if error:status.config(text="Operation failed");messagebox.showerror("People Archive",error,parent=root)
                else:done(result)
        except queue.Empty:pass
        root.after(100,poll)

    def suggest(target=None):
        target=(target or name.get()).strip()
        if not target:
            messagebox.showinfo("People Archive","Confirm a few examples of a person first.",parent=root);return
        mode.set("suggestions");state.update(target=target,page=0,selected=set(),suggestions=[]);refresh();render()
        cutoff=float(similarity.get())
        def find():
            worker=PeopleArchive(db)
            try:return worker.suggestions(target,limit=200,threshold=cutoff)
            finally:worker.db.close()
        def done(rows):
            state["suggestions"]=rows;render();status.config(text=f"{len(rows)} proposed matches at {cutoff:.2f} (maximum 200). Confirm or reject, then search again.")
        work("Searching confirmed examples locally…",find,done)

    def sync_queue():
        def sync():
            worker=PeopleArchive(db)
            try:return worker.sync_pending()
            finally:worker.db.close()
        def done(r):
            refresh()
            status.config(text=f"Metadata: {r['written']} synchronized; {r['remaining']} pending.")
            if r["remaining"]:
                messagebox.showwarning("Metadata pending","Some sidecars could not safely be updated. Names are saved in the catalogue. Use Retry metadata writes after resolving the file or sidecar issue.",parent=root)
        work("Writing confirmed People keywords…",sync,done)

    def apply(action):
        ids=list(state["selected"])
        if not ids:return
        target=state["target"]
        try:
            if action=="name":
                label=target if mode.get()=="suggestions" else name.get()
                if not messagebox.askyesno("Confirm identities",f"Assign {label} to {len(ids)} selected faces and synchronize their photo metadata?",parent=root):return
                cat.confirm(ids,label,queue_metadata=True)
            elif action=="clear":
                if not messagebox.askyesno("Clear names",f"Clear {len(ids)} selected names and synchronize their photo metadata?",parent=root):return
                cat.clear_and_queue(ids)
            elif action=="reject":
                if mode.get()!="suggestions":return
                cat.reject_suggestions(ids,target)
            elif action=="split":
                if mode.get()!="groups":return
                if state["preview"] is not None:
                    messagebox.showinfo("Preview groups","Return to saved groups to split a group.",parent=root);return
                target=cat.split(ids)
            if state["preview"] is not None and action=="name":
                # Named faces leave the temporary queue immediately.
                removed=set(ids)
                state["preview"]={k:[i for i in faces if i not in removed] for k,faces in state["preview"].items()}
                state["preview"]={k:v for k,v in state["preview"].items() if v}
            if action=="clear":state["preview"]=None
            state.update(selected=set(),page=0,target=target)
            refresh()
            if action in ("name","clear"):
                state["suggestions"]=[r for r in state["suggestions"] if r[0] not in ids]
                if mode.get()=="groups":
                    remaining=(len(state["preview"].get(target,[])) if state["preview"] is not None else cat.available_count(target))
                    if not remaining:state["target"]=None
                render();sync_queue()
            elif mode.get()=="suggestions":suggest(target)
            else:
                render();status.config(text="Catalogue updated. No photographs changed.")
        except Exception as exc:messagebox.showerror("People Archive",str(exc),parent=root)

    def merge():
        if mode.get()!="groups" or state["target"] is None:return
        if state["preview"] is not None:
            messagebox.showinfo("Preview groups","Return to saved groups to merge groups.",parent=root);return
        target=simpledialog.askinteger("Merge group","Target group number:",parent=root)
        if target is None:return
        if messagebox.askyesno("Confirm merge","Merge suggested groups? No new names will be assigned.",parent=root):
            try:
                cat.merge(state["target"],target);state.update(target=target,page=0,selected=set());refresh();render()
            except Exception as exc:messagebox.showerror("People Archive",str(exc),parent=root)

    def regroup():
        cutoff=float(similarity.get())
        def combine(apply):
            worker=PeopleArchive(db)
            try:return worker.consolidate(apply=apply,similarity=cutoff)
            finally:worker.db.close()
        def preview(r):
            if messagebox.askyesno("Confirm consolidation",
                f"Similarity {cutoff:.2f}: {r['before_groups']} → {r['after_groups']} groups. Apply these anonymous group merges? This merges existing groups; it does not split them. No names assigned.",parent=root):
                work("Applying approved consolidation…",lambda:combine(True),
                     lambda x:(saved_groups(),status.config(text=f"Groups: {x['before_groups']} → {x['after_groups']}")))
            else:status.config(text="Preview only. No changes.")
        work("Previewing anonymous group consolidation…",lambda:combine(False),preview)

    def scan_folder():
        folder=filedialog.askdirectory(title="Add a folder of photos to the persistent catalogue",parent=root)
        if not folder:return
        def done(rc):
            state["preview"]=None
            refresh(reset=True);status.config(text="Scan complete" if not rc else "Scan finished with errors; see terminal output")
        work("Scanning faces locally. Existing current observations are reused…",lambda:scan(folder,db),done)

    def saved_groups():
        cancel_similarity_timer()
        state["preview"]=None
        state["preview_cutoff"]=None
        mode.set("groups")
        refresh(reset=True)
        status.config(text="Showing saved groups.")

    def preview_similarity():
        if state["busy"]:return
        cutoff=round(float(similarity.get()),2)
        if state["preview"] is not None and state["preview_cutoff"]==cutoff:return
        target=state["target"]
        if target is None:
            previous_ids=set()
        elif state["preview"] is not None:
            previous_ids=set(state["preview"].get(target,()))
        else:
            previous_ids=set(cat.available_ids(target))
        def calculate():
            from people_preview import preview_groups
            worker=PeopleArchive(db)
            try:return preview_groups(worker,cutoff)
            finally:worker.db.close()
        def done(groups):
            state["preview"]={i+1:g for i,g in enumerate(groups)}
            state["preview_cutoff"]=cutoff
            mode.set("groups")
            # Pick the visible group with greatest overlap with the old group.
            # Do not silently carry checked faces into a new group.
            state.update(target=None,page=0,selected=set(),suggestions=[])
            refresh()
            visible=[key for key,_ in state["items"]]
            if visible:
                best=max(visible,key=lambda k:len(previous_ids.intersection(state["preview"][k])))
                state["target"]=best
                idx=visible.index(best)
                listing.selection_clear(0,"end")
                listing.selection_set(idx);listing.activate(idx);listing.see(idx)
            render()
            status.config(text=f"Similarity {cutoff:.2f}: {len(groups)} temporary groups. Saved groups and confirmed names unchanged.")
        work("Updating similarity preview…",calculate,done)

    def export():
        path=filedialog.asksaveasfilename(title="Export confirmed People keywords",defaultextension=".csv",
                                          initialfile="people-keywords.csv",parent=root)
        if not path:return
        def save():
            worker=PeopleArchive(db)
            try:return worker.export_csv(path)
            finally:worker.db.close()
        work("Exporting confirmed names…",save,lambda result:status.config(text=f"Exported {result['photos']} photos; {result['tagged']} tagged. {path}"))

    def publish(style):
        folder=filedialog.askdirectory(title=f"Synchronize confirmed People keywords in {style.upper()} sidecars",parent=root)
        if not folder:return
        if not messagebox.askyesno("Publish confirmed keywords",
            f"Synchronize only reserved CullerPerson: keywords in {style.upper()} sidecars below:\n{folder}\n\n"
            "Other metadata and original photos are preserved. Previously published names that were cleared will be removed. Continue?",parent=root):return
        def sync():
            worker=PeopleArchive(db)
            try:return worker.publish(folder,style)
            finally:worker.db.close()
        work("Synchronizing confirmed names only…",sync,lambda r:status.config(text=f"Published {r['written']}; failed/skipped ownership {r['failed']}; empty {r['skipped_empty']}"))

    def button(parent,label,cb,side=None):
        b=ttk.Button(parent,text=label,command=cb);buttons.append(b)
        if side:b.pack(side=side,padx=2)
        else:b.pack(fill="x",pady=2)

    for value,label in [("groups","Unnamed"),("people","People"),("suggestions","Matches")]:
        b=ttk.Radiobutton(selector,text=label,value=value,variable=mode,command=change_mode)
        b.pack(side="left");buttons.append(b)
    for label,cb in [("Name selected",lambda:apply("name")),("Find matches",suggest),("Reject matches",lambda:apply("reject")),
                     ("Clear names",lambda:apply("clear"))]:
        button(nav,label,cb,"left")
    nav2=ttk.Frame(right);nav2.pack(side="bottom",fill="x",pady=4)
    for label,cb in [("Select all",select_all),("Select page",select_page),("Clear selection",clear_selection),("Split selected",lambda:apply("split")),
                     ("‹ Previous",lambda:page(-1)),("Next ›",lambda:page(1))]:
        button(nav2,label,cb,"left")
    for label,cb in [("Scan another folder…",scan_folder),("Consolidate similar groups…",regroup),("Merge group…",merge),("Saved groups / Refresh",saved_groups),
                     ("Retry metadata writes",sync_queue),("Export People CSV…",export),("Sync XMP keywords…",lambda:publish("xmp")),("Sync ON1 keywords…",lambda:publish("on1"))]:
        button(left,label,cb)
    viewport.pack(fill="both",expand=True)
    listing.bind("<<ListboxSelect>>",choose);search.trace_add("write",refresh)
    last_minimum=minimum.get()
    def occurrence_changed(*_):
        nonlocal last_minimum
        value=minimum.get()
        if value==last_minimum:return
        last_minimum=value
        minimum_text.set(str(value))
        if not state["busy"] and mode.get()=="groups":
            refresh()
            visible=[key for key,_ in state["items"]]
            if state["target"] not in visible:
                state.update(target=visible[0] if visible else None,page=0,selected=set())
                listing.selection_clear(0,"end")
                if visible:listing.selection_set(0)
                render()
    minimum.trace_add("write",occurrence_changed)
    def commit_minimum(event=None):
        if state["busy"]:return
        value=minimum_text.get().strip()
        if not value.isascii() or not value.isdecimal() or len(value)>9 or int(value)<1:
            minimum_text.set(str(minimum.get()))
            status.config(text="Minimum appearances must be a positive whole number.")
            return
        n=int(value)
        # Keep the slider useful for small values, but allow typed values above 50.
        minimum_slider.configure(to=max(50,n))
        if n!=minimum.get():
            minimum.set(n)
        else:
            minimum_text.set(str(n))
        return "break" if event is not None and event.keysym=="Return" else None
    minimum_apply.configure(command=commit_minimum)
    minimum_entry.bind("<Return>",commit_minimum)
    minimum_entry.bind("<FocusOut>",commit_minimum)
    similarity_timer=None
    dragging_similarity=False
    last_similarity=round(float(similarity.get()),2)

    def cancel_similarity_timer():
        nonlocal similarity_timer
        if similarity_timer is not None:
            root.after_cancel(similarity_timer)
            similarity_timer=None

    def schedule_similarity():
        nonlocal similarity_timer
        cancel_similarity_timer()
        if state["busy"] or dragging_similarity:return
        def update():
            nonlocal similarity_timer
            similarity_timer=None
            if state["busy"] or dragging_similarity:return
            if mode.get()=="groups":preview_similarity()
            elif mode.get()=="suggestions" and state["target"]:suggest(state["target"])
        similarity_timer=root.after(250,update)

    def similarity_changed(*_):
        nonlocal last_similarity
        value=round(float(similarity.get()),2)
        if value==last_similarity:return
        last_similarity=value
        schedule_similarity()

    def slider_press(_):
        nonlocal dragging_similarity
        dragging_similarity=True
        cancel_similarity_timer()

    def slider_release(_):
        nonlocal dragging_similarity
        dragging_similarity=False
        schedule_similarity()

    similarity.trace_add("write",similarity_changed)
    similarity_slider.bind("<ButtonPress-1>",slider_press,add="+")
    similarity_slider.bind("<ButtonRelease-1>",slider_release,add="+")
    def close():
        if state["busy"] and not messagebox.askyesno("Operation running","Close the window? A scan can be resumed later.",parent=root):return
        cat.db.close();root.destroy()
    root.protocol("WM_DELETE_WINDOW",close)
    refresh(reset=True);root.after(100,poll);root.mainloop()
