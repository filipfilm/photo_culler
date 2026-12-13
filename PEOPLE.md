# People catalogue (local only)

Face detection uses OpenCV YuNet and anonymous suggested similarity groups use
SFace. The models are from OpenCV Zoo and stored outside the repository in
~/Library/Application Support/PhotoCuller/face_models. The SQLite catalogue
contains face crops, feature vectors, file paths and user-confirmed names; treat
it as private biometric data. With the default local configuration, no face data is sent to a cloud service. Names are assigned
only to explicitly selected faces, not inferred or automatically propagated.
Groups may be wrong, especially for children, relatives and small faces.
Eye detail is a diagnostic only, not a closed-eye or critical-focus classifier.

Install the dependencies and verified model weights using [INSTALL.md](INSTALL.md). Activate the virtual environment and run from the project directory:

    python people.py scan /path/to/photos
    python people.py stats
    python people.py review

Review a suggested group, select the faces you have verified, and enter a name.
Split or merge suggested groups manually; the original photos are never changed.
Confirmed labels are stored locally. The People manager can explicitly synchronize
confirmed names to XMP or ON1 sidecars; suggestions are never published.

For a complete report-only archive run:

    python archive_run.py /path/to/photos --output /path/to/photos/cull_runs/archive

The scanner resumes from the local face database. The archive keeps a separate v9
quality database with per-photo commits and validated model stages. Use the same
arguments on restart for compatible evidence. The archive exports a CSV and a summary
of pending, failed and omitted results.

Face rescans commit the new geometry and source fingerprint together. A revised
source with confirmed names keeps its historical labelled observations. Its current
geometry is stored independently and can supply focus crops. The scanner reports
how many photos have historical named observations. If a rescan replaces a
selected observation, refresh the group before assigning a name. See the
[compatibility and recovery notes](AUDIT_IMPLEMENTATION.md#compatibility-and-recovery)
for the additive People schema migration and archive version change.

## Persistent People Archive

The default catalogue lives under `~/Library/Application Support/PhotoCuller/`.
A fresh installation uses `people.sqlite3`; if `people_archive.sqlite3` already
exists, that database is the default instead. To choose a permanent catalogue
explicitly, pass `--db /path/to/people_archive.sqlite3` before the People
subcommand, or use the archive runner's `--db` option. Reuse that same database
for subsequent scans and reviews.

If you created the optional **People Archive.command** launcher in the [installation guide](INSTALL.md), double-click it, or run:

    /opt/homebrew/bin/python people.py review

- **Groups:** browse anonymous face clusters; explicitly select verified faces
  and name them. Split or merge suggested groups without assigning new names.
- **People:** view confirmed faces across all folders, not only one cluster.
- **Matches:** choose a confirmed name and Find matches. Matching compares
  current embeddings with up to 32 distributed confirmed examples per person.
  Similarity thresholds and margins are heuristic, not confidence percentages.
  Review the suggested face crops and approve only those you recognize.
  Rejected suggestions are remembered; no suggested match is automatically named.
- **Scan another folder:** detect faces and reuse current observations; this
  does not invoke Qwen.
- **Export People CSV:** export current photo paths, fingerprints, confirmed
  names and reserved `CullerPerson:Name` keywords without writing sidecars.
- **Sync XMP / ON1 keywords:** explicitly select a folder and approve publishing.
  Only the reserved People namespace is synchronized, including removal of
  cleared labels. Original photos, ratings, captions and unrelated keywords
  are preserved. Normal sidecar modification timestamps can change. Ambiguous
  ownership or changed files are skipped. ON1 sync requires existing ON1 sidecars.

CLI equivalents:

    python people.py scan /path/to/another/folder
    python people.py export /path/to/new/people-keywords.csv
    python people.py publish /path/to/photos --style xmp --confirm

Never share the catalogue inadvertently: it contains private face crops and
biometric embeddings. Suggestions exclude historical or incompatible embeddings.
Confirmed labels for still-current originals can be exported independently of
the embedding version. Names on changed originals are withheld until reviewed.
Large-archive matching is chunked exact search; performance and match quality
at 100,000 photos have not yet been validated.

### Consolidate anonymous groups

The Groups view hides one-off anonymous faces by default. Change Minimum
appearances to 1 to see them again, or 5/10/20 to concentrate on recurring
subjects. Fully confirmed groups are hidden in Unnamed and remain visible in People. These are counts of face
observations, not independent visits or unique people.

Consolidate similar groups merges anonymous groups using existing embeddings,
with a balanced average cross-group similarity threshold of 0.50 and minimum
cross-pair similarity of 0.30. It never merges two faces from the same
photograph, and skips groups containing confirmed names, stale sources or
incompatible embeddings. It records group moves in the database. No names are
assigned, and no observations or images are removed. A more permissive cluster
can contain different people, so verify individual faces before naming them.

The exact consolidation currently supports at most 5,000 face observations;
large-archive indexed consolidation remains future work.

### Naming workflow and sliders

The Unnamed view shows only faces awaiting confirmation. A completed group leaves
that view; partially named groups retain only the unconfirmed faces. Confirmed
faces remain in People. The appearances slider and numeric entry filter groups by observation count.
Saved groups use the original group size; temporary preview groups use their
unnamed face count. Type a positive integer above 50 if needed. Set it to 1
to recover hidden one-offs. Scroll the face grid or use the page controls.
Select all selects the entire current group, not only the current page;
uncheck any incorrect matches before confirming.

The similarity slider (0–1) controls the temporary Unnamed grouping preview,
Find matches, and the consolidation preview. A cutoff near zero produces very
broad, potentially mixed groups; a cutoff of one requires nearly identical
embeddings. Scores are cosine similarities, not percentages of confidence.
The temporary grouping is recalculated from unnamed faces when you release
the slider. It can split or combine preview groups without changing saved
memberships or confirmed identities. Use Saved groups / Refresh to return to
stored groups; permanent consolidation is a separate, explicitly approved
operation. Live preview is limited to 5,000 unnamed observations.

Naming or clearing names in the desktop manager now queues metadata
synchronization in the same catalogue transaction, then writes the affected XMP
sidecars and any existing ON1 sidecars. It does not modify the image files.
Only the reserved CullerPerson: keywords are synchronized. Failed writes remain
in the persistent queue; Retry metadata writes attempts them again. If a
sidecar's ownership is ambiguous or the original has changed, no unsafe write
is performed.
