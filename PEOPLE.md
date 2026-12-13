# People catalogue (local only)

Face detection uses OpenCV YuNet and anonymous suggested similarity groups use
SFace. The models are from OpenCV Zoo and stored outside the repository in
~/Library/Application Support/PhotoCuller/face_models. The SQLite catalogue
contains face crops, feature vectors, file paths and user-confirmed names; treat
it as private biometric data. With the default local configuration, no face data is sent to a cloud service. Names are assigned
only to explicitly selected faces, not inferred or automatically propagated.
Groups may be wrong, especially for children, relatives and small faces.
Eye detail is a diagnostic only, not a closed-eye or critical-focus classifier.

Run with /opt/homebrew/bin/python3.11 from the project directory:

    python3.11 people.py scan /path/to/photos
    python3.11 people.py stats
    python3.11 people.py review

Review a suggested group, select the faces you have verified, and enter a name.
Split or merge suggested groups manually; the original photos are never changed.
Confirmed labels are stored in the catalogue only. Automatic XMP export is
unavailable.

For a complete report-only archive run:

    python3.11 archive_run.py /path/to/photos --output /path/to/photos/cull_runs/archive

The scanner resumes from the local face database. Quality results are committed
individually to SQLite and existing compatible JSON cache entries can be reused.
Use the same arguments on restart; a final CSV is exported from the database.
No original or ON1/XMP sidecar is changed.

Face rescans commit the new geometry and source fingerprint together. Previously
confirmed names stay in the catalogue. Legacy or stale geometry is excluded from
focus analysis until a current scan is available. If a rescan replaces a face
selected in a review window, refresh the group before assigning a name.
