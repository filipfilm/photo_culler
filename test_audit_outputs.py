"""Regression tests for publication, metadata preservation and review edits."""
import csv
import json
from threading import Event
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from click.testing import CliRunner
from PIL import Image
import pytest

import cli
import safe_output
from culler_universal import cull_universal
from models import CullResult, ImageMetrics
from on1_plugin import app, review
from on1_plugin.resolve import ResolvedPhoto
from report import generate_report
from sidecars import DC, PHOTOSHOP, RDF, XML, XMP, XMP_NAMESPACE, WriteOptions
from sidecars import write_on1_sidecar, write_xmp_sidecar


def result(photo, description="A bridge & river"):
    metrics = ImageMetrics(.9, .9, .9, .9, keywords=["seawall"], description=description)
    return CullResult(photo, "Keep", .9, metrics)


@pytest.mark.parametrize("kind", ["direct", "symlink", "hardlink"])
def test_cli_rejects_csv_alias_before_startup(tmp_path, monkeypatch, kind):
    photo = tmp_path / "source.jpg"
    Image.new("RGB", (40, 40), "blue").save(photo)
    original = photo.read_bytes()
    output = tmp_path / "report.csv"
    if kind == "direct":
        output = photo
    elif kind == "symlink":
        output.symlink_to(photo)
    else:
        output.hardlink_to(photo)

    def prevent_start(*args, **kwargs):
        pytest.fail("Unsafe output passed CLI preflight")

    monkeypatch.setattr(cli, "detect_vision_model", prevent_start)
    outcome = CliRunner().invoke(cull_universal, [str(tmp_path), "--csv-file", str(output), "--no-cache"])
    assert outcome.exit_code == 1
    assert "Invalid output" in outcome.output
    assert photo.read_bytes() == original
    assert output.read_bytes() == original


def test_csv_rejects_custom_input_extension_and_keeps_old_output_on_failure(tmp_path):
    original = tmp_path / "photo.csv"
    original.write_bytes(b"synthetic photo with a custom extension")
    with pytest.raises(ValueError, match="aliases"):
        cli.write_csv(original, [result(original)])
    assert original.read_bytes() == b"synthetic photo with a custom extension"

    report = tmp_path / "report.csv"
    report.write_text("previous report")

    def results():
        yield result(tmp_path / "photo.jpg")
        raise OSError("write interrupted")

    with pytest.raises(OSError, match="interrupted"):
        cli.write_csv(report, results())
    assert report.read_text() == "previous report"
    assert not list(tmp_path.glob(".photoculler-*"))


@pytest.mark.parametrize("suffix,writer", [(".on1", write_on1_sidecar), (".xmp", write_xmp_sidecar)])
@pytest.mark.parametrize("alias", ["symlink", "hardlink"])
def test_sidecar_aliases_leave_the_original_untouched(tmp_path, suffix, writer, alias):
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"original")
    sidecar = photo.with_suffix(suffix)
    if alias == "symlink":
        sidecar.symlink_to(photo)
    else:
        sidecar.hardlink_to(photo)
    assert not writer(result(photo))
    assert photo.read_bytes() == sidecar.read_bytes() == b"original"


@pytest.mark.parametrize("suffix,writer", [(".on1", write_on1_sidecar), (".xmp", write_xmp_sidecar)])
def test_sidecars_preserve_previous_bytes_if_publication_fails(tmp_path, monkeypatch, suffix, writer):
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"original")
    sidecar = photo.with_suffix(suffix)
    if suffix == ".on1":
        sidecar.write_text(json.dumps({"photos": {"1": {"name": photo.name, "metadata": {}}}}))
    else:
        assert writer(result(photo, "Previous"))
    old = sidecar.read_bytes()

    def fail(*args):
        raise OSError("synthetic disk error")

    monkeypatch.setattr(safe_output, "_exchange", fail)
    assert not writer(result(photo))
    assert sidecar.read_bytes() == old
    assert photo.read_bytes() == b"original"
    assert not list(tmp_path.glob(".photoculler-*"))


def test_xmp_namespace_round_trip_preserves_unrelated_and_localized_fields(tmp_path):
    photo = tmp_path / "photo.NEF"
    sidecar = photo.with_suffix(".xmp")
    lr = "http://ns.adobe.com/camera-raw-settings/1.0/"
    sidecar.write_text(f"""<?xpacket begin="test"?>
    <m:xmpmeta xmlns:m="adobe:ns:meta/" xmlns:r="{RDF}" xmlns:d="{DC}"
        xmlns:a="{XMP}" xmlns:crs="{lr}" xmlns:p="{PHOTOSHOP}">
    <!-- preserved -->
    <r:RDF>
      <r:Description r:about="" a:CreatorTool="Lightroom" crs:Exposure2012="+0.75">
        <p:Instructions>Author instructions</p:Instructions>
        <a:Rating>3</a:Rating>
        <d:rights><r:Alt><r:li xml:lang="x-default">Copyright author</r:li></r:Alt></d:rights>
      </r:Description>
      <r:Description r:about="">
        <d:subject><r:Bag><r:li>Seawall</r:li><r:li>PhotoCuller:Delete</r:li></r:Bag></d:subject>
        <d:description><r:Alt>
          <r:li xml:lang="x-default">Original caption</r:li>
          <r:li xml:lang="es">Pie original</r:li>
        </r:Alt></d:description>
      </r:Description>
    </r:RDF>
    </m:xmpmeta><?xpacket end="w"?>""")
    row = result(photo)
    row.metrics.raw_recovery = {"reason": 'Editor said "yes" & kept it'}
    assert write_xmp_sidecar(row, suggest_ratings=True)
    parsed = ET.parse(sidecar)
    primary = parsed.find(f".//{{{RDF}}}Description")
    assert primary.get(f"{{{lr}}}Exposure2012") == "+0.75"
    assert primary.get(f"{{{XMP}}}CreatorTool") == "Lightroom"
    assert primary.findtext(f"{{{XMP}}}Rating") == "3"
    assert primary.findtext(f"{{{PHOTOSHOP}}}Instructions") == "Author instructions"
    assert primary.findtext(f"{{{DC}}}rights/{{{RDF}}}Alt/{{{RDF}}}li") == "Copyright author"
    assert json.loads(primary.get(f"{{{XMP_NAMESPACE}}}rawRecovery")) == row.metrics.raw_recovery
    assert "<?xpacket" in sidecar.read_text() and "<!-- preserved -->" in sidecar.read_text()

    def captions(document):
        return {node.get(f"{{{XML}}}lang"): node.text for node in document.findall(
            f".//{{{DC}}}description/{{{RDF}}}Alt/{{{RDF}}}li"
        )}

    assert captions(parsed) == {"x-default": "Original caption", "es": "Pie original"}
    assert [node.text for node in parsed.findall(f".//{{{DC}}}subject/{{{RDF}}}Bag/{{{RDF}}}li")][:2] == [
        "Seawall", "PhotoCuller:Keep"
    ]
    assert write_xmp_sidecar(row, options=WriteOptions(force_description=True, analysis=False))
    assert captions(ET.parse(sidecar)) == {"x-default": row.metrics.description, "es": "Pie original"}
    assert ET.parse(sidecar).find(f".//{{{RDF}}}Description").get(f"{{{XMP_NAMESPACE}}}rawRecovery")


def test_xmp_parse_failure_and_concurrent_edit_keep_existing_data(tmp_path, monkeypatch):
    photo = tmp_path / "photo.jpg"
    sidecar = photo.with_suffix(".xmp")
    sidecar.write_bytes(b"<broken>")
    assert not write_xmp_sidecar(result(photo))
    assert sidecar.read_bytes() == b"<broken>"

    sidecar.write_text(f'<r:RDF xmlns:r="{RDF}"><r:Description r:about=""/></r:RDF>')
    original_fsync = safe_output.os.fsync

    def concurrent_edit(fd):
        original_fsync(fd)
        sidecar.write_text("concurrent edit")

    monkeypatch.setattr(safe_output.os, "fsync", concurrent_edit)
    assert not write_xmp_sidecar(result(photo))
    assert sidecar.read_text() == "concurrent edit"


def test_csv_text_is_neutralized_and_html_escapes_external_csv(tmp_path):
    photo = tmp_path / "=name #q?.jpg"
    path = tmp_path / "safe.csv"
    row = result(photo, ' \t=HYPERLINK("https://invalid")')
    row.metrics.subject = "\r+1+1"
    row.metrics.keywords = ["@SUM(1)"]
    cli.write_csv(path, [row])
    with path.open(newline="") as handle:
        parsed = next(csv.DictReader(handle))
    assert parsed["filename"] == "'" + photo.name
    assert parsed["description"] == "'" + row.metrics.description
    assert parsed["subject"] == "'" + row.metrics.subject
    assert parsed["keywords"] == "'@SUM(1)"
    generated = generate_report(path).read_text()
    assert photo.as_uri() in generated
    assert " '=name" not in generated

    external = tmp_path / "external.csv"
    injection = '<img src=x onerror="evil()">'
    columns = ["filepath", "filename", "decision", "confidence", "burst_size", "issues", "description"]
    with external.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow(dict(filepath=str(photo), filename=injection, decision="Keep",
                             confidence=injection, burst_size=injection, issues=injection, description=injection))
    html = generate_report(external).read_text()
    assert injection not in html and html.count("&lt;img") >= 5
    assert "%23q%3F.jpg" in html


def test_cli_keeps_partial_csv_and_reports_incomplete_work(tmp_path):
    Image.new("RGB", (100, 100), "green").save(tmp_path / "a.jpg")
    (tmp_path / "b.jpg").write_bytes(b"not an image")
    output = tmp_path / "run.csv"
    command = [str(tmp_path), "--fast", "--no-cache", "--no-grouping", "--csv-file", str(output)]
    assert CliRunner().invoke(cull_universal, command).exit_code == 1
    with output.open() as handle:
        assert {row["decision"] for row in csv.DictReader(handle)} == {"Review", "Failed"}
    assert (tmp_path / "a.xmp").exists()
    Image.new("RGB", (100, 100), "green").save(tmp_path / "solo.png")
    (tmp_path / "solo.xmp").write_text("<malformed>")
    assert CliRunner().invoke(cull_universal, [*command, "--extensions", "png"]).exit_code == 1
    with output.open() as handle:
        assert [row["filename"] for row in csv.DictReader(handle)] == ["solo.png"]
    assert (tmp_path / "solo.xmp").read_text() == "<malformed>"


def test_on1_finalization_commits_widget_edits_before_grouped_refresh(tmp_path, monkeypatch):
    photo = tmp_path / "a.jpg"
    entry = review.Entry(ResolvedPhoto(photo, photo), result=result(photo))
    window = object.__new__(review.ReviewWindow)
    window.entries = [entry]
    window.current = entry
    window.keywords_box = SimpleNamespace(get=lambda *_: "edited tags")
    window.description_box = SimpleNamespace(get=lambda *_: "edited caption")
    window.rating_var = SimpleNamespace(get=lambda: 4)
    window.replace_description = SimpleNamespace(get=lambda: False)
    window.include = SimpleNamespace(get=lambda: False)
    window.choice_vars = {"description": SimpleNamespace(get=lambda: False)}
    window.status = SimpleNamespace(config=lambda **_: None)
    window.write_button = SimpleNamespace(state=lambda *_: None)
    window._refresh_row = lambda *_: None
    window._choose_default_sidecars = lambda: None
    shown = []
    window._show = lambda current: shown.append((current.description_text, current.keywords_text))
    grouped = result(photo)
    grouped.group_size = 2
    window.on_analysis_finished(grouped_results=[grouped])
    assert shown == [("edited caption", "edited tags")]
    assert entry.result is grouped and entry.rating == 4
    assert entry.choices == {"description": False, "_include": False}

    owner = object.__new__(app.PluginRun)
    owner.entries = [entry, review.Entry(ResolvedPhoto(photo, photo))]
    owner.cancelled = Event()
    owner.config = SimpleNamespace(grouping_enabled=True, burst_gap_seconds=3.0)
    owner._build_culler = lambda *_: SimpleNamespace(extractor=None, process_image=result)
    owner.window = SimpleNamespace(on_result=None, on_analysis_finished=None)
    queued = []
    owner._on_main = lambda callback, *args: queued.append(args)
    monkeypatch.setattr(app, "annotate_results", lambda rows, **_: setattr(rows[0], "group_size", 2))
    owner._analyse(False)
    assert queued[0][1].group_size == 1
    assert queued[-1][1][0].group_size == 2


def test_cli_preserves_csv_if_sidecar_stage_is_interrupted(tmp_path, monkeypatch):
    Image.new("RGB", (100, 100), "green").save(tmp_path / "synthetic.jpg")
    output = tmp_path / "run.csv"

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "write_sidecar", interrupt)
    outcome = CliRunner().invoke(cull_universal, [str(tmp_path), "--fast", "--no-cache",
                                                 "--no-grouping", "--csv-file", str(output)])
    assert outcome.exit_code == 1
    assert "Metadata writing interrupted" in outcome.output
    with output.open() as handle:
        assert [row["filename"] for row in csv.DictReader(handle)] == ["synthetic.jpg"]
