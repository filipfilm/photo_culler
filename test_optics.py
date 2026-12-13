from optics import depth_of_field, optics_context
from capture_settings import capture_context
def test_gopro():
    d=depth_of_field({"focal_mm":3,"focal_35mm":15,"aperture":2.5})
    assert d["crop_factor"]==5 and d["equivalent_aperture"]==12.5
    assert abs(d["hyperfocal_m"]-.603)<.0001
    assert "near_m" not in d and "far_m" not in d
    assert "unknown" in optics_context({"focal_mm":3,"focal_35mm":15,"aperture":2.5})
def test_nikon():
    d=depth_of_field({"focal_mm":50,"focal_35mm":50,"aperture":1.8,"focus_distance_m":5.9566})
    assert 46<d["hyperfocal_m"]<47
    assert 5.2<d["near_m"]<5.4 and 6.7<d["far_m"]<7
    assert not d["far_unbounded"]
def test_infinity_and_unknown():
    assert depth_of_field({"aperture":2.8,"focal_mm":50})=={}
    d=depth_of_field({"aperture":8,"focal_mm":35,"focal_35mm":35,"focus_distance_m":20})
    assert d["far_unbounded"] and d["far_m"] is None
    assert "infinity" in optics_context({"aperture":8,"focal_mm":35,"focal_35mm":35,"focus_distance_m":20})
    assert depth_of_field({"aperture":0,"focal_mm":35,"focal_35mm":35})=={}
def test_macro_and_prompt():
    d=depth_of_field({"aperture":2.8,"focal_mm":100,"focal_35mm":100,"focus_distance_m":.2})
    assert "near_m" not in d
    assert "aperture alone" in capture_context({"aperture":1.4})
    assert "f/12.5" in capture_context({"aperture":2.5,"focal_mm":3,"focal_35mm":15})
