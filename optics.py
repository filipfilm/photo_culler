"""Approximate photographic DOF, not measured optical sharpness.
Uses diagonal-equivalent crop factor and a conventional 0.03mm full-frame CoC.
Thin lens approximation; not reliable for macro, tilt/shift or unknown crops.
"""
import math

def _positive(settings,key):
    try:
        v=float(settings.get(key))
        return v if math.isfinite(v) and v>0 else None
    except (TypeError,ValueError,OverflowError):
        return None

def depth_of_field(settings):
    settings=settings or {}
    f=_positive(settings,"focal_mm")
    n=_positive(settings,"aperture")
    eq=_positive(settings,"focal_35mm")
    if not (f and n and eq): return {}
    crop=eq/f
    if not .25<=crop<=20: return {}
    c=.03/crop
    h=f*f/(n*c)+f
    result=dict(crop_factor=round(crop,3),equivalent_aperture=round(n*crop,2),
                circle_of_confusion_mm=round(c,6),hyperfocal_m=round(h/1000,4))
    distance=_positive(settings,"focus_distance_m")
    # Macro and close-focus lens geometry can invalidate the thin-lens estimate.
    if distance is None or distance*1000<max(10*f,100): return result
    s=distance*1000
    # h includes f; exact thin-lens expressions using subject distance from lens.
    near=s*(h-f)/(h+s-2*f)
    far=None if s>=h else s*(h-f)/(h-s)
    result.update(focus_distance_m=round(distance,4),near_m=round(near/1000,4),
                  far_m=round(far/1000,4) if far is not None else None,
                  far_unbounded=far is None)
    return result

def optics_context(settings):
    o=depth_of_field(settings)
    if not o:
        return ("No reliable depth-of-field estimate is available. Do not infer shallow depth of field "
                "from aperture alone; sensor size, physical focal length and focus distance matter.")
    text=(f"Calculated approximate optical context (conventional print-viewing sharpness criterion, "
          f"not pixel-level focus): effective crop factor {o['crop_factor']:g}x; "
          f"full-frame-equivalent aperture for depth of field f/{o['equivalent_aperture']:g}; "
          f"hyperfocal distance {o['hyperfocal_m']:g} m. Equivalent aperture is NOT the exposure aperture. "
          "If focused at the hyperfocal distance, acceptable focus extends approximately from half that distance to infinity. ")
    if "near_m" in o:
        far="infinity" if o["far_unbounded"] else f"{o['far_m']:g} m"
        text+=f"At the reported approximate focus distance of {o['focus_distance_m']:g} m, estimated acceptable focus spans {o['near_m']:g} m to {far}. "
    else:
        text+="Actual focus distance is unknown or unsuitable for this approximation; actual near/far focus limits cannot be calculated. "
    return text+("Use these estimates only as context, not proof of actual sharpness, background blur or artistic intent. "
                 "Never infer shallow depth of field from aperture alone. Judge visible subject detail.")
