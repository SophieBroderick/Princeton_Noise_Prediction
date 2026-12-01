import numpy as np
from princeton_noise.traffic import TrafficIndex, normalize_street_name, classify_osm_road


def test_street_name_normalisation_matches_abbreviations():
    assert normalize_street_name("Nassau Street") == normalize_street_name("nassau st")
    assert normalize_street_name("North Harrison Street") == "n harrison st"
    assert normalize_street_name(None) is None


def test_road_classes():
    assert classify_osm_road("secondary") == "major"
    assert classify_osm_road("tertiary_link") == "tertiary"
    assert classify_osm_road("residential") == "local"


def _road(aadt, x=0.0):
    ys = np.arange(-500, 501, 10.0)
    return np.c_[np.full_like(ys, x), ys, np.full_like(ys, aadt)]


def test_index_falls_with_distance_and_rises_with_traffic():
    ti = TrafficIndex(_road(10000))
    near, far = ti([[20.0, 0.0]])[0], ti([[200.0, 0.0]])[0]
    assert near > far
    assert TrafficIndex(_road(20000))([[20.0, 0.0]])[0] > near


def test_doubling_traffic_adds_about_three_decibels():
    a = TrafficIndex(_road(5000))([[50.0, 0.0]])[0]
    b = TrafficIndex(_road(10000))([[50.0, 0.0]])[0]
    assert abs((b - a) - 10 * np.log10(2)) < 1e-6
