from datetime import date
import unittest

from floodsight.data.pre_event import candidates, search_window


class PreEventCatalogTest(unittest.TestCase):
    def test_lookback_cutoff_and_independent_onset(self):
        start, end = search_window(date(2018, 2, 15))
        self.assertEqual((start, end), (date(2017, 10, 18), date(2018, 1, 16)))
        _, end = search_window(date(2018, 2, 15), date(2017, 12, 3))
        self.assertEqual(end, date(2017, 12, 3))

    def test_filters_future_mixed_orbit_and_partial_footprint(self):
        def item(name, acquired, orbit=156, east=3):
            return {
                "id": name, "properties": {"datetime": acquired, "sat:orbit_state": "descending",
                                         "sat:relative_orbit": orbit, "sar:polarizations": ["VV","VH"]},
                "geometry": {"type":"Polygon","coordinates":[[[0,0],[east,0],[east,3],[0,3],[0,0]]]},
                "assets": {band: {"href": f"https://example.invalid/{name}/{band}.tif?token=example"}
                           for band in ("vv","vh")},
            }

        rows = [
            item("good","2018-01-10T00:00:00Z"),
            item("too-late","2018-01-16T00:00:00Z"),
            item("wrong-pass","2018-01-11T00:00:00Z", orbit=30),
            item("partial","2018-01-11T00:00:00Z", east=1.5),
        ]
        selected = candidates(rows, (1,1,2,2), "descending", 156, date(2017,10,18), date(2018,1,16))
        self.assertEqual([row["item_id"] for row in selected], ["good"])
        self.assertNotIn("?", selected[0]["assets"]["vh"])
