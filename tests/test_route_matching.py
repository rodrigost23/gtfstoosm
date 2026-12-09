"""Pairing GTFS route variants with the relations that already exist in OSM.

A line can have several variants per direction (all stops and a shorter one)
sharing one gtfs:route_id and one name, so pairing must use direction and stops.
"""

from gtfstoosm.convert import OSMRelationBuilder
from gtfstoosm.osm import OSMRelation

FULL = list(range(1, 36))  # 35 stops, Santa Cruz -> Alvorada
SHORT = FULL[::2][:19]  # the shorter variant, a subset of the full one


def _rel(rel_id, stops, frm, to, **tags):
    rel = OSMRelation(
        id=rel_id,
        tags={"type": "route", "ref": "11", "from": frm, "to": to, **tags},
    )
    for s in stops:
        rel.add_member("way", s, "platform")
    return rel


def _gtfs(rel_id, shape, stops, frm, to):
    return _rel(
        rel_id,
        stops,
        frm,
        to,
        **{"gtfs:shape_id": shape, "gtfs:route_id": "R11", "name": "Route 11"},
    )


def _assign(variants, existing):
    builder = OSMRelationBuilder()
    out = builder._assign_existing_routes(variants, existing, "R11")
    return {v.tags["gtfs:shape_id"]: out[id(v)].id for v in variants if id(v) in out}


# the two relations mapped in OSM: one per direction, all stops
GO = lambda: _rel(5943273, FULL, "Santa Cruz", "Alvorada", name="BRT 11: Santa Cruz → Alvorada")
BACK = lambda: _rel(5946214, FULL[::-1], "Alvorada", "Santa Cruz", name="BRT 11: Alvorada → Santa Cruz")


def _four_variants():
    return [
        _gtfs(-1, "eeg0", FULL, "Santa Cruz", "Terminal Alvorada :: Plataforma A16"),
        _gtfs(-2, "oi19", SHORT, "Santa Cruz", "Terminal Alvorada :: Plataforma A16"),
        _gtfs(-3, "4s1f", FULL[::-1], "Terminal Alvorada :: Plataforma A16", "Santa Cruz"),
        _gtfs(-4, "iksw", SHORT[::-1], "Terminal Alvorada :: Plataforma A16", "Santa Cruz"),
    ]


class TestScheduleTagsOnMatchedRelations:
    GTFS = {
        "name": "Route 22 Generated",
        "opening_hours": "Mo-Su 04:20-24:00",
        "interval": "6",
    }

    def test_missing_schedule_is_added_to_an_existing_relation(self):
        merged = OSMRelationBuilder()._merge_tags({"name": "BRT 22", "ref": "22"}, self.GTFS)
        assert merged["opening_hours"] == "Mo-Su 04:20-24:00"
        assert merged["interval"] == "6"

    def test_a_hand_mapped_schedule_is_never_overwritten(self):
        mapped = {"name": "BRT 22", "opening_hours": "Mo-Fr 06:00-20:00", "interval": "10"}
        merged = OSMRelationBuilder()._merge_tags(mapped, self.GTFS)
        assert merged["opening_hours"] == "Mo-Fr 06:00-20:00"
        assert merged["interval"] == "10"

    def test_only_the_missing_one_is_filled_in(self):
        merged = OSMRelationBuilder()._merge_tags({"opening_hours": "24/7"}, self.GTFS)
        assert merged["opening_hours"] == "24/7"
        assert merged["interval"] == "6"

    def test_name_is_still_never_filled_or_overwritten(self):
        merged = OSMRelationBuilder()._merge_tags({"name": "BRT 22"}, self.GTFS)
        assert merged["name"] == "BRT 22"


class TestLookupBox:
    """The lookup of existing relations covers the line, not the whole feed."""

    FEED = (-23.1, -43.9, -22.7, -43.1)

    @staticmethod
    def _stops(*points):
        import polars as pl

        return pl.DataFrame({"lat": [p[0] for p in points], "lon": [p[1] for p in points]})

    def test_unknown_ref_falls_back_to_the_feed_box(self):
        assert OSMRelationBuilder()._route_bbox("11", self.FEED) == self.FEED

    def test_box_covers_all_variants_of_the_ref_with_a_margin(self):
        b = OSMRelationBuilder()
        b._note_route_extent("11", self._stops((-22.90, -43.68), (-22.88, -43.62)))
        b._note_route_extent("11", self._stops((-22.95, -43.70), (-22.89, -43.60)))
        s, w, n, e = b._route_bbox("11", self.FEED)
        # the stops span lat -22.95..-22.88 and lon -43.70..-43.60, plus ~1 km
        assert s < -22.95 and n > -22.88 and w < -43.70 and e > -43.60
        assert -22.97 < s and n < -22.86 and -43.72 < w and e < -43.58
        # and it is far smaller than the feed
        assert (n - s) < (self.FEED[2] - self.FEED[0]) / 2

    def test_other_refs_do_not_share_the_box(self):
        b = OSMRelationBuilder()
        b._note_route_extent("11", self._stops((-22.9, -43.6)))
        assert b._route_bbox("12", self.FEED) == self.FEED

    def test_lookup_query_uses_that_box_and_a_60s_timeout(self):
        from unittest.mock import patch

        b = OSMRelationBuilder()
        box = (-22.95, -43.7, -22.88, -43.6)
        with patch("gtfstoosm.overpass.query", return_value={"elements": []}) as q:
            b._find_existing_routes("11", "n", box, "R11")
        assert "(-22.95,-43.7,-22.88,-43.6)" in q.call_args.args[0]
        assert "[timeout:60]" in q.call_args.args[0]
        assert q.call_args.kwargs["timeout"] == 60


class TestDirectionAndContent:
    def test_each_direction_gets_the_relation_of_its_own_direction(self):
        got = _assign(_four_variants(), [GO(), BACK()])
        assert got["eeg0"] == 5943273  # Santa Cruz -> Alvorada
        assert got["4s1f"] == 5946214  # Alvorada -> Santa Cruz

    def test_the_shorter_variants_are_left_unmatched_to_become_new(self):
        got = _assign(_four_variants(), [GO(), BACK()])
        assert "oi19" not in got
        assert "iksw" not in got

    def test_result_does_not_depend_on_the_order_of_the_variants(self):
        variants = _four_variants()
        got = _assign(list(reversed(variants)), [BACK(), GO()])
        assert got == {"eeg0": 5943273, "4s1f": 5946214}

    def test_the_fuller_variant_wins_even_when_the_short_one_comes_first(self):
        short, full = _four_variants()[1], _four_variants()[0]
        got = _assign([short, full], [GO()])
        assert got == {"eeg0": 5943273}

    def test_opposite_direction_is_never_paired_even_alone(self):
        back_only = _gtfs(-3, "4s1f", FULL[::-1], "Terminal Alvorada", "Santa Cruz")
        assert _assign([back_only], [GO()]) == {}

    def test_from_and_to_swapped_is_opposite_when_there_are_no_stops_to_compare(self):
        tags_only = _gtfs(-3, "x", [], "Alvorada", "Santa Cruz")
        existing = _rel(7, [], "Santa Cruz", "Alvorada")
        assert _assign([tags_only], [existing]) == {}

    def test_from_and_to_pair_variants_that_have_no_stops(self):
        route = _gtfs(-1, "x", [], "Santa Cruz", "Terminal Alvorada :: Plataforma A16")
        assert _assign([route], [BACK(), GO()]) == {"x": 5943273}

    def test_same_gtfs_shape_id_always_wins(self):
        route = _gtfs(-1, "eeg0", FULL, "Santa Cruz", "Alvorada")
        tagged = _rel(99, [], "?", "?", **{"gtfs:shape_id": "eeg0"})
        assert _assign([route], [GO(), tagged]) == {"eeg0": 99}

    def test_one_relation_is_never_used_twice(self):
        a = _gtfs(-1, "a", FULL, "Santa Cruz", "Alvorada")
        b = _gtfs(-2, "b", FULL, "Santa Cruz", "Alvorada")
        got = _assign([a, b], [GO()])
        assert len(got) == 1

    def test_weak_identity_tags_still_pair_when_nothing_else_can_tell(self):
        route = _gtfs(-1, "new", [], "", "")
        old = _rel(8, [], "", "", **{"gtfs:route_id": "R11"})
        assert _assign([route], [old]) == {"new": 8}

    def test_unrelated_relation_is_not_paired(self):
        route = _gtfs(-1, "new", FULL, "Santa Cruz", "Alvorada")
        other = _rel(9, [900, 901, 902], "Centro", "Praça", name="Other")
        assert _assign([route], [other]) == {}

    def test_platform_entry_and_exit_only_count_as_the_same_stop(self):
        route = _gtfs(-1, "s", FULL, "Santa Cruz", "Alvorada")
        old = OSMRelation(id=5, tags={"type": "route", "ref": "11"})
        for s in FULL:
            old.add_member("way", s, "platform_entry_only")
        assert _assign([route], [old]) == {"s": 5}
