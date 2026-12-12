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


class TestTerminalsScoredSeparately:
    """Tags-only: no stops, so each terminal name is the only evidence."""

    def _ref40(self):
        six = _gtfs(-1, "6otz", [], "Terminal Paulo da Portela :: Plataforma A", "Terminal Alvorada :: Plataforma B5")
        rdr3 = _gtfs(-2, "rdr3", [], "Terminal Alvorada :: Plataforma B5", "Terminal Paulo da Portela :: Plataforma B")
        jardim = _rel(5939939, [], "Alvorada", "Madureira", **{"gtfs:route_id": "R11"})
        madureira = _rel(5943267, [], "Madureira", "Alvorada", **{"gtfs:route_id": "R11"})
        return [six, rdr3], [jardim, madureira]

    def test_ref40_each_variant_pairs_with_the_relation_it_ends_at(self):
        variants, existing = self._ref40()
        expected = {"6otz": 5943267, "rdr3": 5939939}
        assert _assign(variants, existing) == expected
        assert _assign(variants, list(reversed(existing))) == expected

    def test_ref35_each_variant_pairs_with_the_relation_it_ends_at(self):
        b9_to_manaceia = _gtfs(-1, "evqb", [], "Terminal Alvorada :: Plataforma B9", "Madureira-Manaceia")
        manaceia_to_b9 = _gtfs(-2, "83ve", [], "Madureira-Manaceia", "Terminal Alvorada :: Plataforma B9")
        to_portela = _rel(14385634, [], "Alvorada", "Terminal Paulo de Portela", **{"gtfs:route_id": "R11"})
        to_alvorada = _rel(19211176, [], "Terminal Paulo da Portela", "Alvorada", **{"gtfs:route_id": "R11"})
        got = _assign([b9_to_manaceia, manaceia_to_b9], [to_portela, to_alvorada])
        assert got == {"evqb": 14385634, "83ve": 19211176}

    def test_one_reversed_terminal_vetoes_the_pair_even_with_a_shared_identity_tag(self):
        # starts at Alvorada like the candidate's end, but its other end is elsewhere
        route = _gtfs(-1, "x", [], "Alvorada", "Bar")
        existing = _rel(7, [], "Baz", "Alvorada", **{"gtfs:route_id": "R11"})
        assert _assign([route], [existing]) == {}

    def test_a_single_agreeing_terminal_beats_a_name_only_match(self):
        route = _gtfs(-1, "x", [], "Santa Cruz", "Foo")
        name_only = _rel(8, [], "Nope", "Nada", **{"gtfs:route_id": "R11"})
        one_end = _rel(9, [], "Santa Cruz", "Bar", **{"gtfs:route_id": "R11"})
        assert _assign([route], [name_only, one_end]) == {"x": 9}


class TestRouteName:
    name = staticmethod(OSMRelationBuilder._route_name)

    def test_ref_name_and_description_in_parentheses(self):
        assert (
            self.name("11", "Santa Cruz - Terminal Alvorada", "Parador")
            == "11 Santa Cruz - Terminal Alvorada (Parador)"
        )

    def test_no_route_prefix(self):
        assert not self.name("11", "A - B", "Parador").startswith("Route")

    def test_without_a_description_there_are_no_parentheses(self):
        assert self.name("11", "A - B", "") == "11 A - B"
        assert self.name("11", "A - B", None) == "11 A - B"

    def test_the_description_stays_last_after_the_direction(self):
        assert self.name("11", "A - B", "Expresso", "NE") == "11 A - B NE (Expresso)"

    def test_missing_parts_are_left_out(self):
        assert self.name("", "A - B", "") == "A - B"
        assert self.name("11", None, None) == "11"

    def test_the_feeds_text_is_kept_not_reformatted(self):
        # format_name would give "Av. Brasil-Centro" -> "Avenue Brasil-Centro"
        assert self.name("5", "Av. Brasil - Centro", "") == "5 Av. Brasil - Centro"
        assert self.name("5", "TERMINAL ALVORADA", "") == "5 TERMINAL ALVORADA"

    def test_extra_spaces_are_collapsed(self):
        assert self.name(" 11 ", "A   -  B ", " Parador ") == "11 A - B (Parador)"

    def test_characters_that_break_the_xml_are_escaped(self):
        assert self.name("1", 'A & B <"x">', "") == "1 A &amp; B &lt;&quot;x&quot;&gt;"


class TestVariantOrderInTheMaster:
    """Fullest variant first, outbound before inbound, so the pairs alternate."""

    @staticmethod
    def _master_members(variants):
        """variants: (shape_id, stops, direction_id); returns shape ids in master order."""
        import polars as pl
        from unittest.mock import patch

        b = OSMRelationBuilder()
        rels = {}
        for i, (shape, stops, direction) in enumerate(variants):
            rel = OSMRelation(
                id=-(i + 1), tags={"type": "route", "ref": "11", "gtfs:shape_id": shape}
            )
            b.relations.append(rel)
            b._variant_order[id(rel)] = (
                -stops,
                b._direction_rank(direction),
                shape,
            )
            rels[rel.id] = shape
        gtfs = {
            "stops": pl.DataFrame({"stop_id": ["s"], "stop_lat": [-22.9], "stop_lon": [-43.2]}),
            "routes": pl.DataFrame(
                {
                    "route_id": ["R11"],
                    "route_short_name": ["11"],
                    "route_long_name": ["A - B"],
                    "route_desc": ["Parador"],
                    "route_type": [3],
                }
            ),
        }
        with patch("gtfstoosm.overpass.query", return_value={"elements": []}):
            b.build_route_masters(gtfs)
        master = next(r for r in b.relations if r.tags.get("type") == "route_master")
        return [rels[m.ref] for m in master.members], master

    def test_pairs_alternate_with_the_fullest_first(self):
        # the order in which the feed happened to list them is scrambled
        order, _ = self._master_members(
            [("iksw", 19, 1), ("oi19", 19, 0), ("4s1f", 35, 1), ("eeg0", 35, 0)]
        )
        assert order == ["eeg0", "4s1f", "oi19", "iksw"]

    def test_result_does_not_depend_on_the_input_order(self):
        data = [("a", 9, 0), ("b", 9, 1), ("c", 6, 0), ("d", 6, 1)]
        forward, _ = self._master_members(data)
        backward, _ = self._master_members(list(reversed(data)))
        assert forward == backward == ["a", "b", "c", "d"]

    def test_unknown_direction_goes_after_known_ones_of_the_same_size(self):
        order, _ = self._master_members([("x", 9, None), ("y", 9, 1), ("z", 9, 0)])
        assert order == ["z", "y", "x"]

    def test_master_name_follows_the_same_format(self):
        _, master = self._master_members([("a", 9, 0)])
        assert master.tags["name"] == "11 A - B (Parador)"

    def test_direction_id_is_read_from_the_feed(self):
        as_dir = OSMRelationBuilder._as_direction
        assert as_dir("1") == 1 and as_dir(0) == 0
        assert as_dir(None) is None and as_dir("") is None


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


class TestGtfsNameOnRelations:
    """An existing name is never overwritten; the feed's name goes to an XML comment."""

    @staticmethod
    def _merge(existing, gtfs_name, tags_only=False):
        return OSMRelationBuilder(tags_only=tags_only)._merge_tags(
            existing, {"name": gtfs_name, "ref": "11"}
        )

    @staticmethod
    def _comment(kept, feed):
        return OSMRelationBuilder._feed_name_comment(kept, feed)

    def test_a_different_name_is_kept_and_the_feed_name_is_a_comment(self):
        merged = self._merge({"name": "BRT 11: Santa Cruz → Alvorada"}, "11 Santa Cruz - Alvorada (Parador)")
        assert merged["name"] == "BRT 11: Santa Cruz → Alvorada"
        assert "gtfs:name" not in merged
        assert self._comment(merged["name"], "11 Santa Cruz - Alvorada (Parador)") == (
            "GTFS name: 11 Santa Cruz - Alvorada (Parador)"
        )

    def test_the_same_name_has_no_comment(self):
        assert self._comment("11 A - B", "11 A - B") == ""

    def test_an_escaped_feed_name_that_is_the_same_text_has_no_comment(self):
        assert self._comment("11 A & B", "11 A &amp; B") == ""

    def test_the_merge_adds_no_gtfs_name_in_either_mode(self):
        for tags_only in (False, True):
            merged = self._merge({"name": "Mine", "gtfs:name": "Old"}, "New", tags_only)
            assert merged["name"] == "Mine" and merged["gtfs:name"] == "Old"
            assert self._comment(merged["name"], "New") == "GTFS name: New"

    def test_without_an_existing_name_there_is_nothing_to_record(self):
        assert "gtfs:name" not in self._merge({"ref": "11"}, "11 A - B")
