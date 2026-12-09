"""Matching an existing platform by a similar name, as the step after id and ref."""

from unittest.mock import patch

import polars as pl

from gtfstoosm.convert import OSMRelationBuilder
from gtfstoosm.utils import name_similarity, normalize_name

LAT, LON = -22.9, -43.68
M = 1 / 111_000  # one metre of latitude, in degrees


def _node(node_id, dlat_m, **tags):
    return {
        "type": "node", "id": node_id, "version": 1,
        "lat": LAT + dlat_m * M, "lon": LON, "tags": {"highway": "bus_stop", **tags},
    }


def _stop(name, **codes):
    data = {"stop_id": ["s1"], "lat": [LAT], "lon": [LON], "name": [name]}
    data.update({k: [v] for k, v in codes.items()})
    return pl.DataFrame(data)


def _match(elements, stops, radius=10.0):
    with patch("gtfstoosm.overpass.query", return_value={"elements": elements}):
        found = OSMRelationBuilder()._get_stop_objects(stops, False, radius)
    return [f.id for f in found]


class TestNameSimilarity:
    def test_accents_case_punctuation_and_abbreviations_are_ignored(self):
        assert name_similarity("Rua Voluntários da Pátria", "R. Voluntarios da Patria") == 1.0
        assert name_similarity("AV. BRASIL", "Avenida Brasil") == 1.0
        assert normalize_name("Pça. Mauá") == ["praca", "maua"]

    def test_stopwords_do_not_matter(self):
        assert name_similarity("Rua da Paz", "Rua Paz") == 1.0

    def test_word_order_does_not_matter(self):
        assert name_similarity("Santa Cruz Estação", "Estação Santa Cruz") > 0.95

    def test_a_small_typo_still_matches(self):
        assert name_similarity("Terminal Alvorada", "Terminal Alvorda") > 0.9

    def test_numbers_and_short_words_must_be_identical(self):
        # 92 % alike as text, but other stops
        assert name_similarity("Plataforma C9", "Plataforma C4") == 0.0
        assert name_similarity("Plataforma C", "Plataforma D") == 0.0
        assert name_similarity("Ponto 12", "Ponto 120") == 0.0
        assert name_similarity("Plataforma C9", "Plataforma C9") == 1.0

    def test_different_names_and_empty_ones_do_not_match(self):
        assert name_similarity("Rua A", "Avenida Brasil") < 0.5
        assert name_similarity("", "Rua A") == 0.0
        assert name_similarity("   ", "...") == 0.0


class TestNameStep:
    def test_a_similar_name_in_the_wider_area_matches_a_nearer_stranger(self):
        near = _node(1, 1.0, name="Outro lugar")      # 1 m, another name
        named = _node(2, 15.0, name="R. Voluntarios da Patria")  # 15 m: beyond 10, inside 20
        assert _match([near, named], _stop("Rua Voluntários da Pátria")) == [2]

    def test_beyond_the_wider_area_it_does_not_match(self):
        far = _node(1, 30.0, name="Rua Voluntarios da Patria")  # past 2 x 10 m
        assert _match([far], _stop("Rua Voluntários da Pátria")) == []

    def test_a_dissimilar_name_falls_back_to_proximity(self):
        near = _node(1, 4.0, name="Outro lugar")
        assert _match([near], _stop("Rua Voluntários da Pátria")) == [1]

    def test_id_and_ref_still_come_first(self):
        by_name = _node(1, 3.0, name="Rua Voluntarios da Patria")
        by_ref = _node(2, 8.0, ref="A9")
        assert _match([by_name, by_ref], _stop("Rua Voluntários da Pátria", platform_code="A9")) == [2]
        by_id = _node(3, 9.0, **{"gtfs:stop_id": "s1"})
        assert _match([by_name, by_id], _stop("Rua Voluntários da Pátria")) == [3]

    def test_two_equally_similar_names_are_ambiguous_and_proximity_decides(self):
        a = _node(1, 14.0, name="Rua Voluntarios da Patria")  # 14 m
        b = _node(2, -16.0, name="Rua Voluntarios da Patria")  # 16 m, the same name
        # both beyond the 10 m radius: nothing is matched
        assert _match([a, b], _stop("Rua Voluntários da Pátria")) == []
        # one inside the radius: the ambiguity is dropped and the nearest wins
        c = _node(3, 6.0, name="Rua Voluntarios da Patria")
        assert _match([a, c], _stop("Rua Voluntários da Pátria")) == [3]

    def test_the_platform_part_of_a_terminal_name_is_compared_too(self):
        node = _node(1, 15.0, name="Plataforma C9")
        assert _match([node], _stop("Terminal Alvorada :: Plataforma C9")) == [1]

    def test_other_platforms_of_the_terminal_do_not_match(self):
        node = _node(1, 15.0, name="Plataforma C4")
        assert _match([node], _stop("Terminal Alvorada :: Plataforma C9")) == []

    def test_a_candidate_without_a_name_is_skipped(self):
        assert _match([_node(1, 15.0)], _stop("Rua Voluntários da Pátria")) == []
