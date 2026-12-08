"""Tests for --split (several .osc files)."""

from unittest.mock import patch
from xml.etree import ElementTree

from gtfstoosm.cli import main, parse_args
from gtfstoosm.convert import OSMRelationBuilder
from gtfstoosm.osm import OSMRelation


def _changed(rel_id: int, ref: str | None, kind: str = "route") -> OSMRelation:
    tags = {"type": kind}
    if ref is not None:
        tags["ref"] = ref
    rel = OSMRelation(id=rel_id, version=2, tags={**tags, "colour": "#FF0000"})
    rel.original_tags = tags.copy()  # differs from tags -> functionally changed
    return rel


def _read_ids(path) -> list[int]:
    root = ElementTree.parse(path).getroot()
    return [int(r.get("id")) for r in root.iter("relation")]


class TestSplit:
    def test_five_relations_split_by_two_make_three_files(self, tmp_path):
        builder = OSMRelationBuilder(tags_only=True, split=2)
        builder.relations = [_changed(i, str(i)) for i in range(1, 6)]

        out = tmp_path / "rio.osc"
        builder.write_to_file(str(out))

        files = sorted(tmp_path.glob("rio-*.osc"))
        assert [f.name for f in files] == ["rio-001.osc", "rio-002.osc", "rio-003.osc"]
        assert [len(_read_ids(f)) for f in files] == [2, 2, 1]
        assert sorted(i for f in files for i in _read_ids(f)) == [1, 2, 3, 4, 5]
        assert not out.exists()  # only the numbered files are written

    def test_master_and_variants_with_same_ref_stay_together(self, tmp_path):
        builder = OSMRelationBuilder(tags_only=True, split=2)
        builder.relations = [
            _changed(1, "A"),
            _changed(2, "B"),
            _changed(3, "B", kind="route_master"),
            _changed(4, "B"),
            _changed(5, "C"),
        ]
        builder.write_to_file(str(tmp_path / "o.osc"))

        files = sorted(tmp_path.glob("o-*.osc"))
        by_file = [set(_read_ids(f)) for f in files]
        assert {2, 3, 4} in by_file  # group of 3 is not cut, even though split=2
        assert sorted(i for ids in by_file for i in ids) == [1, 2, 3, 4, 5]

    def test_relations_without_ref_are_not_glued_together(self, tmp_path):
        builder = OSMRelationBuilder(tags_only=True, split=1)
        builder.relations = [_changed(1, None), _changed(2, None)]
        builder.write_to_file(str(tmp_path / "o.osc"))
        assert len(list(tmp_path.glob("o-*.osc"))) == 2

    def test_without_split_a_single_file_is_written(self, tmp_path):
        builder = OSMRelationBuilder(tags_only=True)
        builder.relations = [_changed(i, str(i)) for i in range(1, 6)]
        out = tmp_path / "o.osc"
        builder.write_to_file(str(out))

        assert _read_ids(out) == [1, 2, 3, 4, 5]
        assert list(tmp_path.glob("o-*.osc")) == []

    def test_nothing_to_modify_writes_the_plain_file(self, tmp_path):
        builder = OSMRelationBuilder(tags_only=True, split=10)
        out = tmp_path / "o.osc"
        builder.write_to_file(str(out))
        assert out.exists()
        assert _read_ids(out) == []

    def test_unchanged_relations_are_not_written(self, tmp_path):
        builder = OSMRelationBuilder(tags_only=True, split=10)
        same = OSMRelation(id=7, tags={"type": "route", "ref": "7"})
        same.original_tags = same.tags.copy()
        builder.relations = [same, _changed(8, "8")]
        builder.write_to_file(str(tmp_path / "o.osc"))
        assert _read_ids(tmp_path / "o-001.osc") == [8]


class TestSplitCLI:
    def test_parse_args(self):
        assert parse_args(["-i", "a.zip", "-o", "b.osc"]).split is None
        assert parse_args(["-i", "a.zip", "-o", "b.osc", "--split", "100"]).split == 100

    def test_rejects_zero(self, tmp_path):
        feed = tmp_path / "feed.zip"
        feed.write_bytes(b"")
        assert main(["-i", str(feed), "-o", str(tmp_path / "o.osc"), "--split", "0"]) == 1

    def test_passes_option_to_converter(self, tmp_path):
        feed = tmp_path / "feed.zip"
        feed.write_bytes(b"")
        with patch("gtfstoosm.cli.convert_gtfs_to_osm") as convert:
            code = main(["-i", str(feed), "-o", str(tmp_path / "o.osc"), "--split", "50"])
        assert code == 0
        assert convert.call_args.kwargs["split"] == 50
