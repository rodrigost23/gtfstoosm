"""--force-conflict: existing relations written with an older version, so JOSM conflicts."""

import pytest

from gtfstoosm.cli import parse_args
from gtfstoosm.convert import OSMRelationBuilder
from gtfstoosm.osm import OSMRelation

BASE = ["--input", "in.zip", "--output", "out.osc"]


class TestVersionWritten:
    @staticmethod
    def _version(version, force):
        rel = OSMRelation(id=1, version=version, force_conflict=force)
        return rel.to_xml().split('version="')[1].split('"')[0]

    def test_the_real_version_is_written_by_default(self):
        assert self._version(5, False) == "5"

    def test_forcing_a_conflict_writes_the_version_before(self):
        assert self._version(5, True) == "4"

    def test_it_never_goes_below_one(self):
        assert self._version(2, True) == "1"
        assert self._version(1, True) == "1"


class TestFlag:
    def test_off_by_default(self):
        assert parse_args(BASE).force_conflict is False

    def test_on_with_the_flag(self):
        assert parse_args([*BASE, "--force-conflict"]).force_conflict is True

    def test_the_old_option_is_gone(self):
        with pytest.raises(SystemExit):
            parse_args([*BASE, "--merge-strategy", "conflict"])

    def test_the_builder_does_not_force_a_conflict_by_default(self):
        assert OSMRelationBuilder().force_conflict is False
        assert OSMRelationBuilder(force_conflict=True).force_conflict is True
