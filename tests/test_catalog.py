from bikezones.data.legacy import load_pin
from bikezones.utils.catalog import entry_problems, legacy_entries, load_catalog

# Files in the source repository without an open licence: never catalogued.
FORBIDDEN = ("venues.json", "wolfsburg_hotspots_v2.xlsx")


def test_catalog_entries_are_complete():
    catalog = load_catalog()
    assert catalog
    problems = [p for stem, entry in catalog.items() for p in entry_problems(stem, entry)]
    assert not problems, "\n".join(problems)


def test_legacy_entries_use_the_pinned_commit():
    pin = load_pin()
    for name, entry in legacy_entries().items():
        assert entry["legacy"]["repo"] == pin["repo"], name
        assert entry["legacy"]["commit"] == pin["commit"], name


def test_legacy_paths_are_unique_and_not_restricted():
    paths = [e["legacy"]["path"] for e in legacy_entries().values()]
    assert len(paths) == len(set(paths))
    assert not [p for p in paths if p.endswith(FORBIDDEN)]


def test_raw_data_is_never_committed():
    for name, entry in legacy_entries().items():
        assert entry["commit_to_git"] is False, name


def test_entry_problems_flags_missing_fields():
    assert entry_problems("x", {"name": "x", "status": "measured", "licence_verified": "yes"})
