from bikezones.utils.params import iter_triples, load_params, load_study_area, triple_problems, unfilled


def test_every_parameter_is_a_well_formed_triple():
    params = load_params()
    problems = [p for name, t in iter_triples(params) for p in triple_problems(name, t)]
    assert not problems, "\n".join(problems)


def test_seed_is_fixed():
    assert isinstance(load_params()["seed"], int)


def test_triple_checks_catch_bad_entries():
    assert triple_problems("x", {"low": 3, "mode": 1, "high": 2, "source": "s"})
    assert triple_problems("x", {"low": 1, "mode": 2, "high": 3, "source": ""})
    assert triple_problems("x", {"low": 1, "mode": 2, "source": "s"})
    assert not triple_problems("x", {"low": None, "mode": None, "high": None, "source": "TODO"})


def test_unfilled_lists_todo_and_null():
    params = {"a": {"low": 1, "mode": 2, "high": 3, "source": "paper"},
              "b": {"low": None, "mode": 2, "high": 3, "source": "paper"},
              "c": {"low": 1, "mode": 2, "high": 3, "source": "TODO: MiD"}}
    assert unfilled(params) == ["b", "c"]


def test_study_area_is_data_driven_with_centre_scenario():
    area = load_study_area()
    assert area["optimisation_area"]["type"] == "built_up_cells"
    assert "min_residents_plus_jobs_per_cell" in load_params()["study_area"]
    assert area["centre_scenario"]["districts"]
    assert area["crs_metric"].startswith("EPSG:")
