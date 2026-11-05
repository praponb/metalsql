import importlib.util
from pathlib import Path

import pytest

import config
from engine.db import DuckDBEngine
from examples import EXAMPLES, examples_for

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _run_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main()


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    original = config.DATA_DIR
    config.DATA_DIR = root
    try:
        _run_script("make_sample_data")
        _run_script("make_test_data")
    finally:
        config.DATA_DIR = original
    return root


def test_questions_are_unique():
    questions = [q for _, group in EXAMPLES for q in group]
    assert len(questions) == len(set(questions))


def test_matches_quoted_and_schema_qualified_names():
    assert "Number of orders by status" in examples_for(['"orders"'])
    assert "Number of orders by status" in examples_for(['"sales"."orders"'])


def test_needs_every_required_table():
    only_orders = examples_for(['"orders"'])
    assert "Top 10 customers by total revenue" not in only_orders
    assert "Top 10 customers by total revenue" in examples_for(['"orders"', '"customers"'])


def test_unknown_tables_have_no_examples():
    assert examples_for(['"something_else"']) == []


@pytest.mark.parametrize(
    "source, expected",
    [
        ("sample", 7),
        ("test/lake", 5),
        ("test/warehouse.duckdb", 4),
        ("test/crm.sqlite", 4),
        ("test/upload_me", 13),
    ],
)
def test_every_bundled_dataset_gets_its_examples(data_dir, source, expected):
    tables = DuckDBEngine(str(data_dir / source)).list_tables()
    assert len(examples_for(tables)) == expected
