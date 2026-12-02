from datetime import timedelta
from importlib import import_module
from logging import Handler

import pytest
from scverse_misc.logging import config

from scirpy._logging import logging
from scirpy.io._util import _IOLogger


@pytest.fixture
def shared_records():
    records = []

    class Recorder(Handler):
        def emit(self, record):
            records.append(record)

    handler = Recorder()
    logging.logger.addHandler(handler)
    try:
        yield records
    finally:
        logging.logger.removeHandler(handler)


def test_shared_logging_levels_and_timing(monkeypatch, shared_records):
    monkeypatch.setattr(config, "verbosity", "warning")
    logging.info("hidden progress")
    logging.debug("hidden details")
    io_logger = _IOLogger()
    io_logger.warning("fixture warning")
    io_logger.warning("fixture warning")
    assert [record.getMessage() for record in shared_records] == ["fixture warning"]

    monkeypatch.setattr(config, "verbosity", "debug")
    started = logging.info("start fixture")
    logging.hint("finish fixture", time=started)
    logging.debug("fixture details")
    assert [record.getMessage() for record in shared_records[-3:]] == [
        "start fixture",
        "finish fixture",
        "fixture details",
    ]
    assert isinstance(shared_records[-2].time_passed, timedelta)


@pytest.mark.parametrize("module", ["scirpy.io._util", "scirpy.pp._index_chains", "scirpy.tl._chain_qc"])
def test_modules_use_shared_logger(module):
    assert import_module(module).logging is logging
