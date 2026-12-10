"""Search models load at startup (search.preload_models, app.main lifespan), not on the first search."""

import importlib
import sys

import pytest

import search


def test_preload_loads_both_models_and_runs_one_prediction_through_each(mocker):
    embedder, reranker = mocker.MagicMock(), mocker.MagicMock()
    mocker.patch("search.get_embedding_model", return_value=embedder)
    mocker.patch("search.get_reranker", return_value=reranker)

    search.preload_models()

    embedder.encode.assert_called_once()
    reranker.predict.assert_called_once()


@pytest.fixture
def main_module(mocker):
    mocker.patch("db.run_migrations")  # runs at import time and would need a database
    sys.modules.pop("app.main", None)
    return importlib.import_module("app.main")


async def _run_lifespan(main_module, mocker):
    mocker.patch.object(main_module, "_init_with_retry", mocker.AsyncMock())
    async with main_module.lifespan(main_module.app):
        pass


async def test_startup_preloads_the_models(main_module, mocker):
    preload = mocker.patch.object(main_module, "preload_models")
    mocker.patch.object(main_module.settings, "preload_models", True)

    await _run_lifespan(main_module, mocker)

    preload.assert_called_once()


async def test_startup_skips_the_preload_when_it_is_turned_off(main_module, mocker):
    preload = mocker.patch.object(main_module, "preload_models")
    mocker.patch.object(main_module.settings, "preload_models", False)

    await _run_lifespan(main_module, mocker)

    preload.assert_not_called()


async def test_a_failed_preload_does_not_stop_the_app_starting(main_module, mocker):
    mocker.patch.object(main_module, "preload_models", side_effect=RuntimeError("model download failed"))
    mocker.patch.object(main_module.settings, "preload_models", True)

    await _run_lifespan(main_module, mocker)  # must not raise
