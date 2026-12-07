"""Catalog writes need the admin key, and the route that listed every
conversation is gone. Called directly, like the other route tests."""
import pytest
from fastapi import HTTPException

from app.admin import require_admin
from app.config import settings
from app.routes.chat import router as chat_router
from app.routes.products import router as products_router


@pytest.fixture
def admin_key(monkeypatch):
    monkeypatch.setattr(settings, "admin_api_key", "s3cret-admin-key")


async def test_correct_key_passes(admin_key):
    assert await require_admin(x_admin_key="s3cret-admin-key") is None


@pytest.mark.parametrize("sent", [None, "", "wrong", "s3cret-admin-key "])
async def test_missing_or_wrong_key_is_401(admin_key, sent):
    with pytest.raises(HTTPException) as err:
        await require_admin(x_admin_key=sent)

    assert err.value.status_code == 401


@pytest.mark.parametrize("sent", [None, "", "anything"])
async def test_writes_are_off_when_no_key_is_configured(monkeypatch, sent):
    monkeypatch.setattr(settings, "admin_api_key", "")

    with pytest.raises(HTTPException) as err:
        await require_admin(x_admin_key=sent)

    # an empty configured key must not accept an empty header
    assert err.value.status_code == 403


def test_every_product_write_route_requires_the_key():
    writes = [r for r in products_router.routes if r.methods & {"POST", "PATCH", "DELETE"}]

    assert {r.path for r in writes} == {"/products", "/products/{product_id}"}
    assert len(writes) == 3
    for route in writes:
        assert any(d.dependency is require_admin for d in route.dependencies), (route.methods, route.path)


def test_there_is_no_route_that_lists_every_conversation():
    paths = {r.path for r in chat_router.routes}

    assert "/conversations" not in paths
    assert "/conversation/{session_id}" in paths  # the per-session routes remain
