from __future__ import annotations


def test_import_package() -> None:
    import cta_regime

    assert cta_regime.__version__
