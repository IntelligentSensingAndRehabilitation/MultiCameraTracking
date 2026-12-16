"""Minimal stand-in for ``rust_acquisition.oracle.fake_pyspin`` (owned by WP02).

Used by the guards self-test only while WP02's fake does not exist yet, to prove
that a fake installed as ``sys.modules["PySpin"]`` imports under ``MCT_NO_HW=1``.
It is deliberately not a usable PySpin fake.
"""

IS_STANDIN_FAKE = True


class SpinnakerException(Exception):
    """Same name as ``PySpin.SpinnakerException``."""
