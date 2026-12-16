"""Equivalence checker for the Rust acquisition re-implementation (plan WP07).

The package compares outputs of the Python oracle O (plan §2.1) with outputs of
the Rust engine at the levels of plan §2:

=================  ==========================================================
module             what it checks
=================  ==========================================================
``replay``         E0: byte equality, reporting the JSON path of a difference
``project``        E1-I projection of one engine run (plan Appendix A.4)
``live``           E2: the live sidecar rule table (plan §8 L-D)
``video_equiv``    plan §6.5 video acceptance, incl. the frame-count model
``sqldump``        canonical SQLite dump (plan §8 L-A)
``parser_parity``  B7: ``json_parser`` report text parity
``ingest_dryrun``  DataJoint discovery predicates, re-implemented (plan §9.0)
=================  ==========================================================

Nothing here imports ``multi_camera.datajoint``, ``pose_pipeline``, ``PySpin`` or
``simple_pyspin``. See ``README.md``.
"""

__all__ = [
    "common",
    "ingest_dryrun",
    "live",
    "oracle_src",
    "parser_parity",
    "pixel_code",
    "project",
    "replay",
    "sqldump",
    "video_equiv",
]
