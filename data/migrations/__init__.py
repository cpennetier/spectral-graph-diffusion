"""Forward-only schema migrations between Arrow corpus versions.

Per `docs/DESIGN.md` §Corpus design, each major-version bump ships a script
``v<from_major>_to_v<to_major>.py`` exporting:

.. code-block:: python

    def migrate(table: pa.Table, source_metadata: dict[bytes, bytes]) -> pa.Table:
        \"\"\"Convert v<from> to v<to>, preserving row order.\"\"\"

There are zero migrations at v1.0; this directory exists so the next
ADR has a destination and so :func:`data.io.read_arrow`'s rejection
test (``tests/test_data_io.py::test_read_arrow_rejects_v0_9``) can
contrast against an absent migration.
"""
