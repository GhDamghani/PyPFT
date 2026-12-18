Installing PyPFT as a contributor
=================================

This tutorial sets up a development copy of PyPFT, from a fresh clone to a green quality
gate. The project's coding conventions and pull-request process are described in
`CONTRIBUTING.md <https://github.com/GhDamghani/PyPFT/blob/main/CONTRIBUTING.md>`_.

Fork and clone
--------------

Fork `the repository <https://github.com/GhDamghani/PyPFT>`_ on GitHub, then clone your
fork::

   git clone https://github.com/<your-username>/PyPFT.git
   cd PyPFT

One-step setup
--------------

After installing `uv <https://docs.astral.sh/uv/>`_, one script from the repository root
does everything in the next two sections: syncs the environment, downloads the test
samples, and installs the commit hook (``-SkipSamples`` leaves the download for later).
It needs PowerShell 7 (``pwsh``), available on Windows, macOS and Linux::

   pwsh ./scripts/Install-DevEnvironment.ps1

The sections below do the same steps by hand.

Install uv and the environment
------------------------------

PyPFT's dependencies are managed with `uv <https://docs.astral.sh/uv/>`_, and the
lockfile (``uv.lock``) is committed. After installing ``uv``, create the environment,
with both runtime and development dependencies, from the repository root::

   uv sync

Some test samples are too large to keep in the repository. Download them from their
public sources into ``tests/samples/`` (the quality gate does this itself when one is
missing; ``.local_files/samples/`` keeps the downloaded sources)::

   uv run python -m pypft.samples --directory tests/samples --cache-directory .local_files/samples

Run ``uv sync`` again after every pull or branch switch, so the environment always matches
``pyproject.toml``.

Python versions and dependency floors
-------------------------------------

PyPFT supports every CPython listed in ``supported_python_versions.txt`` (currently 3.12,
3.13, and 3.14). ``.python-version`` pins the oldest of them, so ``uv sync`` develops on
Python 3.12, and pins each runtime dependency to the oldest release supported on that
interpreter, so the lower bounds PyPFT publishes are the ones the tests run against. CI
runs the quality gate on that setup, and additionally runs the tests and notebooks on
every supported interpreter, both at the floors and against the newest releases. To do the same locally,
upgrade past the floors and run the gate without re-syncing::

   uv pip install --no-config --upgrade finufft matplotlib numba llvmlite numpy opencv-python-headless scipy
   ./scripts/Invoke-QualityGate.ps1 -NoSync

Run ``uv sync`` afterwards to return to the floors.

Install the commit hooks
------------------------

Notebooks are committed stripped -- no outputs, no execution counts, no metadata, cell ids
renumbered to each cell's index -- and the test suite checks this. Work lands on a feature
branch and reaches ``develop`` by pull request; ``main`` changes only by merging
``develop``. Install the hooks that strip notebooks and refuse commits and merges on, and pushes to,
``main`` and ``develop``::

   uv run pre-commit install --hook-type pre-commit --hook-type pre-merge-commit --hook-type pre-push

The hook runs ``scripts/strip_notebook.py``, which uses only the standard library, so it
also works when the project environment is missing or out of date. To strip every
notebook by hand, drop ``--check`` (which only reports, exiting 1 if any notebook would
change)::

   python scripts/strip_notebook.py --check

Run the quality gate
--------------------

The quality gate is the same script CI runs. It runs the test
suite, the formatters and linters, the type checker, the dead-code check, the
documentation build (which executes every notebook), and the package build, stopping at
the first failure::

   ./scripts/Invoke-QualityGate.ps1

The script needs PowerShell 7 (``pwsh``), available on Windows, Linux, and macOS. The
test suite alone runs with::

   uv run pytest

Tests marked ``slow`` are skipped by default; run them with::

   uv run pytest -m slow

Build the documentation
-----------------------

Warnings fail the build::

   uv run sphinx-build -W docs docs/_build

The rendered pages land in ``docs/_build/``; open ``docs/_build/index.html`` in a browser.

Run a single notebook
---------------------

The tutorial notebooks live in ``notebooks/`` and are executed by the documentation build
and, in CI, by ``nbmake`` on every supported Python. To execute and check just one of
them::

   uv run pytest --nbmake notebooks/00_installation_and_quickstart.ipynb

To edit a notebook interactively, start Jupyter from the project environment::

   uv run jupyter notebook

A notebook that states a result from a paper cites it as ``[[1]](#ref-1) (Eq. 41)``: a
numbered link to an entry of a ``## References`` Markdown cell at the end of that
notebook. ``CONTRIBUTING.md``'s "Notebook citations" section has the full rules, which
``tests/test_notebook_citations.py`` checks.

Where the tests live
--------------------

``tests/`` mirrors the package layout of ``src/pypft/``: the tests for ``src/pypft/dht/``
live in ``tests/dht/``, and the tests for a top-level module such as
``src/pypft/geometry.py`` live directly in ``tests/`` (``tests/test_geometry.py``). Run a
single test with::

   uv run pytest tests/test_geometry.py::<test_name>
