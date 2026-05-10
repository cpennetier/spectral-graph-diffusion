"""Repository-root scripts package.

The modules here are entry-point drivers for one-off analyses; they
import from :mod:`model` and friends. Marking ``scripts/`` as a
package lets ``python -m scripts.<name>`` find both ``scripts.<name>``
and the sibling ``model`` package on ``sys.path`` from the repository
root.
"""
