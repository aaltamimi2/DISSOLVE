"""DISSOLVE: a tool-using agent for solvent-based plastic separation (STRAP).

The model calls deterministic engines (thermodynamics, separation, safety, TEA/LCA,
contaminants, and the literature corpus) through one flat registry, `agent.REGISTRY`.
`corpus.py` rebuilds a literature index from your own PDFs with the recipe the served
corpus was built with.
"""

__version__ = "0.1"

#: The release identity, used wherever the program names itself: CLI banner, provenance tags, user agents, saved
#: sessions. The system prompt spells out its own name.
RELEASE = "dissolve-v12-0.1"

from .agent import BY_NAME, REGISTRY  # noqa: F401
