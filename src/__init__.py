# Ce fichier vide permet à Python de reconnaître "src" comme un package,
# afin de pouvoir écrire "from src.retrieval import hybrid_search" etc.

# Contournement du blocage de la DLL grpc par « Application Control » sous
# Windows (Smart App Control / WDAC) : doit s'exécuter AVANT tout
# `import chromadb`. Sans effet si grpc se charge normalement. Voir
# src/_grpc_shim.py pour le détail.
from src import _grpc_shim  # noqa: F401
