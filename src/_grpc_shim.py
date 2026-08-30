"""
src/_grpc_shim.py
===================
CONTOURNEMENT « Application Control » (Windows) pour l'import de ChromaDB.

Symptôme
--------
Sur certaines machines Windows 11, la fonctionnalité « Smart App Control »
(ou une stratégie WDAC d'entreprise) bloque le chargement de la DLL native
de grpcio (`cygrpc`). Or ChromaDB importe SANS CONDITION l'exporteur
OpenTelemetry OTLP/gRPC au moment du `import chromadb` :

    chromadb/telemetry/opentelemetry/__init__.py
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter
            import OTLPSpanExporter

Résultat : tout le projet plante au démarrage avec

    ImportError: DLL load failed while importing cygrpc:
    An Application Control policy has blocked this file.

Pourquoi on peut neutraliser cet import sans risque
--------------------------------------------------
`OTLPSpanExporter` n'est JAMAIS instancié tant que la télémétrie OTLP n'est
pas explicitement configurée : par défaut la granularité vaut "none" et
`otel_init()` retourne immédiatement. Seul l'IMPORT pose problème.

Ce module installe donc, UNIQUEMENT si le vrai module est inchargeable, un
stub minimal dans `sys.modules` pour que `import chromadb` aboutisse. Sur
une machine où grpc se charge normalement, ce module ne fait STRICTEMENT
rien. Importez-le avant tout `import chromadb` (c'est fait dans
`src/__init__.py` et dans `config.py`).
"""

import sys
import types

_TARGET = "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"


def _install() -> None:
    if _TARGET in sys.modules:
        return
    try:
        __import__(_TARGET)
        return  # grpc se charge très bien : ne rien faire.
    except Exception:
        pass  # typiquement ImportError "Application Control policy" sur cygrpc.

    class _BlockedOTLPSpanExporter:  # noqa: N801
        """Remplace OTLPSpanExporter quand grpc est bloqué par l'OS."""

        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "Export OpenTelemetry OTLP/gRPC indisponible : la DLL native de "
                "grpc est bloquée par une stratégie de contrôle d'application "
                "(Windows Smart App Control / WDAC). La télémétrie OTLP ne peut "
                "pas être activée sur cette machine ; le reste du projet "
                "fonctionne normalement."
            )

    stub = types.ModuleType(_TARGET)
    stub.OTLPSpanExporter = _BlockedOTLPSpanExporter
    stub.__doc__ = "Stub installé par src/_grpc_shim.py (grpc bloqué par l'OS)."
    sys.modules[_TARGET] = stub


_install()
