"""Authentification par clé d'API (en-tête X-API-Key).

Chaque clé est associée, CÔTÉ SERVEUR, à un utilisateur et à un rôle
(variable API_KEYS du fichier .env). Le client ne transmet que sa clé :
il ne peut jamais choisir ni modifier son rôle.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from functools import lru_cache

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from config import settings
from retrieval.vector_store import ROLE_LEVELS

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass(frozen=True)
class User:
    """Utilisateur authentifié."""

    name: str
    role: str


def parse_api_keys(raw: str) -> dict[str, User]:
    """Lit 'cle:utilisateur:role,cle2:utilisateur2:role2'."""
    users: dict[str, User] = {}
    for entry in filter(None, (part.strip() for part in raw.split(","))):
        parts = entry.split(":")
        if len(parts) != 3 or not all(parts):
            raise ValueError(f"Entrée API_KEYS invalide (attendu cle:utilisateur:role) : {entry!r}")
        key, name, role = parts
        if role not in ROLE_LEVELS:
            raise ValueError(f"Rôle inconnu dans API_KEYS : {role!r} (rôles : {', '.join(ROLE_LEVELS)})")
        users[key] = User(name=name, role=role)
    return users


@lru_cache
def get_users() -> dict[str, User]:
    """Utilisateurs connus, lus une seule fois depuis la configuration."""
    return parse_api_keys(settings.api_keys)


def get_current_user(api_key: str | None = Security(api_key_header)) -> User:
    """Dépendance FastAPI : renvoie l'utilisateur de la clé, ou 401."""
    if api_key:
        for known_key, user in get_users().items():
            # compare_digest : comparaison en temps constant (évite les attaques par mesure du temps)
            if secrets.compare_digest(api_key, known_key):
                return user
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Clé d'API absente ou invalide (en-tête X-API-Key).",
    )
