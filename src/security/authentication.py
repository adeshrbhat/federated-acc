"""
Client authentication for the federated connected-vehicle system.

This module provides a local prototype authentication layer for simulated
vehicle clients. Credentials are stored as salted PBKDF2 password hashes.
Plaintext passwords are never stored.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass


@dataclass(frozen=True)
class ClientCredential:
    """Stored authentication record for one federated client."""

    client_id: str
    salt: bytes
    password_hash: bytes


class ClientAuthenticator:
    """
    Authenticate simulated vehicle clients.

    This is an application-level authentication prototype. It is intentionally
    separate from Flower's transport security so that authentication logic
    can be tested independently.
    """

    def __init__(self, iterations: int = 600_000) -> None:
        if iterations <= 0:
            raise ValueError("iterations must be positive")

        self.iterations = iterations
        self._credentials: dict[str, ClientCredential] = {}

    def register_client(self, client_id: str, password: str) -> None:
        """Register a client using a salted PBKDF2-HMAC-SHA256 hash."""

        self._validate_client_id(client_id)
        self._validate_password(password)

        if client_id in self._credentials:
            raise ValueError(f"Client already registered: {client_id}")

        salt = secrets.token_bytes(16)

        password_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            self.iterations,
        )

        self._credentials[client_id] = ClientCredential(
            client_id=client_id,
            salt=salt,
            password_hash=password_hash,
        )

    def authenticate(self, client_id: str, password: str) -> bool:
        """Return True only when the supplied credentials are valid."""

        credential = self._credentials.get(client_id)

        if credential is None:
            return False

        candidate_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            credential.salt,
            self.iterations,
        )

        return hmac.compare_digest(
            candidate_hash,
            credential.password_hash,
        )

    def is_registered(self, client_id: str) -> bool:
        """Check whether a client identity has been registered."""

        return client_id in self._credentials

    def registered_clients(self) -> tuple[str, ...]:
        """Return registered client IDs in deterministic order."""

        return tuple(sorted(self._credentials))

    @staticmethod
    def _validate_client_id(client_id: str) -> None:
        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError("client_id must be a non-empty string")

    @staticmethod
    def _validate_password(password: str) -> None:
        if not isinstance(password, str) or len(password) < 8:
            raise ValueError(
                "password must be a string containing at least 8 characters"
            )