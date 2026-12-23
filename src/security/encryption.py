"""
Authenticated encryption for federated model-update payloads.

This module provides AES-256-GCM encryption/decryption for serialized
federated model updates.

Security properties:
- Confidentiality: model-update contents are encrypted.
- Integrity: tampering is detected.
- Authentication: AES-GCM authenticates the ciphertext and associated data.

This is a cryptographic prototype for the project. It does not replace
production TLS/mTLS configuration for an actual connected-vehicle network.
"""

from __future__ import annotations

import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


KEY_SIZE_BYTES = 32
NONCE_SIZE_BYTES = 12


class EncryptionError(Exception):
    """Raised when encrypted payload processing fails."""


class ModelUpdateEncryptor:
    """
    AES-256-GCM encryptor for federated model-update payloads.
    """

    def __init__(self, key: bytes) -> None:
        if not isinstance(key, bytes):
            raise TypeError("key must be bytes")

        if len(key) != KEY_SIZE_BYTES:
            raise ValueError(
                f"key must be exactly {KEY_SIZE_BYTES} bytes"
            )

        self._aesgcm = AESGCM(key)

    @staticmethod
    def generate_key() -> bytes:
        """Generate a cryptographically secure 256-bit encryption key."""

        return AESGCM.generate_key(bit_length=256)

    def encrypt(
        self,
        plaintext: bytes,
        associated_data: bytes | None = None,
    ) -> bytes:
        """
        Encrypt a model-update payload.

        The returned payload contains:

            nonce || ciphertext || authentication tag
        """

        if not isinstance(plaintext, bytes):
            raise TypeError("plaintext must be bytes")

        nonce = os.urandom(NONCE_SIZE_BYTES)

        ciphertext = self._aesgcm.encrypt(
            nonce,
            plaintext,
            associated_data,
        )

        return nonce + ciphertext

    def decrypt(
        self,
        encrypted_payload: bytes,
        associated_data: bytes | None = None,
    ) -> bytes:
        """Decrypt and authenticate an encrypted model-update payload."""

        if not isinstance(encrypted_payload, bytes):
            raise TypeError("encrypted_payload must be bytes")

        minimum_size = NONCE_SIZE_BYTES + 16

        if len(encrypted_payload) < minimum_size:
            raise EncryptionError("Encrypted payload is too short")

        nonce = encrypted_payload[:NONCE_SIZE_BYTES]
        ciphertext = encrypted_payload[NONCE_SIZE_BYTES:]

        try:
            return self._aesgcm.decrypt(
                nonce,
                ciphertext,
                associated_data,
            )
        except InvalidTag as exc:
            raise EncryptionError(
                "Encrypted payload authentication failed"
            ) from exc


def encrypt_model_update(
    model_update: bytes,
    key: bytes,
    associated_data: bytes | None = None,
) -> bytes:
    """Convenience function for encrypting a serialized model update."""

    return ModelUpdateEncryptor(key).encrypt(
        model_update,
        associated_data,
    )


def decrypt_model_update(
    encrypted_payload: bytes,
    key: bytes,
    associated_data: bytes | None = None,
) -> bytes:
    """Convenience function for decrypting a model update."""

    return ModelUpdateEncryptor(key).decrypt(
        encrypted_payload,
        associated_data,
    )