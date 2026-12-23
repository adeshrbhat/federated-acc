import pytest

from src.security.encryption import (
    EncryptionError,
    ModelUpdateEncryptor,
)


def test_key_generation_produces_256_bit_key():
    key = ModelUpdateEncryptor.generate_key()

    assert isinstance(key, bytes)
    assert len(key) == 32


def test_encrypt_decrypt_round_trip():
    key = ModelUpdateEncryptor.generate_key()
    encryptor = ModelUpdateEncryptor(key)

    plaintext = b"federated model update"

    encrypted = encryptor.encrypt(plaintext)
    decrypted = encryptor.decrypt(encrypted)

    assert decrypted == plaintext


def test_ciphertext_is_different_from_plaintext():
    key = ModelUpdateEncryptor.generate_key()
    encryptor = ModelUpdateEncryptor(key)

    plaintext = b"vehicle model weights"

    encrypted = encryptor.encrypt(plaintext)

    assert encrypted != plaintext


def test_same_plaintext_produces_different_ciphertexts():
    key = ModelUpdateEncryptor.generate_key()
    encryptor = ModelUpdateEncryptor(key)

    plaintext = b"same model update"

    encrypted_1 = encryptor.encrypt(plaintext)
    encrypted_2 = encryptor.encrypt(plaintext)

    assert encrypted_1 != encrypted_2


def test_tampered_ciphertext_is_rejected():
    key = ModelUpdateEncryptor.generate_key()
    encryptor = ModelUpdateEncryptor(key)

    plaintext = b"important model update"
    encrypted = bytearray(encryptor.encrypt(plaintext))

    encrypted[-1] ^= 0x01

    with pytest.raises(EncryptionError):
        encryptor.decrypt(bytes(encrypted))


def test_wrong_key_is_rejected():
    key_1 = ModelUpdateEncryptor.generate_key()
    key_2 = ModelUpdateEncryptor.generate_key()

    encryptor_1 = ModelUpdateEncryptor(key_1)
    encryptor_2 = ModelUpdateEncryptor(key_2)

    encrypted = encryptor_1.encrypt(b"private vehicle update")

    with pytest.raises(EncryptionError):
        encryptor_2.decrypt(encrypted)


def test_associated_data_is_authenticated():
    key = ModelUpdateEncryptor.generate_key()
    encryptor = ModelUpdateEncryptor(key)

    plaintext = b"vehicle update"
    associated_data = b"client_01|round_1"

    encrypted = encryptor.encrypt(
        plaintext,
        associated_data=associated_data,
    )

    assert encryptor.decrypt(
        encrypted,
        associated_data=associated_data,
    ) == plaintext

    with pytest.raises(EncryptionError):
        encryptor.decrypt(
            encrypted,
            associated_data=b"client_02|round_1",
        )


def test_invalid_key_length_is_rejected():
    with pytest.raises(ValueError):
        ModelUpdateEncryptor(b"short-key")


def test_non_bytes_plaintext_is_rejected():
    key = ModelUpdateEncryptor.generate_key()
    encryptor = ModelUpdateEncryptor(key)

    with pytest.raises(TypeError):
        encryptor.encrypt("not bytes")