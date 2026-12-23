import pytest

from src.security.authentication import ClientAuthenticator


def create_authenticator() -> ClientAuthenticator:
    authenticator = ClientAuthenticator()
    authenticator.register_client("client_01", "vehicle-secret-01")
    authenticator.register_client("client_02", "vehicle-secret-02")
    return authenticator


def test_valid_credentials_are_accepted():
    authenticator = create_authenticator()

    assert authenticator.authenticate(
        "client_01",
        "vehicle-secret-01",
    )


def test_invalid_password_is_rejected():
    authenticator = create_authenticator()

    assert not authenticator.authenticate(
        "client_01",
        "wrong-password",
    )


def test_unknown_client_is_rejected():
    authenticator = create_authenticator()

    assert not authenticator.authenticate(
        "client_99",
        "vehicle-secret-99",
    )


def test_client_registration_is_unique():
    authenticator = create_authenticator()

    with pytest.raises(ValueError):
        authenticator.register_client(
            "client_01",
            "another-password",
        )


def test_short_password_is_rejected():
    authenticator = ClientAuthenticator()

    with pytest.raises(ValueError):
        authenticator.register_client(
            "client_01",
            "short",
        )


def test_registered_clients_are_available():
    authenticator = create_authenticator()

    assert authenticator.registered_clients() == (
        "client_01",
        "client_02",
    )


def test_password_is_not_stored_as_plaintext():
    authenticator = create_authenticator()

    credential = authenticator._credentials["client_01"]

    assert credential.password_hash != b"vehicle-secret-01"
    assert credential.salt