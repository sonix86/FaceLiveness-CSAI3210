"""Create short-lived TLS credentials for the local iPhone camera page."""

import plistlib
import tempfile
from datetime import datetime, timedelta, timezone
from ipaddress import IPv4Address
from pathlib import Path
from uuid import uuid4
from xml.parsers.expat import ExpatError

from cryptography import x509
from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


def camera_credentials(directory: Path, host: IPv4Address) -> tuple[Path, Path, Path]:
    """Return the server certificate chain, server key, and iPhone trust profile."""
    if not isinstance(host, IPv4Address):
        raise TypeError('The camera TLS host must be an IPv4Address.')
    cache = directory.resolve() / str(host)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    chain = cache / "server-chain.pem"
    key = cache / "server-key.pem"
    profile = cache / "iphone-camera.mobileconfig"
    lock = cache / ".generation.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as error:
        raise RuntimeError("Camera TLS setup is in use. Close the other camera session and retry.") from error

    try:
        now = datetime.now(timezone.utc)
        if not _valid_credentials(chain, key, profile, host, now):
            chain_bytes, key_bytes, profile_bytes = _new_credentials(host, now)
            _replace(chain, chain_bytes)
            _replace(key, key_bytes)
            _replace(profile, profile_bytes)
    finally:
        lock.unlink(missing_ok=True)
    return chain, key, profile


def _valid_credentials(
    chain: Path, key: Path, profile: Path, host: IPv4Address, now: datetime
) -> bool:
    try:
        leaf, authority = x509.load_pem_x509_certificates(chain.read_bytes())
        if not all(
            certificate.not_valid_before_utc <= now < certificate.not_valid_after_utc
            for certificate in (leaf, authority)
        ):
            return False
        names = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        if names.value.get_values_for_type(x509.IPAddress) != [host]:
            return False
        leaf.verify_directly_issued_by(authority)
        server_key = serialization.load_pem_private_key(key.read_bytes(), password=None)
        if not isinstance(server_key, ec.EllipticCurvePrivateKey):
            return False
        if server_key.public_key().public_numbers() != leaf.public_key().public_numbers():
            return False
        configuration = plistlib.loads(profile.read_bytes())
        payload, = configuration["PayloadContent"]
        return (
            configuration["PayloadType"] == "Configuration"
            and payload["PayloadType"] == "com.apple.security.root"
            and payload["PayloadContent"] == authority.public_bytes(serialization.Encoding.DER)
        )
    except (
        OSError, ValueError, TypeError, KeyError, AttributeError, ExpatError,
        InvalidSignature, UnsupportedAlgorithm, plistlib.InvalidFileException, x509.ExtensionNotFound,
    ):
        return False


def _new_credentials(host: IPv4Address, now: datetime) -> tuple[bytes, bytes, bytes]:
    valid_from = now - timedelta(minutes=5)
    expires = valid_from + timedelta(days=7)
    serial = x509.random_serial_number()
    serial_suffix = f"{serial:040X}"[-8:]
    title = f"FaceLiveness Camera CA {host} {serial_suffix}"
    authority_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, title)])
    authority_key = ec.generate_private_key(ec.SECP256R1())
    authority_public_key = authority_key.public_key()
    authority = (
        x509.CertificateBuilder()
        .subject_name(authority_name)
        .issuer_name(authority_name)
        .public_key(authority_public_key)
        .serial_number(serial)
        .not_valid_before(valid_from)
        .not_valid_after(expires)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(_key_usage(is_ca=True), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(authority_public_key), critical=False)
        .sign(authority_key, hashes.SHA256())
    )
    server_key = ec.generate_private_key(ec.SECP256R1())
    server_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, str(host))])
    leaf = (
        x509.CertificateBuilder()
        .subject_name(server_name)
        .issuer_name(authority.subject)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(valid_from)
        .not_valid_after(expires)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(_key_usage(is_ca=False), critical=True)
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(host)]), critical=False)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(authority_public_key), critical=False
        )
        .sign(authority_key, hashes.SHA256())
    )
    chain_bytes = leaf.public_bytes(serialization.Encoding.PEM) + authority.public_bytes(
        serialization.Encoding.PEM
    )
    key_bytes = server_key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    return chain_bytes, key_bytes, _profile(authority, title)


def _key_usage(is_ca: bool) -> x509.KeyUsage:
    return x509.KeyUsage(
        digital_signature=not is_ca,
        content_commitment=False,
        key_encipherment=False,
        data_encipherment=False,
        key_agreement=False,
        key_cert_sign=is_ca,
        crl_sign=is_ca,
        encipher_only=None,
        decipher_only=None,
    )


def _profile(authority: x509.Certificate, title: str) -> bytes:
    profile_uuid = str(uuid4()).upper()
    identifier = f"org.csai3210.faceliveness.camera.{profile_uuid}"
    return plistlib.dumps({
        "PayloadContent": [{
            "PayloadCertificateFileName": "FaceLiveness-Camera-CA.cer",
            "PayloadContent": authority.public_bytes(serialization.Encoding.DER),
            "PayloadDisplayName": title,
            "PayloadIdentifier": f"{identifier}.root",
            "PayloadType": "com.apple.security.root",
            "PayloadUUID": str(uuid4()).upper(),
            "PayloadVersion": 1,
        }],
        "PayloadDisplayName": title,
        "PayloadIdentifier": identifier,
        "PayloadType": "Configuration",
        "PayloadUUID": profile_uuid,
        "PayloadVersion": 1,
    })


def _replace(target: Path, contents: bytes) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(contents)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
