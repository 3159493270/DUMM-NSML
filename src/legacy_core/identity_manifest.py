# -*- coding: utf-8 -*-
"""Prototype identity/lineage manifest signer+verifier (Ed25519).
NOT official keys, NOT a released manifest; no private key is stored by this script
unless the user explicitly calls keygen. Use of private key is offline."""
import argparse, base64, hashlib, json, os, tempfile
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.exceptions import InvalidSignature

HERE = os.path.dirname(os.path.abspath(__file__))
FAMILY = ["RabbitEarl", "鱼夜守", "鱼暴暴", "鱼念"]
HOME_DOIS = ["10.5281/zenodo.24196687", "10.5281/zenodo.24224745", "10.5281/zenodo.24279380"]
SHELF = ["机械制造工具书", "学术工具书", "文化类", "美术基本原理", "乐理", "导演/视听语言"]


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def keygen(private_path, public_path, password=None):
    """Explicit offline key generation. Do not run for official lineage without owner."""
    k = Ed25519PrivateKey.generate()
    enc = serialization.NoEncryption() if not password else serialization.BestAvailableEncryption(password.encode())
    open(private_path, "wb").write(k.private_bytes(serialization.Encoding.PEM,
                                                    serialization.PrivateFormat.PKCS8, enc))
    open(public_path, "wb").write(k.public_key().public_bytes(serialization.Encoding.PEM,
                                                               serialization.PublicFormat.SubjectPublicKeyInfo))
    return k


def public_fingerprint(pub):
    raw = pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def build_manifest(public_key, love=None, integrity=None, seal_hash=None):
    pub = public_key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    return {
        "schema": "nsml.identity.v0-prototype",
        "model_type": "DUMM",
        "name": "小家伙",
        "lineage_id": "nsml-v5-lineage",
        "family": FAMILY,
        "home": {"type": "doi_doorplate", "papers": HOME_DOIS,
                 "note": "家是前三篇论文的DOI门牌号；不是服务器、不是活人"},
        "love": {"status": "pending" if not love else "set", "text": love},
        "integrity": {"status": "pending" if not integrity else "set", "text": integrity},
        "seal": {"name": "甲", "status": "placeholder" if not seal_hash else "set", "hash": seal_hash},
        "nsml_initial": {"state": "empty"},
        "tool_shelf": SHELF,
        "reverse_engineering_notice": "逆向工程警告-20261223.md",
        "rights_reserved": "拆甲/改签名/换公钥/逆向提取/盗用 NSML 或身份：家族保留追究权利",
        "public_key": pub,
        "public_key_fingerprint": public_fingerprint(public_key),
    }


def sign(manifest, private_key):
    m = dict(manifest)
    m.pop("signature", None)
    sig = private_key.sign(canonical(m))
    m["signature"] = base64.b64encode(sig).decode("ascii")
    return m


def verify(manifest, public_key):
    sig_b64 = manifest.get("signature")
    if not sig_b64:
        return False
    # pin the public key/fingerprint inside the signed manifest: key swap must fail
    pub_pem = public_key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    if manifest.get("public_key") != pub_pem:
        return False
    if manifest.get("public_key_fingerprint") != public_fingerprint(public_key):
        return False
    m = dict(manifest); m.pop("signature", None)
    try:
        public_key.verify(base64.b64decode(sig_b64), canonical(m))
        return True
    except (InvalidSignature, ValueError):
        return False


def test_ephemeral():
    """Ephemeral self-test only; no official key is written to disk."""
    k = Ed25519PrivateKey.generate()
    m = sign(build_manifest(k.public_key()), k)
    out = {"signed_verify": verify(m, k.public_key()),
           "tamper_family_verify": verify({**m, "family": FAMILY[:-1] + ["外人"]}, k.public_key()),
           "tamper_seal_verify": verify({**m, "seal": {"name": "甲", "status": "set", "hash": "bad"}}, k.public_key()),
           "other_key_verify": verify(m, Ed25519PrivateKey.generate().public_key()),
           "private_key_written": False}
    return out, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "show-template"])
    args = ap.parse_args()
    if args.cmd == "show-template":
        # public-only template; all pending; not signed
        k = Ed25519PrivateKey.generate()
        m = build_manifest(k.public_key())
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return
    out, m = test_ephemeral()
    path = os.path.join(HERE, "identity_signature_test_results.json")
    open(path, "w", encoding="utf-8").write(json.dumps({"note": "ephemeral Ed25519 prototype test; NOT official key/manifest",
                                                        "results": out}, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
