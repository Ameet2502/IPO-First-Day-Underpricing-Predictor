"""Make an API key. Give the key to the caller; put only the hash on the server."""
import hashlib
import secrets

if __name__ == "__main__":
    key = "ipo_" + secrets.token_urlsafe(32)
    print("Key (shown once, give it to the caller):", key)
    print("Hash (put this in IPO_API_KEYS):       ", hashlib.sha256(key.encode()).hexdigest())
