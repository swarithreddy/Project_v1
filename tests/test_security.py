"""Security tests verifying SSRF, private IP, metadata IP, and scheme blocking."""

import unittest

from backend.security.ssrf import SSRFBlockedError, validate_url_safety


class TestSSRFSecurity(unittest.TestCase):
    def test_blocks_unsafe_schemes(self) -> None:
        for bad in ["file:///etc/passwd", "javascript:alert(1)", "ftp://example.com/a", "gopher://127.0.0.1"]:
            with self.assertRaises(SSRFBlockedError):
                validate_url_safety(bad, resolve_dns=False)

    def test_blocks_loopback_and_localhost(self) -> None:
        for bad in ["http://127.0.0.1/admin", "http://localhost:8000", "http://[::1]/secret", "http://0.0.0.0/"]:
            with self.assertRaises(SSRFBlockedError):
                validate_url_safety(bad, resolve_dns=False)

    def test_blocks_private_and_cloud_metadata_ips(self) -> None:
        for bad in [
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://172.16.0.5/db",
            "http://192.168.1.1/router",
        ]:
            with self.assertRaises(SSRFBlockedError):
                validate_url_safety(bad, resolve_dns=False)

    def test_allows_public_ip_literal(self) -> None:
        res = validate_url_safety("https://1.1.1.1/", resolve_dns=False)
        self.assertEqual(res["hostname"], "1.1.1.1")


if __name__ == "__main__":
    unittest.main()
