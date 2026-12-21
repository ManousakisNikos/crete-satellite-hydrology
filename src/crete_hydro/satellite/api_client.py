import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]

TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu"
    "/auth/realms/CDSE/protocol/openid-connect/token"
)

PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"

RETRY_STATUS = {429, 500, 502, 503, 504}


class SentinelHubClient:
    def __init__(self):
        load_dotenv(ROOT / ".env")

        self.client_id = os.getenv("CDSE_CLIENT_ID", "").strip()
        self.client_secret = os.getenv("CDSE_CLIENT_SECRET", "").strip()

        if not self.client_id or not self.client_secret:
            raise ValueError("Missing Copernicus OAuth credentials")

        self.session = requests.Session()
        self._token = None
        self._expires_at = 0

        self.max_attempts = 5
        self.max_retry_wait = 120

    def retry_delay(self, url, response, attempt):
        delay = 2 ** (attempt + 1)

        if response is None:
            return delay

        header = response.headers.get("Retry-After")

        if not header:
            return delay

        try:
            wait = float(header)

            if url == PROCESS_URL and response.status_code == 429:
                wait /= 1000

        except ValueError:
            try:
                wait = (
                    parsedate_to_datetime(header)
                    - datetime.now(timezone.utc)
                ).total_seconds()

            except (ValueError, TypeError, OverflowError):
                return delay

        return max(delay, wait)

    def post_with_retry(self, url, **kwargs):
        for attempt in range(self.max_attempts):
            try:
                response = self.session.post(url, **kwargs)

            except (requests.ConnectionError, requests.Timeout):
                if attempt == self.max_attempts - 1:
                    raise

                delay = self.retry_delay(url, None, attempt)

                print(
                    f"Connection error. Retry in {delay:.1f}s",
                    flush=True
                )

                time.sleep(delay)
                continue

            if response.status_code not in RETRY_STATUS:
                return response

            delay = self.retry_delay(url, response, attempt)

            if (
                attempt == self.max_attempts - 1
                or delay > self.max_retry_wait
            ):
                response.raise_for_status()

            print(
                f"HTTP {response.status_code}. Retry in {delay:.1f}s",
                flush=True
            )

            response.close()
            time.sleep(delay)

        raise RuntimeError("Maximum API attempts exceeded")

    def get_access_token(self):
        if self._token and time.monotonic() < self._expires_at:
            return self._token

        response = self.post_with_retry(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": self.client_id,
                "client_secret": self.client_secret
            },
            timeout=60
        )

        response.raise_for_status()

        data = response.json()

        self._token = data["access_token"]

        expires_in = int(data.get("expires_in", 300))

        self._expires_at = (
            time.monotonic() + max(expires_in - 60, 0)
        )

        return self._token

    def process(self, payload, accept="image/tiff", timeout=120):
        headers = {
            "Authorization": f"Bearer {self.get_access_token()}",
            "Accept": accept
        }

        response = self.post_with_retry(
            PROCESS_URL,
            headers=headers,
            json=payload,
            timeout=timeout
        )

        if response.status_code == 401:
            response.close()
            self._token = None

            headers["Authorization"] = (
                f"Bearer {self.get_access_token()}"
            )

            response = self.post_with_retry(
                PROCESS_URL,
                headers=headers,
                json=payload,
                timeout=timeout
            )

        response.raise_for_status()

        return response.content

    def close(self):
        self.session.close()
