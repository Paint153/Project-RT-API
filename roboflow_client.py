from __future__ import annotations

import json
import os
import re
import socket
import time
import uuid
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


class RoboflowConfigurationError(ValueError):
    pass


class RoboflowUploadError(RuntimeError):
    pass


@dataclass(frozen=True)
class RoboflowSettings:
    api_key: str
    workspace: str
    project: str
    timeout_seconds: float

    @classmethod
    def from_environment(cls) -> RoboflowSettings:
        api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
        workspace = os.getenv("ROBOFLOW_WORKSPACE", "").strip()
        project = os.getenv("ROBOFLOW_PROJECT", "").strip()
        if not api_key or not workspace or not project:
            raise RoboflowConfigurationError(
                "Roboflow API key, workspace, and project must be configured"
            )
        if not re.fullmatch(r"[A-Za-z0-9_-]+", workspace) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", project
        ):
            raise RoboflowConfigurationError(
                "Roboflow workspace and project must be URL slugs"
            )
        try:
            timeout_seconds = float(os.getenv("ROBOFLOW_TIMEOUT_SECONDS", "20"))
        except ValueError as exc:
            raise RoboflowConfigurationError(
                "ROBOFLOW_TIMEOUT_SECONDS must be numeric"
            ) from exc
        if not 1 <= timeout_seconds <= 120:
            raise RoboflowConfigurationError(
                "ROBOFLOW_TIMEOUT_SECONDS must be between 1 and 120"
            )
        return cls(api_key, workspace, project, timeout_seconds)

    @property
    def project_url(self) -> str:
        return (
            "https://app.roboflow.com/"
            f"{quote(self.workspace, safe='')}/{quote(self.project, safe='')}"
        )


class RoboflowClient:
    def __init__(self, settings: RoboflowSettings):
        self.settings = settings

    @property
    def project_url(self) -> str:
        return self.settings.project_url

    def upload_image(
        self,
        content: bytes,
        filename: str,
        content_type: str,
    ) -> str:
        boundary = f"----RTDetection{uuid.uuid4().hex}"
        boundary_bytes = boundary.encode("ascii")
        body = (
            b"--"
            + boundary_bytes
            + b"\r\n"
            + (
                f'Content-Disposition: form-data; name="file"; '
                f'filename="{filename}"\r\n'
            ).encode("ascii")
            + f"Content-Type: {content_type}\r\n\r\n".encode("ascii")
            + content
            + b"\r\n--"
            + boundary_bytes
            + b"--\r\n"
        )
        query = urlencode({"name": filename, "split": "train"})
        url = (
            "https://api.roboflow.com/dataset/"
            f"{quote(self.settings.project, safe='')}/upload?{query}"
        )
        request = Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.settings.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Accept": "application/json",
            },
            method="POST",
        )

        for attempt in range(3):
            try:
                with urlopen(request, timeout=self.settings.timeout_seconds) as response:
                    result = json.loads(response.read(256 * 1024))
                if not isinstance(result, dict):
                    raise RoboflowUploadError("Roboflow returned an invalid response")
                external_id = result.get("id")
                if not isinstance(external_id, str) or not external_id:
                    raise RoboflowUploadError("Roboflow response did not contain an image ID")
                if result.get("success") is not True and result.get("duplicate") is not True:
                    raise RoboflowUploadError("Roboflow did not confirm the image upload")
                return external_id
            except HTTPError as exc:
                status_code = exc.code
                exc.close()
                if status_code == 429 or 500 <= status_code <= 599:
                    if attempt < 2:
                        time.sleep(0.5 * (2**attempt))
                        continue
                raise RoboflowUploadError(
                    f"Roboflow rejected the image (HTTP {status_code})"
                ) from None
            except (TimeoutError, socket.timeout, URLError):
                if attempt < 2:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RoboflowUploadError(
                    "Roboflow request timed out or could not connect"
                ) from None
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise RoboflowUploadError(
                    "Roboflow returned an invalid response"
                ) from None

        raise RoboflowUploadError("Roboflow upload failed")
