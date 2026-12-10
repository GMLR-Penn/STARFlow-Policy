"""Websocket client for a starflow-policy server (``policy_server.py``).

The wire format is the one of ``benchmark/serve_starflow_robotwin.py`` (branch ``main``):
msgpack over a websocket, ndarrays as ``{"__ndarray__": True, "data": bytes, "dtype": str, "shape": [...]}``.

    server -> client   metadata, once, when the connection opens ("cameras", "action_horizon", "action_dim", ...)
    client -> server   {"images": {camera: uint8 [H, W, 3] RGB}, "prompt": str, "seed": int | None, ...}
    server -> client   {"actions": [H][D] absolute joint targets, ...}       a text frame instead is an error

Keys the server does not know (this client adds ``state``, ``step`` and ``t``, see ``client.py``) are
ignored by it; ``mock_server.py`` uses them.
"""

from __future__ import annotations

import time
from typing import Any

import msgpack
import numpy as np
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect


class PolicyError(RuntimeError):
    """The server cannot be reached, answered with an error, or returned unusable actions."""


def encode_array(array: np.ndarray) -> dict:
    array = np.ascontiguousarray(array)
    return {"__ndarray__": True, "data": array.tobytes(), "dtype": str(array.dtype), "shape": list(array.shape)}


def decode_arrays(obj: Any) -> Any:
    """Recursively turn ``{__ndarray__, data, dtype, shape}`` encodings back into ndarrays."""
    if isinstance(obj, dict):
        if "__ndarray__" in obj:
            return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape([int(s) for s in obj["shape"]])
        return {key: decode_arrays(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [decode_arrays(value) for value in obj]
    return obj


class PolicyClient:
    def __init__(self, url: str, wait: float = 0.0, timeout: float = 60.0):
        """``wait``: keep trying for this long while nothing listens yet (the server is still loading the model).

        ``timeout``: longest time one answer may take; the first query of a server can be slow.
        """
        self.url = url if "://" in url else f"ws://{url}"
        self.timeout = timeout
        deadline = time.monotonic() + wait
        while True:
            try:
                # No keep-alive pings: the server computes inside its event loop and could not answer them.
                # __enter__ only says that close() is taken care of here (websockets >= 17 asks for it).
                self.ws = connect(self.url, max_size=None, compression=None, open_timeout=10, ping_interval=None).__enter__()
                break
            except WebSocketException as exc:
                raise PolicyError(f"{self.url} is not a policy server ({exc})") from exc
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise PolicyError(f"no policy server at {self.url} ({exc})") from exc
                time.sleep(1.0)
        self.meta: dict = self._receive()

    def _receive(self) -> dict:
        try:
            reply = self.ws.recv(timeout=self.timeout)
        except TimeoutError as exc:
            self.close()  # a late answer would otherwise be read as the answer to the next query
            raise PolicyError(f"no answer from {self.url} within {self.timeout:.0f} s") from exc
        except WebSocketException as exc:
            raise PolicyError(f"connection to {self.url} lost ({exc})") from exc
        if isinstance(reply, str):
            raise PolicyError(f"server: {reply}")
        return decode_arrays(msgpack.unpackb(reply, raw=False))

    def infer(self, images: dict[str, np.ndarray], prompt: str, seed: int | None = None, **extra) -> dict:
        """One observation -> the server's answer, with ``actions`` as a finite float32 ``[H, D]`` array."""
        request = {
            "images": {name: encode_array(image) for name, image in images.items()},
            "prompt": prompt,
            "seed": None if seed is None else int(seed),
            **extra,
        }
        try:
            self.ws.send(msgpack.packb(request, use_bin_type=True))
        except WebSocketException as exc:
            raise PolicyError(f"connection to {self.url} lost ({exc})") from exc
        reply = self._receive()
        if "actions" not in reply:
            raise PolicyError(f"the answer has no actions (keys: {sorted(reply)})")
        actions = np.asarray(reply["actions"], dtype=np.float32)
        if actions.ndim != 2 or not len(actions) or not np.isfinite(actions).all():
            raise PolicyError(f"unusable actions: shape {actions.shape}, finite: {bool(np.isfinite(actions).all())}")
        reply["actions"] = actions
        return reply

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:
            pass
