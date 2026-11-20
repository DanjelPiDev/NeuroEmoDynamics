"""WebSocket broadcast server for Unreal Engine clients.

UE's built-in WebSockets module only provides a client, so Python acts as the
server and UE connects to it.
"""

import json
import logging
import threading

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

log = logging.getLogger(__name__)


class WebSocketBroadcaster:
    def __init__(self, host="127.0.0.1", port=8765, on_connect=None, on_message=None):
        self.host = host
        self.port = port
        self.on_connect = on_connect  # callable(send_fn) for the initial sync
        self.on_message = on_message  # callable(text) for messages sent by Unreal
        self._clients = set()
        self._lock = threading.Lock()
        self._server = None
        self._thread = None

    def start(self):
        # compression=None: UE's libwebsockets client does not negotiate deflate reliably.
        self._server = serve(self._handle, self.host, self.port, compression=None)
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="ned-ws-server", daemon=True
        )
        self._thread.start()

    def _handle(self, connection):
        peer = connection.remote_address  # unavailable once the socket is closed
        with self._lock:
            self._clients.add(connection)
        log.info("Unreal client connected: %s", peer)
        try:
            if self.on_connect is not None:
                self.on_connect(lambda message: self._send_one(connection, message))
            # Keep reading even without a handler so pings and close frames are processed.
            for message in connection:
                if self.on_message is not None and isinstance(message, str):
                    self.on_message(message)
        except ConnectionClosed:
            pass
        finally:
            with self._lock:
                self._clients.discard(connection)
            log.info("Unreal client disconnected: %s", peer)

    def _send_one(self, connection, message):
        text = message if isinstance(message, str) else json.dumps(message, ensure_ascii=False)
        with self._lock:
            try:
                connection.send(text)
            except ConnectionClosed:
                self._clients.discard(connection)

    def broadcast(self, message):
        text = message if isinstance(message, str) else json.dumps(message, ensure_ascii=False)
        with self._lock:
            for connection in list(self._clients):
                try:
                    connection.send(text)
                except ConnectionClosed:
                    self._clients.discard(connection)

    @property
    def client_count(self):
        with self._lock:
            return len(self._clients)

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
