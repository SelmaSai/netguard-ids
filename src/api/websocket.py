"""
NetGuard IDS — WebSocket Manager
Manages all active WebSocket connections and broadcasts real-time
alert + metric messages to connected dashboard clients.

Supports:
  - Multiple concurrent client connections
  - Per-client subscriptions (alert, metric, all)
  - Heartbeat ping/pong to detect stale connections
  - Graceful disconnect handling
  - Message queuing for slow clients
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Set
from fastapi import WebSocket, WebSocketDisconnect

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────
# Client session
# ─────────────────────────────────────────────

@dataclass
class WSClient:
    """Represents a single connected WebSocket client."""
    websocket: WebSocket
    client_id: str
    connected_at: float = field(default_factory=time.time)
    subscriptions: Set[str] = field(default_factory=lambda: {"alert", "metric"})
    last_ping: float = field(default_factory=time.time)
    message_count: int = 0
    send_queue: asyncio.Queue = field(
        default_factory=lambda: asyncio.Queue(maxsize=200)
    )

    @property
    def uptime_sec(self) -> float:
        return time.time() - self.connected_at

    @property
    def is_subscribed_to(self) -> Set[str]:
        return self.subscriptions


# ═══════════════════════════════════════════════════════════════
# Connection Manager
# ═══════════════════════════════════════════════════════════════

class WebSocketManager:
    """
    Manages a pool of WebSocket connections and broadcasts messages.

    Usage in FastAPI:
        ws_manager = WebSocketManager()

        @app.websocket("/ws/stream")
        async def ws_endpoint(websocket: WebSocket):
            await ws_manager.connect(websocket)
            try:
                await ws_manager.handle_client(websocket)
            finally:
                ws_manager.disconnect(websocket)

    Broadcast from anywhere:
        await ws_manager.broadcast_alert(alert.to_dict())
        await ws_manager.broadcast_metric(metrics_dict)
    """

    def __init__(self, heartbeat_interval: float = 30.0):
        self._clients: Dict[str, WSClient] = {}
        self._lock = asyncio.Lock()
        self._heartbeat_interval = heartbeat_interval
        self._heartbeat_task: Optional[asyncio.Task] = None

        # Counters
        self._total_connected: int = 0
        self._total_messages_sent: int = 0
        self._total_errors: int = 0

    # ─────────────────────────────────────────
    # Connection lifecycle
    # ─────────────────────────────────────────

    async def connect(self, websocket: WebSocket) -> WSClient:
        """Accept and register a new WebSocket connection."""
        await websocket.accept()

        self._total_connected += 1
        client_id = f"ws-{self._total_connected:04d}-{int(time.time())}"

        client = WSClient(
            websocket=websocket,
            client_id=client_id,
        )

        async with self._lock:
            self._clients[client_id] = client

        logger.info(
            f"WebSocket connected: {client_id} | "
            f"total_active={len(self._clients)}"
        )

        # Send welcome message
        await self._send_to_client(client, {
            "type": "connected",
            "payload": {
                "client_id": client_id,
                "subscriptions": list(client.subscriptions),
                "server_time": time.time(),
            }
        })

        return client

    def disconnect(self, websocket: WebSocket) -> None:
        """Remove a client by its WebSocket object."""
        client_id = self._find_client_id(websocket)
        if client_id:
            async def _remove():
                async with self._lock:
                    self._clients.pop(client_id, None)
            # Schedule removal (can't await in sync context)
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.ensure_future(_remove())
                else:
                    self._clients.pop(client_id, None)
            except RuntimeError:
                self._clients.pop(client_id, None)

            logger.info(
                f"WebSocket disconnected: {client_id} | "
                f"remaining={len(self._clients)}"
            )

    async def handle_client(self, websocket: WebSocket) -> None:
        """
        Main client message loop. Handles incoming client messages:
          - ping → pong
          - subscribe/unsubscribe to message types
        """
        client_id = self._find_client_id(websocket)
        if not client_id:
            return

        client = self._clients.get(client_id)
        if not client:
            return

        try:
            while True:
                # Receive with timeout for heartbeat
                try:
                    data = await asyncio.wait_for(
                        websocket.receive_text(),
                        timeout=self._heartbeat_interval + 5,
                    )
                    await self._handle_message(client, data)
                except asyncio.TimeoutError:
                    # Client inactive — send ping
                    await self._ping_client(client)

        except WebSocketDisconnect:
            logger.debug(f"Client {client_id} disconnected normally")
        except Exception as e:
            logger.debug(f"Client {client_id} error: {e}")
        finally:
            self.disconnect(websocket)

    async def _handle_message(self, client: WSClient, raw: str) -> None:
        """Process a message received from a client."""
        try:
            msg = json.loads(raw)
            msg_type = msg.get("type", "")

            if msg_type == "ping":
                await self._send_to_client(client, {
                    "type": "pong",
                    "payload": {"ts": time.time()}
                })
                client.last_ping = time.time()

            elif msg_type == "subscribe":
                topics = msg.get("topics", [])
                client.subscriptions.update(topics)
                await self._send_to_client(client, {
                    "type": "subscribed",
                    "payload": {"subscriptions": list(client.subscriptions)}
                })

            elif msg_type == "unsubscribe":
                topics = msg.get("topics", [])
                client.subscriptions -= set(topics)

            elif msg_type == "get_status":
                await self._send_to_client(client, {
                    "type": "status",
                    "payload": self.status(),
                })

        except json.JSONDecodeError:
            await self._send_to_client(client, {
                "type": "error",
                "payload": {"message": "Invalid JSON"}
            })

    async def _ping_client(self, client: WSClient) -> None:
        """Send a ping to check client liveness."""
        try:
            await self._send_to_client(client, {
                "type": "ping",
                "payload": {"ts": time.time()}
            })
        except Exception:
            self.disconnect(client.websocket)

    # ─────────────────────────────────────────
    # Broadcasting
    # ─────────────────────────────────────────

    async def broadcast(self, message: str) -> int:
        """
        Broadcast a raw JSON string to all connected clients.
        Returns the number of clients successfully reached.
        """
        if not self._clients:
            return 0

        async with self._lock:
            clients = list(self._clients.values())

        sent = 0
        dead_ids = []

        for client in clients:
            try:
                await asyncio.wait_for(
                    client.websocket.send_text(message),
                    timeout=2.0,
                )
                client.message_count += 1
                self._total_messages_sent += 1
                sent += 1
            except asyncio.TimeoutError:
                logger.debug(f"Client {client.client_id} send timeout")
                dead_ids.append(client.client_id)
            except Exception:
                dead_ids.append(client.client_id)
                self._total_errors += 1

        # Prune dead connections
        if dead_ids:
            async with self._lock:
                for cid in dead_ids:
                    self._clients.pop(cid, None)
            logger.debug(f"Pruned {len(dead_ids)} dead WebSocket connections")

        return sent

    async def broadcast_alert(self, alert_dict: Dict) -> int:
        """Broadcast an alert to clients subscribed to 'alert' topic."""
        message = json.dumps({
            "type": "alert",
            "payload": alert_dict,
            "ts": time.time(),
        }, default=str)

        # Filter to subscribers only
        return await self._broadcast_to_subscribed("alert", message)

    async def broadcast_metric(self, metric_dict: Dict) -> int:
        """Broadcast a metric snapshot to clients subscribed to 'metric' topic."""
        message = json.dumps({
            "type": "metric",
            "payload": metric_dict,
            "ts": time.time(),
        }, default=str)

        return await self._broadcast_to_subscribed("metric", message)

    async def _broadcast_to_subscribed(self, topic: str, message: str) -> int:
        """Broadcast to clients that subscribed to a specific topic."""
        async with self._lock:
            clients = [
                c for c in self._clients.values()
                if topic in c.subscriptions
            ]

        if not clients:
            return 0

        sent = 0
        dead_ids = []
        for client in clients:
            try:
                await asyncio.wait_for(
                    client.websocket.send_text(message),
                    timeout=2.0,
                )
                client.message_count += 1
                self._total_messages_sent += 1
                sent += 1
            except Exception:
                dead_ids.append(client.client_id)

        if dead_ids:
            async with self._lock:
                for cid in dead_ids:
                    self._clients.pop(cid, None)

        return sent

    async def send_to_client(self, client_id: str, payload: Dict) -> bool:
        """Send a message to a specific client by ID."""
        client = self._clients.get(client_id)
        if not client:
            return False
        try:
            await self._send_to_client(client, payload)
            return True
        except Exception:
            return False

    async def _send_to_client(self, client: WSClient, payload: Dict) -> None:
        """Low-level send to a single client."""
        message = json.dumps(payload, default=str)
        await client.websocket.send_text(message)
        client.message_count += 1
        self._total_messages_sent += 1

    # ─────────────────────────────────────────
    # Heartbeat background task
    # ─────────────────────────────────────────

    async def start_heartbeat(self) -> None:
        """Start periodic heartbeat task. Call from FastAPI startup."""
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        logger.info(
            f"WebSocket heartbeat started | "
            f"interval={self._heartbeat_interval}s"
        )

    async def stop_heartbeat(self) -> None:
        """Stop heartbeat task. Call from FastAPI shutdown."""
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass

    async def _heartbeat_loop(self) -> None:
        """Periodically send pings and prune stale connections."""
        while True:
            await asyncio.sleep(self._heartbeat_interval)
            if not self._clients:
                continue

            async with self._lock:
                clients = list(self._clients.values())

            stale_cutoff = time.time() - self._heartbeat_interval * 3
            for client in clients:
                if client.last_ping < stale_cutoff:
                    logger.debug(
                        f"Stale WebSocket client: {client.client_id} "
                        f"(last ping: {client.uptime_sec:.0f}s ago)"
                    )
                    self.disconnect(client.websocket)
                else:
                    await self._ping_client(client)

    # ─────────────────────────────────────────
    # Status
    # ─────────────────────────────────────────

    def _find_client_id(self, websocket: WebSocket) -> Optional[str]:
        for cid, client in self._clients.items():
            if client.websocket is websocket:
                return cid
        return None

    @property
    def active_connections(self) -> int:
        return len(self._clients)

    def status(self) -> Dict:
        return {
            "active_connections":   self.active_connections,
            "total_connected":      self._total_connected,
            "total_messages_sent":  self._total_messages_sent,
            "total_errors":         self._total_errors,
        }

    def __repr__(self) -> str:
        return (
            f"WebSocketManager("
            f"active={self.active_connections}, "
            f"total_sent={self._total_messages_sent})"
        )


# ─────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────
_ws_manager: Optional[WebSocketManager] = None


def get_ws_manager() -> WebSocketManager:
    """Get the global WebSocketManager singleton."""
    global _ws_manager
    if _ws_manager is None:
        _ws_manager = WebSocketManager()
    return _ws_manager
