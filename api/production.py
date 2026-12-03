"""ASGI access controls and bounded-cardinality Prometheus instrumentation."""
import hashlib
import hmac
import time
from collections import deque

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from starlette.responses import JSONResponse


class Telemetry:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter('minigpt_http_requests_total', 'Completed HTTP requests', ['route', 'status'], registry=self.registry)
        self.duration = Histogram('minigpt_http_duration_seconds', 'Full response duration including streaming', ['route'], registry=self.registry)
        self.active = Gauge('minigpt_http_active_requests', 'Active HTTP requests', registry=self.registry)
        self.tokens = Counter('minigpt_output_tokens_total', 'Generated output tokens', registry=self.registry)


class AccessMiddleware:
    def __init__(self, app, *, telemetry, keys, requests_per_minute, body_limit=1048576):
        self.app = app
        self.telemetry = telemetry
        self.keys = keys
        self.limit = requests_per_minute
        self.body_limit = body_limit
        self.windows = {}

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        start = time.perf_counter()
        status = 500
        self.telemetry.active.inc()
        async def tracked_send(message):
            nonlocal status
            if message['type'] == 'http.response.start':
                status = message['status']
            await send(message)
        async def reject(code, message, error, headers=None):
            await JSONResponse({'error': {'message': message, 'type': error, 'code': error, 'param': None}},
                               status_code=code, headers=headers)(scope, receive, tracked_send)
        try:
            public = scope['path'] in ('/health', '/health/live', '/health/ready')
            if not public and scope['method'] != 'OPTIONS':
                headers = dict(scope['headers'])
                supplied = headers.get(b'authorization', b'').decode('latin1')
                supplied = supplied[7:] if supplied.startswith('Bearer ') else ''
                if self.keys and not any(hmac.compare_digest(supplied.encode(), key.encode()) for key in self.keys):
                    return await reject(401, 'A valid Bearer API key is required', 'authentication_error', {'WWW-Authenticate': 'Bearer'})
                identity = hashlib.sha256(supplied.encode()).hexdigest() if self.keys else (scope.get('client') or ('unknown',))[0]
                if self.limit:
                    now = time.monotonic()
                    for key in list(self.windows):
                        if not self.windows[key] or self.windows[key][-1] <= now-60:
                            del self.windows[key]
                    if identity not in self.windows and len(self.windows) >= 1024:
                        return await reject(429, 'Rate limiter capacity reached', 'rate_limit_error', {'Retry-After': '60'})
                    window = self.windows.setdefault(identity, deque())
                    while window and window[0] <= now-60:
                        window.popleft()
                    if len(window) >= self.limit:
                        return await reject(429, 'Request rate exceeded', 'rate_limit_error', {'Retry-After': str(max(1, int(60-(now-window[0]))+1))})
                    window.append(now)
            if scope['method'] == 'POST':
                body = bytearray()
                while True:
                    message = await receive()
                    if message['type'] == 'http.disconnect':
                        return
                    body.extend(message.get('body', b''))
                    if len(body) > self.body_limit:
                        return await reject(413, 'Request body exceeds one MiB', 'request_too_large')
                    if not message.get('more_body', False):
                        break
                delivered = False
                original_receive = receive
                async def buffered_receive():
                    nonlocal delivered
                    if not delivered:
                        delivered = True
                        return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
                    return await original_receive()
                receive = buffered_receive
            await self.app(scope, receive, tracked_send)
        finally:
            route = getattr(scope.get('route'), 'path', 'unmatched')
            self.telemetry.requests.labels(route, str(status)).inc()
            self.telemetry.duration.labels(route).observe(time.perf_counter()-start)
            self.telemetry.active.dec()
