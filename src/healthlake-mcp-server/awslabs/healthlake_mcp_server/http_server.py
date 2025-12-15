#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HTTP server entry point using Streamable HTTP transport.

This implements the MCP Streamable HTTP transport as specified at:
https://modelcontextprotocol.io/specification/draft/basic/transports#streamable-http

Key features:
- Single /mcp endpoint supporting GET, POST, and DELETE methods
- Session management with MCP-Session-Id header
- Origin validation for DNS rebinding protection
- SSE streaming for server responses
"""

import argparse
import asyncio
import contextlib
import os
import sys
from collections.abc import AsyncIterator

from loguru import logger
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Receive, Scope, Send

from .fhir_operations import HealthLakeClient
from .server import ALL_TOOLS, READ_ONLY_TOOLS, create_healthlake_server


class MCPASGIApp:
    """ASGI wrapper for the MCP session manager.

    This wraps the StreamableHTTPSessionManager to work directly as an ASGI app,
    avoiding conflicts with Starlette's response handling.
    """

    def __init__(self, session_manager: StreamableHTTPSessionManager):
        """Initialize with the session manager."""
        self.session_manager = session_manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle ASGI requests by delegating to the session manager."""
        await self.session_manager.handle_request(scope, receive, send)


# Configure logging
logger.remove()
logger.add(sys.stderr, level=os.getenv('MCP_LOG_LEVEL', 'INFO'))


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='AWS HealthLake MCP Server (HTTP)')
    parser.add_argument(
        '--readonly',
        action='store_true',
        help='Run server in read-only mode (prevents all mutating operations)',
    )
    parser.add_argument(
        '--host',
        type=str,
        default=os.getenv('MCP_HOST', '0.0.0.0'),
        help='Host to bind to (default: 0.0.0.0)',
    )
    parser.add_argument(
        '--port',
        type=int,
        default=int(os.getenv('MCP_PORT', '8080')),
        help='Port to bind to (default: 8080)',
    )
    parser.add_argument(
        '--stateless',
        action='store_true',
        help='Run in stateless mode (no session tracking between requests)',
    )
    parser.add_argument(
        '--allowed-origins',
        type=str,
        default=os.getenv('MCP_ALLOWED_ORIGINS', ''),
        help='Comma-separated list of allowed origins for CORS (empty = allow all)',
    )
    parser.add_argument(
        '--allowed-tools',
        type=str,
        default=os.getenv('MCP_ALLOWED_TOOLS', ''),
        help=f'Comma-separated list of tools to expose. Available: {", ".join(sorted(ALL_TOOLS))}',
    )
    parser.add_argument(
        '--allowed-datastores',
        type=str,
        default=os.getenv('MCP_ALLOWED_DATASTORES', ''),
        help='Comma-separated list of datastore IDs or names to allow access to',
    )
    return parser.parse_args()


async def resolve_datastore_identifiers(identifiers: set[str]) -> set[str]:
    """Resolve datastore identifiers (IDs or names) to IDs.

    Queries HealthLake to get all datastores and matches the provided
    identifiers against both datastore IDs and names.

    Args:
        identifiers: Set of datastore IDs or names to resolve

    Returns:
        Set of resolved datastore IDs

    Raises:
        ValueError: If any identifier cannot be resolved
    """
    client = HealthLakeClient()
    result = await client.list_datastores()

    datastores = result.get('DatastorePropertiesList', [])

    # Build mappings
    id_to_name: dict[str, str] = {}
    name_to_id: dict[str, str] = {}
    for ds in datastores:
        ds_id = ds.get('DatastoreId', '')
        ds_name = ds.get('DatastoreName', '')
        if ds_id:
            id_to_name[ds_id] = ds_name
            if ds_name:
                name_to_id[ds_name] = ds_id

    # Resolve identifiers
    resolved_ids: set[str] = set()
    unresolved: set[str] = set()

    for identifier in identifiers:
        if identifier in id_to_name:
            # It's an ID
            resolved_ids.add(identifier)
            logger.debug(f'Resolved datastore ID: {identifier} ({id_to_name[identifier]})')
        elif identifier in name_to_id:
            # It's a name, resolve to ID
            resolved_id = name_to_id[identifier]
            resolved_ids.add(resolved_id)
            logger.info(f'Resolved datastore name "{identifier}" to ID: {resolved_id}')
        else:
            unresolved.add(identifier)

    if unresolved:
        available = [f'{ds.get("DatastoreName", "unnamed")} ({ds.get("DatastoreId")})'
                     for ds in datastores]
        raise ValueError(
            f'Could not resolve datastore identifiers: {sorted(unresolved)}. '
            f'Available datastores: {available}'
        )

    return resolved_ids


def create_app(
    read_only: bool = False,
    stateless: bool = False,
    allowed_origins: list[str] | None = None,
    allowed_tools: set[str] | None = None,
    allowed_datastores: set[str] | None = None,
) -> Starlette:
    """Create the Starlette application with Streamable HTTP transport.

    Args:
        read_only: If True, only read operations are allowed
        stateless: If True, no session tracking between requests
        allowed_origins: List of allowed origins for security validation.
                        If None or empty, origin validation is disabled.
        allowed_tools: Set of specific tool names to expose.
                      If provided, only these tools will be available.
        allowed_datastores: Set of datastore IDs to allow access to.
                           If provided, only these datastores can be accessed.

    Returns:
        Configured Starlette application
    """
    # Create the MCP server
    mcp_server = create_healthlake_server(
        read_only=read_only,
        allowed_tools=allowed_tools,
        allowed_datastores=allowed_datastores,
    )

    # Configure transport security settings for Origin validation
    # Per spec: "Servers MUST validate the Origin header on all incoming connections
    # to prevent DNS rebinding attacks"
    security_settings = None
    if allowed_origins:
        security_settings = TransportSecuritySettings(
            allowed_origins=allowed_origins,
        )
        logger.info(f'Origin validation enabled for: {allowed_origins}')

    # Create the session manager for Streamable HTTP
    session_manager = StreamableHTTPSessionManager(
        app=mcp_server,
        stateless=stateless,
        json_response=False,  # Use SSE streaming for responses
        security_settings=security_settings,
    )

    # Wrap the session manager as an ASGI app
    mcp_asgi_app = MCPASGIApp(session_manager)

    async def health_check(request: Request) -> JSONResponse:
        """Health check endpoint for Kubernetes probes."""
        return JSONResponse({
            'status': 'healthy',
            'service': 'healthlake-mcp-server',
            'mode': 'read-only' if read_only else 'full-access',
            'transport': 'streamable-http',
        })

    async def readiness_check(request: Request) -> JSONResponse:
        """Readiness check endpoint for Kubernetes probes."""
        return JSONResponse({
            'status': 'ready',
            'service': 'healthlake-mcp-server',
        })

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        """Manage the lifecycle of the session manager."""
        async with session_manager.run():
            logger.info('Streamable HTTP session manager started')
            yield
            logger.info('Streamable HTTP session manager stopped')

    # Routes following MCP Streamable HTTP spec:
    # - /mcp: Single endpoint supporting GET, POST, DELETE (mounted as ASGI app)
    # - /health, /ready: Kubernetes probes (not part of MCP spec)
    routes = [
        Route('/health', health_check, methods=['GET']),
        Route('/ready', readiness_check, methods=['GET']),
        # MCP endpoint - mounted as ASGI app to handle responses directly
        # Supports GET, POST, DELETE per spec
        Mount('/mcp', app=mcp_asgi_app),
    ]

    return Starlette(routes=routes, lifespan=lifespan)


def main():
    """Main entry point for HTTP server."""
    import uvicorn

    args = parse_args()

    # Parse allowed origins
    allowed_origins = None
    if args.allowed_origins:
        allowed_origins = [o.strip() for o in args.allowed_origins.split(',') if o.strip()]

    # Parse allowed tools
    allowed_tools = None
    if args.allowed_tools:
        tools = {t.strip() for t in args.allowed_tools.split(',') if t.strip()}
        # Validate tool names
        invalid_tools = tools - ALL_TOOLS
        if invalid_tools:
            logger.error(f'Invalid tool names: {invalid_tools}')
            logger.error(f'Available tools: {sorted(ALL_TOOLS)}')
            sys.exit(1)
        allowed_tools = tools

    # Parse and resolve allowed datastores (can be IDs or names)
    allowed_datastores = None
    if args.allowed_datastores:
        identifiers = {d.strip() for d in args.allowed_datastores.split(',') if d.strip()}
        try:
            # Resolve names to IDs by querying HealthLake
            allowed_datastores = asyncio.run(resolve_datastore_identifiers(identifiers))
        except ValueError as e:
            logger.error(str(e))
            sys.exit(1)
        except Exception as e:
            logger.error(f'Failed to resolve datastore identifiers: {e}')
            logger.warning('Falling back to using identifiers as-is (assuming they are IDs)')
            allowed_datastores = identifiers

    # Security warning per spec
    if args.host == '0.0.0.0' and not allowed_origins:
        logger.warning(
            'Server binding to all interfaces (0.0.0.0) without Origin validation. '
            'For production, use --allowed-origins or bind to localhost (127.0.0.1). '
            'See: https://modelcontextprotocol.io/specification/draft/basic/transports#security-warning'
        )

    logger.info(f'Starting HealthLake MCP Server (Streamable HTTP) on {args.host}:{args.port}')
    logger.info(f'MCP endpoint: http://{args.host}:{args.port}/mcp')

    # Log server mode
    if args.readonly:
        logger.info('Server running in READ-ONLY mode')
    else:
        logger.info('Server running in FULL ACCESS mode')

    # Log exposed tools
    if allowed_tools:
        logger.info(f'Allowed tools ({len(allowed_tools)}): {", ".join(sorted(allowed_tools))}')
    else:
        # Show all tools based on mode
        exposed_tools = READ_ONLY_TOOLS if args.readonly else ALL_TOOLS
        logger.info(f'Exposed tools ({len(exposed_tools)}): {", ".join(sorted(exposed_tools))}')

    # Log exposed datastores
    if allowed_datastores:
        logger.info(f'Allowed datastores ({len(allowed_datastores)}): {", ".join(sorted(allowed_datastores))}')
    else:
        logger.info('Exposed datastores: all')

    if args.stateless:
        logger.info('Server running in STATELESS mode')

    app = create_app(
        read_only=args.readonly,
        stateless=args.stateless,
        allowed_origins=allowed_origins,
        allowed_tools=allowed_tools,
        allowed_datastores=allowed_datastores,
    )

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=os.getenv('MCP_LOG_LEVEL', 'info').lower(),
    )


if __name__ == '__main__':
    main()
