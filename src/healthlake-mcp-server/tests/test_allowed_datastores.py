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

"""Tests for allowed_datastores functionality in the server."""

import pytest
from unittest.mock import patch, Mock, AsyncMock

from awslabs.healthlake_mcp_server.server import (
    DatastoreAccessError,
    ToolHandler,
    create_healthlake_server,
)


class TestDatastoreAccessError:
    """Test the DatastoreAccessError exception."""

    def test_datastore_access_error_message(self):
        """Test DatastoreAccessError has correct message."""
        error = DatastoreAccessError('Access denied to datastore xyz')
        assert str(error) == 'Access denied to datastore xyz'


class TestToolHandlerAllowedDatastores:
    """Test ToolHandler with allowed_datastores parameter."""

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    def test_allowed_datastores_stored(self, mock_client):
        """Test that allowed_datastores is stored on handler."""
        allowed = {'datastore1', 'datastore2'}
        handler = ToolHandler(mock_client.return_value, allowed_datastores=allowed)

        assert handler.allowed_datastores == allowed

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    def test_allowed_datastores_none_by_default(self, mock_client):
        """Test that allowed_datastores is None by default."""
        handler = ToolHandler(mock_client.return_value)

        assert handler.allowed_datastores is None

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    def test_validate_datastore_access_allowed(self, mock_client):
        """Test validation passes for allowed datastore."""
        allowed = {'datastore1', 'datastore2'}
        handler = ToolHandler(mock_client.return_value, allowed_datastores=allowed)

        # Should not raise
        handler._validate_datastore_access('datastore1')
        handler._validate_datastore_access('datastore2')

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    def test_validate_datastore_access_denied(self, mock_client):
        """Test validation raises for disallowed datastore."""
        allowed = {'datastore1'}
        handler = ToolHandler(mock_client.return_value, allowed_datastores=allowed)

        with pytest.raises(DatastoreAccessError) as exc_info:
            handler._validate_datastore_access('datastore2')

        assert 'datastore2' in str(exc_info.value)
        assert 'not allowed' in str(exc_info.value)

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    def test_validate_datastore_access_no_filter(self, mock_client):
        """Test validation passes when no filter is set."""
        handler = ToolHandler(mock_client.return_value, allowed_datastores=None)

        # Should not raise for any datastore
        handler._validate_datastore_access('any_datastore')
        handler._validate_datastore_access('another_datastore')


class TestListDatastoresFiltering:
    """Test list_datastores filtering by allowed_datastores."""

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    async def test_list_datastores_filtered(self, mock_client):
        """Test that list_datastores filters to allowed datastores."""
        allowed = {'ds1', 'ds2'}
        handler = ToolHandler(mock_client.return_value, allowed_datastores=allowed)

        # Mock the client response with multiple datastores
        mock_client.return_value.list_datastores = AsyncMock(return_value={
            'DatastorePropertiesList': [
                {'DatastoreId': 'ds1', 'DatastoreName': 'Store 1'},
                {'DatastoreId': 'ds2', 'DatastoreName': 'Store 2'},
                {'DatastoreId': 'ds3', 'DatastoreName': 'Store 3'},
            ]
        })

        result = await handler._handle_list_datastores({})

        # Should only contain allowed datastores
        assert len(result['DatastorePropertiesList']) == 2
        ds_ids = {ds['DatastoreId'] for ds in result['DatastorePropertiesList']}
        assert ds_ids == {'ds1', 'ds2'}

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    async def test_list_datastores_no_filter(self, mock_client):
        """Test that list_datastores returns all when no filter set."""
        handler = ToolHandler(mock_client.return_value, allowed_datastores=None)

        mock_client.return_value.list_datastores = AsyncMock(return_value={
            'DatastorePropertiesList': [
                {'DatastoreId': 'ds1', 'DatastoreName': 'Store 1'},
                {'DatastoreId': 'ds2', 'DatastoreName': 'Store 2'},
            ]
        })

        result = await handler._handle_list_datastores({})

        assert len(result['DatastorePropertiesList']) == 2


class TestDatastoreAccessInToolHandlers:
    """Test that tool handlers validate datastore access."""

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    async def test_get_datastore_checks_access(self, mock_client):
        """Test get_datastore_details validates access."""
        allowed = {'allowed_ds'}
        handler = ToolHandler(mock_client.return_value, allowed_datastores=allowed)

        with pytest.raises(DatastoreAccessError):
            await handler._handle_get_datastore({
                'datastore_id': '12345678901234567890123456789012'  # Not in allowed
            })

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    async def test_read_resource_checks_access(self, mock_client):
        """Test read_fhir_resource validates access."""
        allowed = {'allowed_ds'}
        handler = ToolHandler(mock_client.return_value, allowed_datastores=allowed)

        with pytest.raises(DatastoreAccessError):
            await handler._handle_read({
                'datastore_id': '12345678901234567890123456789012',
                'resource_type': 'Patient',
                'resource_id': 'test-id',
            })

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    async def test_search_resources_checks_access(self, mock_client):
        """Test search_fhir_resources validates access."""
        allowed = {'allowed_ds'}
        handler = ToolHandler(mock_client.return_value, allowed_datastores=allowed)

        with pytest.raises(DatastoreAccessError):
            await handler._handle_search({
                'datastore_id': '12345678901234567890123456789012',
                'resource_type': 'Patient',
            })

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    async def test_create_resource_checks_access(self, mock_client):
        """Test create_fhir_resource validates access."""
        allowed = {'allowed_ds'}
        handler = ToolHandler(mock_client.return_value, allowed_datastores=allowed)

        with pytest.raises(DatastoreAccessError):
            await handler._handle_create({
                'datastore_id': '12345678901234567890123456789012',
                'resource_type': 'Patient',
                'resource_data': {'resourceType': 'Patient'},
            })


class TestServerCreationWithAllowedDatastores:
    """Test server creation with allowed_datastores parameter."""

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    def test_create_server_with_allowed_datastores(self, mock_client):
        """Test creating server with allowed_datastores."""
        allowed = {'datastore1', 'datastore2'}
        server = create_healthlake_server(allowed_datastores=allowed)
        assert server is not None

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    def test_create_server_allowed_datastores_none(self, mock_client):
        """Test creating server with allowed_datastores=None (all datastores)."""
        server = create_healthlake_server(allowed_datastores=None)
        assert server is not None

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    def test_create_server_combined_filters(self, mock_client):
        """Test creating server with both tool and datastore filters."""
        allowed_tools = {'read_fhir_resource', 'search_fhir_resources'}
        allowed_datastores = {'datastore1'}
        server = create_healthlake_server(
            allowed_tools=allowed_tools,
            allowed_datastores=allowed_datastores,
        )
        assert server is not None


class TestAllowedDatastoresWithReadOnly:
    """Test allowed_datastores combined with read-only mode."""

    @patch('awslabs.healthlake_mcp_server.server.HealthLakeClient')
    def test_readonly_with_datastores(self, mock_client):
        """Test read-only mode combined with datastore filtering."""
        allowed = {'datastore1'}
        handler = ToolHandler(
            mock_client.return_value,
            read_only=True,
            allowed_datastores=allowed,
        )

        assert handler.read_only is True
        assert handler.allowed_datastores == allowed


class TestHttpServerDatastoreArgs:
    """Test HTTP server datastore arguments."""

    def test_parse_args_allowed_datastores(self):
        """Test parsing --allowed-datastores argument."""
        import sys
        from unittest.mock import patch
        from awslabs.healthlake_mcp_server.http_server import parse_args

        with patch.object(
            sys, 'argv', ['test', '--allowed-datastores', 'ds1,ds2,ds3']
        ):
            args = parse_args()
            assert args.allowed_datastores == 'ds1,ds2,ds3'

