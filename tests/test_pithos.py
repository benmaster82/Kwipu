"""Exercise the Pithos HTTP contract without downloading a language model."""
import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import geode_graph
from kwipu_providers import probe_pithos
from bridge import app as bridge_app
from bridge.models import PropertyGraphHealth
from kwipu_config import _validated_ollama_url


class PithosContractTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        calls = self.calls

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                calls.append((self.path, None))
                body = ({'data': [{'id': 'LFM-test'}]} if self.path == '/v1/models'
                        else {'models': [{'name': 'nomic-embed-text:latest'}]})
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append((self.path, body))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream' if body.get('stream') else 'application/json')
                self.end_headers()
                if body.get('stream'):
                    for content in ['Grounded', ' answer']:
                        chunk = {'id': 'chat-1', 'object': 'chat.completion.chunk', 'created': 1,
                                 'model': 'LFM-test', 'choices': [{'index': 0, 'delta': {'content': content}, 'finish_reason': None}]}
                        self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
                    self.wfile.write(b'data: [DONE]\n\n')
                else:
                    self.wfile.write(json.dumps({'id': 'chat-1', 'object': 'chat.completion', 'created': 1,
                        'model': 'LFM-test', 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'Grounded answer'}, 'finish_reason': 'stop'}]}).encode())

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f'http://127.0.0.1:{self.server.server_port}'

    def test_exact_model_id_required(self):
        self.assertEqual(probe_pithos('LFM-test', self.base + '/v1', 2)['status'], 'ok')
        result = probe_pithos('wrong', self.base + '/v1', 2)
        self.assertTrue(result['reachable'])
        self.assertEqual(result['status'], 'error')

    def test_bad_response_and_connection_failure(self):
        with mock.patch('kwipu_providers.request.urlopen') as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = b'{}'
            self.assertEqual(probe_pithos('LFM-test', self.base + '/v1', 2)['status'], 'error')
            urlopen.side_effect = OSError('private transport error')
            result = probe_pithos('LFM-test', self.base + '/v1', 2)
            self.assertFalse(result['reachable'])
            self.assertNotIn('private', result['detail'])

    def test_cli_requires_only_embedding_in_ollama_for_pithos(self):
        with mock.patch.multiple(geode_graph, LLM_PROVIDER='pithos', PITHOS_BASE_URL=self.base + '/v1'):
            self.assertTrue(geode_graph._check_ollama_available('LFM-test', 'nomic-embed-text', self.base, 2))
            self.assertFalse(geode_graph._check_ollama_available('missing', 'nomic-embed-text', self.base, 2))

    def test_invalid_provider_configuration_fails_early(self):
        for overrides in [
            {'KWIPU_LLM_PROVIDER': 'unknown'},
            {'KWIPU_LLM_PROVIDER': 'pithos', 'KWIPU_LLM_MODEL': '', 'KWIPU_MODEL_NAME': ''},
            {'KWIPU_LLM_PROVIDER': 'pithos', 'KWIPU_LLM_MODEL': 'LFM-test', 'KWIPU_PITHOS_TIMEOUT': '0'},
        ]:
            with self.subTest(overrides=overrides):
                result = subprocess.run([sys.executable, '-c', 'import kwipu_config'],
                    env={**os.environ, **overrides}, capture_output=True)
                self.assertNotEqual(result.returncode, 0)

    def test_remote_endpoint_rules(self):
        for url in ['http://example.test/v1', 'http://user:secret@localhost/v1', 'http://localhost/v1?secret=x']:
            with self.subTest(url=url), mock.patch.dict(os.environ, {'TEST_PITHOS_URL': url, 'TEST_INSECURE': '0'}):
                with self.assertRaises(ValueError):
                    _validated_ollama_url('TEST_PITHOS_URL', self.base, 'TEST_INSECURE')

    def test_health_checks_embedding_on_ollama_and_llm_on_pithos(self):
        config = bridge_app.config
        with mock.patch.multiple(config, LLM_PROVIDER='pithos', MODEL_NAME='LFM-test',
                OLLAMA_BASE_URL=self.base, PITHOS_BASE_URL=self.base + '/v1'), \
             mock.patch.object(bridge_app, '_check_property_graph', return_value=PropertyGraphHealth(
                 status='ok', present=True, valid=True)):
            result = bridge_app.health()
        self.assertEqual(result.status, 'ok')
        self.assertEqual([m.name for m in result.ollama.models], ['nomic-embed-text'])
        self.assertTrue(result.pithos.models[0].available)
        self.assertEqual({p for p, _ in self.calls}, {'/api/tags', '/v1/models'})

    def test_missing_pithos_model_degrades_health_even_with_ollama_ready(self):
        with mock.patch.multiple(bridge_app.config, LLM_PROVIDER='pithos', MODEL_NAME='missing',
                OLLAMA_BASE_URL=self.base, PITHOS_BASE_URL=self.base + '/v1'), \
             mock.patch.object(bridge_app, '_check_property_graph', return_value=PropertyGraphHealth(
                 status='ok', present=True, valid=True)):
            result = bridge_app.health()
        self.assertEqual(result.status, 'degraded')
        self.assertEqual(result.ollama.status, 'ok')
        self.assertEqual(result.pithos.status, 'error')

    @unittest.skipUnless(importlib.util.find_spec('llama_index.llms.openai_like'), 'optional Pithos adapter not installed')
    def test_sync_async_and_streaming_use_chat_api_embeddings_remain_ollama(self):
        from llama_index.core import Settings
        old_llm, old_embed = Settings._llm, Settings._embed_model
        self.addCleanup(setattr, Settings, '_llm', old_llm)
        self.addCleanup(setattr, Settings, '_embed_model', old_embed)
        with mock.patch.multiple(geode_graph, LLM_PROVIDER='pithos', PITHOS_BASE_URL=self.base + '/v1'):
            geode_graph._init_llm(model_name='LFM-test', base_url='http://127.0.0.1:11434')
        self.assertIsInstance(Settings.embed_model, geode_graph.OllamaEmbedding)
        self.assertEqual(Settings.embed_model.base_url, 'http://127.0.0.1:11434')
        self.assertEqual(Settings.llm.complete('Question').text, 'Grounded answer')
        self.assertEqual(asyncio.run(Settings.llm.acomplete('Question')).text, 'Grounded answer')
        self.assertEqual(''.join(r.delta for r in Settings.llm.stream_complete('Question')), 'Grounded answer')
        for path, body in self.calls:
            self.assertEqual(path, '/v1/chat/completions')
            self.assertEqual(body['model'], 'LFM-test')
            self.assertEqual(body['messages'][0]['role'], 'user')


if __name__ == '__main__':
    unittest.main()
