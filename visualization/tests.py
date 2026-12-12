"""Tests for the map and traffic-flow views.

These views read pipeline artefacts. When the pipeline has not been run the
view must degrade to a flash message and a redirect, never a traceback — a
fresh clone has no `dataset/` directory.
"""

import tempfile
from pathlib import Path

from django.contrib.auth.models import User
from django.test import TestCase, override_settings

PASSWORD = 'Str0ng-Passphrase-42'


class ArtifactHandlingTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user('reviewer', 'r@example.com', PASSWORD)
        self.client.force_login(self.user)

    def test_views_require_login(self):
        self.client.logout()
        self.assertEqual(self.client.get('/visualization/map/').status_code, 302)
        self.assertEqual(self.client.get('/visualization/traffic/').status_code, 302)
        self.assertEqual(self.client.get('/analytics/trends/').status_code, 302)

    def test_missing_artifacts_redirect_with_a_message(self):
        with tempfile.TemporaryDirectory() as empty_dir:
            with override_settings(DATASET_DIR=Path(empty_dir)):
                for route in ['/visualization/map/', '/visualization/traffic/',
                              '/analytics/trends/']:
                    with self.subTest(route=route):
                        response = self.client.get(route, follow=True)
                        # Redirected to the dashboard rather than erroring.
                        self.assertEqual(response.status_code, 200)
                        messages = list(response.context['messages'])
                        self.assertTrue(messages)
                        self.assertIn('ml_pipeline', str(messages[0]))
