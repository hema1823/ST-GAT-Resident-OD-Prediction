"""Tests for CSV and PDF export, including isolation between accounts."""

from django.contrib.auth.models import User
from django.test import TestCase

from prediction.models import ODPrediction

PASSWORD = 'Str0ng-Passphrase-42'


class ExportTests(TestCase):

    def setUp(self):
        self.alice = User.objects.create_user('alice', 'a@example.com', PASSWORD)
        self.bob = User.objects.create_user('bob', 'b@example.com', PASSWORD)

        ODPrediction.objects.create(
            user=self.alice, origin_zone='Zone_01', dest_zone='All',
            predicted_flow=123.45, target_interval='2024-04-01T09:00',
        )
        ODPrediction.objects.create(
            user=self.bob, origin_zone='Zone_07', dest_zone='All',
            predicted_flow=999.99, target_interval='2024-04-01T09:00',
        )

    def test_export_requires_login(self):
        self.assertEqual(self.client.get('/reports/').status_code, 302)
        self.assertEqual(self.client.get('/reports/csv/').status_code, 302)
        self.assertEqual(self.client.get('/reports/pdf/').status_code, 302)

    def test_csv_contains_own_predictions(self):
        self.client.force_login(self.alice)
        response = self.client.get('/reports/csv/')

        self.assertEqual(response['Content-Type'], 'text/csv')
        body = response.content.decode()
        self.assertIn('Zone_01', body)
        self.assertIn('123.45', body)

    def test_csv_excludes_other_users_predictions(self):
        """One account must never be able to download another's forecasts."""
        self.client.force_login(self.alice)
        body = self.client.get('/reports/csv/').content.decode()

        self.assertNotIn('Zone_07', body)
        self.assertNotIn('999.99', body)

    def test_pdf_is_generated(self):
        self.client.force_login(self.alice)
        response = self.client.get('/reports/pdf/')

        self.assertEqual(response['Content-Type'], 'application/pdf')
        self.assertTrue(response.content.startswith(b'%PDF'))

    def test_export_page_lists_predictions(self):
        self.client.force_login(self.alice)
        response = self.client.get('/reports/')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context['predictions']), 1)
