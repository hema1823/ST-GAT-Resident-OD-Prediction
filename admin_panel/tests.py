"""Tests for the staff-only administration panel."""

from django.contrib.auth.models import User
from django.test import TestCase

from accounts.models import UserProfile

PASSWORD = 'Str0ng-Passphrase-42'

STAFF_ROUTES = [
    '/admin-panel/users/',
    '/admin-panel/data/',
    '/admin-panel/train/',
    '/admin-panel/metrics/',
    '/admin-panel/graph/',
]


class AccessControlTests(TestCase):

    def setUp(self):
        self.standard = User.objects.create_user('reviewer', 'r@example.com', PASSWORD)
        UserProfile.objects.create(user=self.standard)
        self.staff = User.objects.create_superuser('boss', 'b@example.com', PASSWORD)

    def test_anonymous_visitors_are_redirected(self):
        for route in STAFF_ROUTES:
            with self.subTest(route=route):
                self.assertEqual(self.client.get(route).status_code, 302)

    def test_standard_users_are_redirected(self):
        self.client.force_login(self.standard)
        for route in STAFF_ROUTES:
            with self.subTest(route=route):
                self.assertEqual(self.client.get(route).status_code, 302)

    def test_staff_users_are_admitted(self):
        self.client.force_login(self.staff)
        for route in STAFF_ROUTES:
            with self.subTest(route=route):
                self.assertEqual(self.client.get(route).status_code, 200)

    def test_graph_page_renders_without_pipeline_artifacts(self):
        """A fresh checkout has no graph; the page must still load."""
        self.client.force_login(self.staff)
        response = self.client.get('/admin-panel/graph/')
        self.assertEqual(response.status_code, 200)
        self.assertIn('graph_info', response.context)


class SelfProtectionTests(TestCase):
    """An administrator must not be able to lock themselves out."""

    def setUp(self):
        self.staff = User.objects.create_superuser('boss', 'b@example.com', PASSWORD)
        self.other = User.objects.create_user('colleague', 'c@example.com', PASSWORD)
        UserProfile.objects.create(user=self.other)
        self.client.force_login(self.staff)

    def test_cannot_deactivate_own_account(self):
        self.client.get(f'/admin-panel/users/toggle/{self.staff.id}/')
        self.staff.refresh_from_db()
        self.assertTrue(self.staff.is_active)

    def test_cannot_delete_own_account(self):
        self.client.get(f'/admin-panel/users/delete/{self.staff.id}/')
        self.assertTrue(User.objects.filter(pk=self.staff.pk).exists())

    def test_cannot_demote_own_account(self):
        self.client.post(f'/admin-panel/users/role/{self.staff.id}/', {'role': 'user'})
        self.staff.refresh_from_db()
        self.assertTrue(self.staff.is_staff)

    def test_can_deactivate_another_account(self):
        self.client.get(f'/admin-panel/users/toggle/{self.other.id}/')
        self.other.refresh_from_db()
        self.assertFalse(self.other.is_active)

    def test_promoting_a_user_sets_the_staff_flag(self):
        """role and is_staff must stay in step — is_staff is authoritative."""
        self.client.post(f'/admin-panel/users/role/{self.other.id}/', {'role': 'admin'})
        self.other.refresh_from_db()
        self.assertTrue(self.other.is_staff)
        self.assertEqual(self.other.userprofile.role, UserProfile.ROLE_ADMIN)
