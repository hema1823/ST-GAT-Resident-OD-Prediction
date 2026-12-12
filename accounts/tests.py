"""Tests for authentication, registration and access control.

Run with:  python manage.py test
"""

from django.contrib.auth.models import User
from django.test import TestCase

from .models import UserProfile

PASSWORD = 'Str0ng-Passphrase-42'


class RegistrationTests(TestCase):
    """The registration form is the only unauthenticated write path."""

    def test_registration_creates_a_standard_user(self):
        response = self.client.post('/accounts/register/', {
            'username': 'reviewer',
            'email': 'reviewer@example.com',
            'password1': PASSWORD,
            'password2': PASSWORD,
        })

        self.assertRedirects(response, '/accounts/login/')
        user = User.objects.get(username='reviewer')
        self.assertFalse(user.is_staff)
        self.assertEqual(user.userprofile.role, UserProfile.ROLE_USER)

    def test_forged_role_field_cannot_grant_staff_access(self):
        """A crafted POST must not be able to escalate to administrator.

        The signup template only ever submits role=user, but a form field is
        not a security boundary — anyone can send whatever they like.
        """
        self.client.post('/accounts/register/', {
            'username': 'attacker',
            'email': 'attacker@example.com',
            'password1': PASSWORD,
            'password2': PASSWORD,
            'role': 'admin',
            'is_staff': 'true',
            'is_superuser': 'true',
        })

        user = User.objects.get(username='attacker')
        self.assertFalse(user.is_staff)
        self.assertFalse(user.is_superuser)
        self.assertEqual(user.userprofile.role, UserProfile.ROLE_USER)

    def test_weak_password_is_rejected(self):
        self.client.post('/accounts/register/', {
            'username': 'weakling',
            'email': 'weak@example.com',
            'password1': '123',
            'password2': '123',
        })
        self.assertFalse(User.objects.filter(username='weakling').exists())

    def test_mismatched_passwords_are_rejected(self):
        self.client.post('/accounts/register/', {
            'username': 'mismatch',
            'email': 'mismatch@example.com',
            'password1': PASSWORD,
            'password2': PASSWORD + 'x',
        })
        self.assertFalse(User.objects.filter(username='mismatch').exists())

    def test_duplicate_username_is_rejected(self):
        User.objects.create_user('taken', 'taken@example.com', PASSWORD)
        self.client.post('/accounts/register/', {
            'username': 'TAKEN',          # case-insensitive check
            'email': 'other@example.com',
            'password1': PASSWORD,
            'password2': PASSWORD,
        })
        self.assertEqual(User.objects.filter(username__iexact='taken').count(), 1)


class AuthenticationTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user('reviewer', 'r@example.com', PASSWORD)
        UserProfile.objects.create(user=self.user)

    def test_login_redirects_to_dashboard(self):
        response = self.client.post('/accounts/login/', {
            'username': 'reviewer', 'password': PASSWORD,
        })
        self.assertRedirects(response, '/accounts/dashboard/')

    def test_bad_credentials_do_not_authenticate(self):
        self.client.post('/accounts/login/', {
            'username': 'reviewer', 'password': 'wrong',
        })
        self.assertNotIn('_auth_user_id', self.client.session)

    def test_dashboard_requires_login(self):
        response = self.client.get('/accounts/dashboard/')
        self.assertEqual(response.status_code, 302)
        self.assertIn('/accounts/login/', response['Location'])

    def test_dashboard_renders_for_signed_in_user(self):
        self.client.force_login(self.user)
        response = self.client.get('/accounts/dashboard/')
        self.assertEqual(response.status_code, 200)
        self.assertIn('stats', response.context)

    def test_logout_ends_the_session(self):
        self.client.force_login(self.user)
        self.client.get('/accounts/logout/')
        self.assertNotIn('_auth_user_id', self.client.session)
