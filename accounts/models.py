"""User profile extending Django's built-in auth model.

Rather than replacing `django.contrib.auth.models.User`, a one-to-one profile
adds the single field this project needs. Django's own `is_staff` flag remains
the authoritative permission check (it is what `@staff_member_required` reads);
`role` is the human-readable label shown in the interface, kept in step with
`is_staff` by `admin_panel.views.change_user_role`.
"""

from django.contrib.auth.models import User
from django.db import models


class UserProfile(models.Model):
    """The role attached to one account."""

    ROLE_ADMIN = 'admin'
    ROLE_USER = 'user'
    ROLE_CHOICES = [
        (ROLE_ADMIN, 'Admin'),
        (ROLE_USER, 'User'),
    ]

    user = models.OneToOneField(User, on_delete=models.CASCADE)
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default=ROLE_USER)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        return f'{self.user.username} ({self.role})'

    @property
    def is_admin(self) -> bool:
        return self.role == self.ROLE_ADMIN
