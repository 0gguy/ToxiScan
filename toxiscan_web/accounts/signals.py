from django.conf import settings
from django.db.models.signals import post_save
from django.dispatch import receiver

from .models import Profile


@receiver(post_save, sender=settings.AUTH_USER_MODEL)
def create_profile(sender, instance, created, **kwargs):
    """Every user gets a profile. New staff accounts start with the administrator role; everyone else is a normal user.
    (A user who is made staff later keeps their role until an administrator changes it on the Profile.)"""
    if created:
        Profile.objects.get_or_create(
            user=instance, defaults={"role": Profile.Role.ADMIN if instance.is_staff else Profile.Role.USER})
