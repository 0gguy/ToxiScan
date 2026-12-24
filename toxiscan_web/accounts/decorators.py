from functools import wraps

from . import services
from .middleware import gate_response


def admin_required(view):
    """Defence in depth for staff views (the middleware already guards the /staff/ and /admin/ prefixes)."""

    @wraps(view)
    def wrapper(request, *args, **kwargs):
        blocked = gate_response(request, services.admin_access_state(request))
        return blocked if blocked is not None else view(request, *args, **kwargs)

    return wrapper
