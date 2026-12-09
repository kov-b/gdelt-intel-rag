"""Auth package for ES256 JWT verification and immutable request context."""

from gdelt_intel.auth.context import RequestAuthContext, Role, allowed_roles, visibility_params
from gdelt_intel.auth.tokens import AuthError, TokenVerifier, ensure_keypair, mint_token

__all__ = [
    "AuthError",
    "RequestAuthContext",
    "Role",
    "TokenVerifier",
    "allowed_roles",
    "ensure_keypair",
    "mint_token",
    "visibility_params",
]
