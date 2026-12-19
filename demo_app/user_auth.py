"""
demo_app/user_auth.py
Mock user authentication module.
Bug 3: AttributeError when username is None or non-string.
"""

def sanitize_username(username: str) -> str:
    """
    Sanitizes username string.
    Bug 3: Assumes username is a non-null string. Calling on None or invalid type raises AttributeError.
    """
    # Intentional Bug: no check if username is None before calling .strip() or .lower()
    return username.strip().lower()

def validate_username(username: str) -> bool:
    """
    Validates username constraints:
    Must be alphanumeric, between 3 and 20 chars.
    Crashes with AttributeError if username is None.
    """
    cleaned = sanitize_username(username)
    if len(cleaned) < 3 or len(cleaned) > 20:
        return False
    return cleaned.isalnum()

def authenticate_user(users_db: dict, username: str, password_hash: str) -> bool:
    """
    Checks user credentials against in-memory dictionary.
    """
    if not validate_username(username):
        return False
    user = users_db.get(sanitize_username(username))
    if not user:
        return False
    return user.get("password_hash") == password_hash
