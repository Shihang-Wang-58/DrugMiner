#!/usr/bin/env python3
"""Set up a local login; no personal email address or mail service is needed."""
import argparse
from getpass import getpass
from runtime import configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--email', default='local@example.org', help='optional custom login identifier')
    args = parser.parse_args()
    configure()
    from ouroboros_agent.core.auth import create_user, get_user_by_email
    from ouroboros_agent.core.auth_storage import get_connection
    if get_user_by_email(args.email):
        raise SystemExit('Account already exists; no changes made.')
    password = getpass('New administrator password (12+ characters): ')
    if len(password) < 12 or password != getpass('Repeat password: '):
        raise SystemExit('Password too short or confirmation differs; no account created.')
    user = create_user(args.email, password, name='Administrator')
    with get_connection() as conn:
        conn.execute("UPDATE users SET role='admin', is_verified=1 WHERE id=?", (user['id'],))
    print('Local account ready. Sign in as: ' + args.email)


if __name__ == '__main__':
    main()
