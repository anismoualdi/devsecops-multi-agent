"""Small, clean helper module used as a safe demo sample."""


def add(a, b):
    return a + b


def mean(values):
    if not values:
        return 0
    return sum(values) / len(values)


def find_user(cursor, username):
    cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
    return cursor.fetchone()
