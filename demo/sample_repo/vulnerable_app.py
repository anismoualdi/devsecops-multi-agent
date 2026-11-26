"""Deliberately vulnerable module used as a demo sample. Do not deploy."""

import os
import pickle
import requests

API_KEY = "sk_live_1234567890abcdef"


def run_command(user_input):
    return os.system(user_input)


def evaluate(expression):
    return eval(expression)


def load_session(raw):
    return pickle.loads(raw)


def find_user(cursor, username):
    query = "SELECT * FROM users WHERE username = '" + username + "'"
    return cursor.execute(query)


def fetch(url):
    return requests.get(url, verify=False)
