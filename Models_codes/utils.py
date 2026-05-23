import datetime

def log_message(msg):
    with open("logs.txt", "a") as f:
        f.write(f"{datetime.datetime.now()} - {msg}\n")