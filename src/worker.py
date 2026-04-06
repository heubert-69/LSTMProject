import pandas as pd
from redis import Redis
from rq import Worker, Queue

redis_conn = Redis(port=6379, host="localhost")
queue = Queue("predictions", connection=redis_conn)


if __name__ == "__main__":
    worker = Worker([queue], connection=redis_conn)
    worker.work()
