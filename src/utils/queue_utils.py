from redis import Redis
from rq import Queue
from .db_utils import insert_prediction


redis_conn = Redis(host="localhost", port=6379)
queue = Queue("predictions", connection=redis_conn)


def enqueue_prediction(data, pred, connection):
    queue.enqueue(insert_prediction, data, pred, model_name)
