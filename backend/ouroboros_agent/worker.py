"""DrugMiner RQ worker entry point."""

import os
import socket
import sys


def main(argv=None):
    argv = list(argv or sys.argv[1:])
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(os.getcwd(), ".env"), override=False)
    except ImportError:
        pass
    queues = argv or ["standard"]
    if os.getenv("DRUGMINER_QUEUE_BACKEND", "rq").lower() != "rq":
        raise SystemExit("Set DRUGMINER_QUEUE_BACKEND=rq before starting an RQ worker")
    try:
        import redis
        from rq import Worker
    except ImportError as exc:
        raise SystemExit("Install requirements/queue.txt: %s" % exc)
    connection = redis.Redis.from_url(os.getenv("DRUGMINER_REDIS_URL", "redis://127.0.0.1:6379/0"))
    connection.ping()
    name = os.getenv("DRUGMINER_WORKER_NAME", "%s-%s" % (socket.gethostname(), "-".join(queues)))
    worker = Worker(queues, connection=connection, name=name)
    worker.work(with_scheduler=True)


if __name__ == "__main__":
    main()
