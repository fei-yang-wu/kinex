"""Direct execution for source trials and unlearned connecting stages."""
import asyncio
from kinex import args, finish
from guarded import execute

request = dict(args())
finish(asyncio.run(execute(request.pop("subtask"), request.pop("finish", None), **request)))
