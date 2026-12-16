"""Best-effort bounded diagnostics. Recorder frames have a separate strict writer."""

import logging
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore

import cv2

_pool = ThreadPoolExecutor(1, thread_name_prefix="diagnostics")
_slots = BoundedSemaphore(48)


def defer(fn, *args):
    if not _slots.acquire(blocking=False):
        logging.warning("Diagnostic backlog, dropping %s", fn.__name__)
        return False

    def write():
        try:
            if fn(*args) is False:
                logging.error("Diagnostic write failed %s", args[0])
        except Exception:
            logging.exception("Diagnostic failure")
        finally:
            _slots.release()

    _pool.submit(write)
    return True


def image(path, bgr, params=()):
    # Camera buffers can be recycled as soon as the next exposure arrives.
    return defer(cv2.imwrite, str(path), bgr.copy(), params)


def rgb(path, array):
    return image(path, array[:, :, ::-1])
