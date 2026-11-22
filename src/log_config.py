import __main__
import logging
from pathlib import Path


def get_logger(name):
    projectDir = Path(__file__).resolve().parent.parent
    logDir = projectDir / 'log'
    logDir.mkdir(parents = True, exist_ok = True)

    entryPath = getattr(__main__, '__file__', None)
    entryName = 'interactive'
    if entryPath is not None:
        entryName = Path(entryPath).stem
    filePath = logDir / (entryName + '.log')

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.FileHandler(filePath, encoding = 'utf-8')
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)s | %(name)s | %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
