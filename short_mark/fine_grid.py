from reader import DS, build
from multiprocessing import get_context

if __name__ == "__main__":
    with get_context("spawn").Pool(2) as pool:
        pool.starmap(build, [(d, 4) for d in (2.0, DS[-1])])
