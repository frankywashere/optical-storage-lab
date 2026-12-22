import sys
from sl_files import run

if __name__ == "__main__":
    tag = sys.argv[1]
    if tag == "power":
        jobs = [
            (i, p, 701000000, n)
            for p, n in [(194, 0.005), (184, 0.005), (162, 0.005)]
            for i in range(3)
        ]
    elif tag == "fresh":
        jobs = [(1, 258, s, 0.01) for s in [771000000, 772000000, 773000000]]
    else:
        raise ValueError(tag)
    run(tag, jobs)
