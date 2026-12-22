"""Does the promising 170 nm stress point survive full blocks and misregistration?"""

import sys
from packtest import launch, jobs
from protect import tasks
from crosscheck import cross
from weave import woven


def shift_cases():
    for j in jobs("shift"):
        if j[2] == 180:
            yield (*j[:2], 170, *j[3:])


def groups():
    for j in tasks("blocks"):
        if j[1] == "stress":
            yield (*j[:2], 170, *j[3:])


if __name__ == "__main__":
    if sys.argv[1] == "move":
        launch("move170", cross, shift_cases(), int(sys.argv[2]))
    else:
        launch("hard170", woven, groups(), int(sys.argv[2]))
