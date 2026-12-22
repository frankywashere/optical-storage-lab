"""A brief independent stress test beyond both chosen formats."""

from crosscheck import cross
from packtest import launch
import sys


def cases():
    for mid in (140, 141, 152, 255):
        for pitch, size in [(165, 600), (165, 620), (165, 640), (160, 600), (155, 600)]:
            yield mid, "buffered", pitch, size, 3, 20, 4, 1520000 + mid, False, 0
    for mid in (275, 269, 264, 256):
        for pitch in (180, 170, 160):
            yield mid, "stress", pitch, 460, 3, 20, 4, 1530000 + mid, False, 0


if __name__ == "__main__":
    launch("boundary", cross, cases(), int(sys.argv[1]))
