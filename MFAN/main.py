import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.runtime import get_parsers as _parse, train, evaluate, main as _main


def get_parsers(argv=None):
    return _parse('MFAN', argv)


def main():
    return _main('MFAN')


if __name__ == '__main__':
    main()
