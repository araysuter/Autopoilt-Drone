"""CLI entry point: collect, train, evaluate, or smoke."""
import sys

def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command == 'experiment':
        from .experiment import main as run
    elif command == 'train':
        from .training import main as run
    elif command in ('collect', 'evaluate', 'smoke'):
        from .pipeline import main as run
    else:
        raise SystemExit('Usage: python -m drone_nav {collect,train,evaluate,smoke,experiment} [options]')
    return run(sys.argv[2:] if command in ('train','experiment') else sys.argv[1:])

if __name__ == '__main__':
    raise SystemExit(main())
