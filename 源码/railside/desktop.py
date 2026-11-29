"""Windows 独立桌面版入口：无参数直接启动并自动打开浏览器，带 `--cli` 转发子进程命令。"""
import multiprocessing
import os
import sys


def _ensure_utf8_stdio():
    for name in ('stdout', 'stderr'):
        stream = getattr(sys, name, None)
        if stream is None:
            setattr(sys, name, open(os.devnull, 'w', encoding='utf-8'))
        elif hasattr(stream, 'reconfigure'):
            try:
                stream.reconfigure(encoding='utf-8', errors='replace')
            except (OSError, ValueError):
                pass


def main(argv=None):
    multiprocessing.freeze_support()
    _ensure_utf8_stdio()
    from railside import cli

    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ['--cli']:
        return cli.main(args[1:])
    if not args:
        return cli.main(['app', '--open'])
    return cli.main(args)


if __name__ == '__main__':
    main()
