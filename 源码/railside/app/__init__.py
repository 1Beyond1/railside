"""S10 应用：`railside app [--host 127.0.0.1] [--port 8765]` 起本地网页。说明见同目录 README.md。"""


def add_parser(sub, step):
    p = sub.add_parser(step, help='S10 本地网页应用（长图浏览、零件框、告警、处理新趟、智能体对话）')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--open', action='store_true', help='启动后自动在默认浏览器中打开页面（端口被占用时顺延可用端口）')
    p.add_argument('--export', metavar='目录', help='不起服务，导出离线浏览包（双击 index.html 看，只读）')
    p.add_argument('--trip', action='append', help='导出哪几趟，可重复；默认所有跑完 match 的趟')
    p.add_argument('--max-level', type=int, default=None, help='长图瓦片导到第几层；默认比原分辨率低一层（半分辨率）')
    p.set_defaults(func=run)


def _pick_free_port(host, preferred, limit=20):
    import socket

    for port in range(preferred, preferred + limit):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def _open_browser_when_ready(host, port, url):
    import socket
    import threading
    import time
    import webbrowser

    connect_host = '127.0.0.1' if host in ('0.0.0.0', '::', '') else host

    def _worker():
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((connect_host, port), timeout=0.25):
                    webbrowser.open(url)
                    return
            except OSError:
                time.sleep(0.15)

    threading.Thread(target=_worker, daemon=True).start()


def run(args):
    import os
    import sys

    if args.export:
        from .export import export
        return export(args.export, args.trip, args.max_level)

    if sys.stdout is None:
        sys.stdout = open(os.devnull, 'w', encoding='utf-8')
    if sys.stderr is None:
        sys.stderr = open(os.devnull, 'w', encoding='utf-8')
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

    import uvicorn

    from .server import create_app, is_loopback_host

    port = _pick_free_port(args.host, args.port) if (args.open and is_loopback_host(args.host)) else args.port
    browse_host = '127.0.0.1' if args.host in ('0.0.0.0', '::', '') else args.host
    url = f'http://{browse_host}:{port}/'
    if not is_loopback_host(args.host):
        if (os.environ.get('RAILSIDE_APP_TOKEN') or '').strip():
            print('安全提示：当前监听非回环地址，写操作接口已启用 RAILSIDE_APP_TOKEN 令牌校验。', flush=True)
        else:
            print(f'安全警告：当前监听非回环地址（{args.host}）且未配置 RAILSIDE_APP_TOKEN，'
                  '已自动拒绝所有写操作（/api/run、/api/agent、取消任务）；如需远程触发请先设置 RAILSIDE_APP_TOKEN。',
                  flush=True)
    if args.open:
        _open_browser_when_ready(args.host, port, url)
        print(f'railside 桌面版已启动：{url}（关闭此窗口即退出程序）', flush=True)
    else:
        print(f'railside 应用已启动：{url}（Ctrl+C 退出）', flush=True)
    uvicorn.run(create_app(host=args.host), host=args.host, port=port, log_level='warning')
    return {'step': 'app', 'url': url, 'status': 'stopped'}
