"""WSGI 入口：python -m wsgi 或 gunicorn 均可加载。"""

from app.web import create_app

app = create_app()

if __name__ == "__main__":
    # 演示用单进程多线程内置服务器；关闭 reloader 避免调度器被初始化两次
    app.run(host="0.0.0.0", port=8000, threaded=True, use_reloader=False)
