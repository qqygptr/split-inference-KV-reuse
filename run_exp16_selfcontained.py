# -*- coding: utf-8 -*-
"""Exp16 自包含运行器: 在单个 Python 进程内启动 cloud(uvicorn 子进程),
轮询 health 就绪后跑选定的矩阵, 结束后关闭 cloud。避免 PowerShell 后台
进程被会话回收导致 10054 的问题。"""
import io, os, sys, time, subprocess, socket, signal

PY = os.environ.get("EXP17_PY") or sys.executable
WORK = os.path.dirname(os.path.abspath(__file__))
LOG_OUT = os.path.join(WORK, "results", "sc_cloud.log")
LOG_ERR = os.path.join(WORK, "results", "sc_cloud.log.err")

def port_open(port, host="127.0.0.1"):
    s = socket.socket()
    s.settimeout(0.8)
    try:
        s.connect((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()

def main():
    matrices = sys.argv[1] if len(sys.argv) > 1 else "m0"
    out_name = sys.argv[2] if len(sys.argv) > 2 else "exp16_sc"
    # 确保 8002 空闲
    if port_open(8002):
        print("port 8002 busy, abort", flush=True); sys.exit(2)
    with open(LOG_OUT, "w", encoding="utf-8") as fo, open(LOG_ERR, "w", encoding="utf-8") as fe:
        proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "fastapi_u_cloud_v2:app", "--host", "127.0.0.1", "--port", "8002"],
            cwd=WORK, stdout=fo, stderr=fe)
        try:
            # 就绪判定: cloud 懒加载模型, 仅端口通不代表能服务。
            # 反复发「最小 warmup 请求」触发并等待模型加载完成(首请求撞上加载会
            # 连接 Reset, 属正常; 一旦 200 即表示模型已就绪)。
            import requests
            ready = False
            t0 = time.time()
            probe_payload = {"first_feature": [[0.0]*1536], "hash_chain": [], "block_tokens": 16}
            last_err = None
            while time.time() - t0 < 180:
                if proc.poll() is not None:
                    print(f"cloud exited early rc={proc.returncode}", flush=True)
                    break
                try:
                    r = requests.post("http://127.0.0.1:8002/v2/warmup",
                                      json=probe_payload, timeout=20)
                    if r.status_code == 200:
                        ready = True
                        break
                    last_err = f"status={r.status_code}"
                except Exception as e:
                    last_err = repr(e)[:200]
                time.sleep(2)
            if not ready:
                print(f"cloud not ready: {last_err}", flush=True); sys.exit(3)
            print(f"cloud up (pid={proc.pid}); running matrices: {matrices}", flush=True)
            rc = subprocess.run([PY, "exp16_matrix.py", "--matrix", matrices, "--out", out_name],
                                cwd=WORK).returncode
            print(f"experiment rc={rc}", flush=True)
            sys.exit(rc)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait()

if __name__ == "__main__":
    main()
