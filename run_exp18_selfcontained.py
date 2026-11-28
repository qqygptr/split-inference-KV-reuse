# -*- coding: utf-8 -*-
"""Exp18 自包含运行器: 在单个 Python 进程内启动 cloud(uvicorn 子进程),
轮询就绪后运行 exp18_run_multiturn.py, 结束后关闭 cloud。

用法:
  python run_exp18_selfcontained.py [out_name] [samples] [turns] [seed] [extra args...]
  例: python run_exp18_selfcontained.py exp18_full 10 8 42
      python run_exp18_selfcontained.py exp18_smoke 2 4 42
环境变量:
  EXP17_PY      python 解释器(默认 sys.executable)
  EXP18_SCRATCH 可写输出目录(默认 WORK; 日志与结果落 SCRATCH/results)
"""
import io
import os
import socket
import subprocess
import sys
import time

PY = os.environ.get("EXP17_PY") or sys.executable
WORK = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.environ.get("EXP18_SCRATCH", WORK)
OUT_DIR = os.path.join(SCRATCH, "results")
os.makedirs(OUT_DIR, exist_ok=True)
LOG_OUT = os.path.join(OUT_DIR, "sc18_cloud.log")
LOG_ERR = os.path.join(OUT_DIR, "sc18_cloud.log.err")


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
    out_name = sys.argv[1] if len(sys.argv) > 1 else "exp18"
    samples = sys.argv[2] if len(sys.argv) > 2 else None
    turns = sys.argv[3] if len(sys.argv) > 3 else None
    seed = sys.argv[4] if len(sys.argv) > 4 else None
    extra = sys.argv[5:]   # 透传 --block-tokens 等

    if port_open(8002):
        print("port 8002 busy, abort", flush=True)
        sys.exit(2)

    with io.open(LOG_OUT, "w", encoding="utf-8") as fo, io.open(LOG_ERR, "w", encoding="utf-8") as fe:
        proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "fastapi_u_cloud_v2:app", "--host", "127.0.0.1", "--port", "8002"],
            cwd=WORK, stdout=fo, stderr=fe)
        try:
            import requests
            ready = False
            t0 = time.time()
            probe_payload = {"first_feature": [[0.0] * 1536], "hash_chain": [], "block_tokens": 16}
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
                print(f"cloud not ready: {last_err}", flush=True)
                sys.exit(3)
            print(f"cloud up (pid={proc.pid}); running exp18: out={out_name} "
                  f"samples={samples} turns={turns} seed={seed}", flush=True)
            cmd = [PY, "exp18_run_multiturn.py", "--out", out_name, "--out-dir", OUT_DIR]
            if samples:
                cmd += ["--samples", samples]
            if turns:
                cmd += ["--turns", turns]
            if seed:
                cmd += ["--seed", seed]
            cmd += extra
            rc = subprocess.run(cmd, cwd=WORK).returncode
            print(f"experiment rc={rc}", flush=True)
            sys.exit(rc)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
