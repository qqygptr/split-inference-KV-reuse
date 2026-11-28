# -*- coding: utf-8 -*-
"""Exp17 自包含运行器: 在单个 Python 进程内启动 cloud(uvicorn 子进程),
轮询 health 就绪后运行 exp17_testset_matrix.py, 结束后关闭 cloud。
避免 PowerShell 后台进程被会话回收导致 10054 的问题(同 run_exp16_selfcontained.py)。
用法:
  python run_exp17_selfcontained.py [exp=E1] [exp_name] [samples] [seed] [extra args...]
  exp: E1(默认)/E2/E3/E4/smoke; 额外参数(如 --kinds A,B,C,F --rhos ...)按原样透传。
  例: python run_exp17_selfcontained.py E1 exp17_full 20 42 --kinds A,B,C,F
      python run_exp17_selfcontained.py E2 exp17_roi 10 42 --rhos 0.1,0.25,0.5
      python run_exp17_selfcontained.py E3 exp17_rtt 10 42 --rtts 0,5,20,50,100
      python run_exp17_selfcontained.py smoke exp17_smoke 2 42
"""
import io, os, sys, time, subprocess, socket

PY = os.environ.get("EXP17_PY") or sys.executable
WORK = os.path.dirname(os.path.abspath(__file__))
# 沙箱可能禁止写 toy 目录: 允许用 EXP17_SCRATCH 指向可写目录(日志与 --out-dir 都落到那里)
SCRATCH = os.environ.get("EXP17_SCRATCH", WORK)
LOG_OUT = os.path.join(SCRATCH, "results", "sc17_cloud.log")
LOG_ERR = os.path.join(SCRATCH, "results", "sc17_cloud.log.err")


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
    exp = sys.argv[1] if len(sys.argv) > 1 else "E1"
    out_name = sys.argv[2] if len(sys.argv) > 2 else "exp17"
    samples = sys.argv[3] if len(sys.argv) > 3 else None
    seed = sys.argv[4] if len(sys.argv) > 4 else None
    extra = sys.argv[5:]   # 透传 --kinds/--rhos/--rtts/--cont-lens 等

    if port_open(8002):
        print("port 8002 busy, abort", flush=True)
        sys.exit(2)

    with open(LOG_OUT, "w", encoding="utf-8") as fo, open(LOG_ERR, "w", encoding="utf-8") as fe:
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
            print(f"cloud up (pid={proc.pid}); running exp17: exp={exp} out={out_name}", flush=True)
            cmd = [PY, "exp17_testset_matrix.py", "--exp", exp, "--out", out_name]
            if SCRATCH != WORK:
                cmd += ["--out-dir", os.path.join(SCRATCH, "results")]
            if samples:
                cmd += ["--samples", samples]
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