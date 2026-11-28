# -*- coding: utf-8 -*-
"""Exp17 全量运行器: 在单个 Python 进程内依次执行 E1(全场景×N) / E2(全rho) / E3(全rtt) / E4(双消融)。
一次进程内复用同一 cloud(uvicorn 子进程, 8002)与同一模型加载, 跨轮之间通过 warmup 建独立缓存。
产物输出到 EXP17_SCRATCH 指向的目录(默认 WORK/_exp17_out), 避免污染 toy/results, 完成后可回填。

用法:
  python run_exp17_full.py [samples_e1] [samples_other] [seed]
  例: python run_exp17_full.py 20 10 42
"""
import io, os, sys, time, subprocess, socket

PY = os.environ.get("EXP17_PY") or sys.executable
WORK = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.environ.get("EXP17_SCRATCH", os.path.join(WORK, "_exp17_out"))
os.makedirs(os.path.join(SCRATCH, "results"), exist_ok=True)
LOG_OUT = os.path.join(SCRATCH, "results", "sc17_full_cloud.log")
LOG_ERR = os.path.join(SCRATCH, "results", "sc17_full_cloud.log.err")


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
    n_e1 = sys.argv[1] if len(sys.argv) > 1 else "20"
    n_other = sys.argv[2] if len(sys.argv) > 2 else "10"
    seed = sys.argv[3] if len(sys.argv) > 3 else "42"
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
            print(f"cloud up (pid={proc.pid}); running Exp17 FULL", flush=True)
            rc_total = 0
            # E1: 全场景 × N
            rc = subprocess.run(
                [PY, "exp17_testset_matrix.py", "--exp", "E1", "--kinds", "A,B,C,F",
                 "--samples", n_e1, "--seed", seed, "--out", "exp17_full_E1",
                 "--out-dir", os.path.join(SCRATCH, "results")],
                cwd=WORK).returncode
            print(f"E1 rc={rc}", flush=True)
            rc_total += rc
            # E2: ROI 全 rho
            rc = subprocess.run(
                [PY, "exp17_testset_matrix.py", "--exp", "E2", "--rhos", "0.1,0.25,0.5,0.75,0.9",
                 "--samples", n_other, "--seed", seed, "--out", "exp17_full_E2",
                 "--out-dir", os.path.join(SCRATCH, "results")],
                cwd=WORK).returncode
            print(f"E2 rc={rc}", flush=True)
            rc_total += rc
            # E3: RTT 全扫描
            rc = subprocess.run(
                [PY, "exp17_testset_matrix.py", "--exp", "E3", "--rtts", "0,5,20,50,100",
                 "--samples", n_other, "--seed", seed, "--out", "exp17_full_E3",
                 "--out-dir", os.path.join(SCRATCH, "results")],
                cwd=WORK).returncode
            print(f"E3 rc={rc}", flush=True)
            rc_total += rc
            # E4: 双消融(cont 长度 × block 粒度)
            for bt in ("8", "16", "32"):
                rc = subprocess.run(
                    [PY, "exp17_testset_matrix.py", "--exp", "E4", "--cont-lens", "8,32,64",
                     "--samples", n_other, "--seed", seed, "--out", f"exp17_full_E4_bt{bt}",
                     "--block-tokens", bt, "--out-dir", os.path.join(SCRATCH, "results")],
                    cwd=WORK).returncode
                print(f"E4 bt={bt} rc={rc}", flush=True)
                rc_total += rc
            print(f"TOTAL rc={rc_total}", flush=True)
            sys.exit(0 if rc_total == 0 else rc_total)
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