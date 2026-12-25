import os
import sys
import time

sys.path.insert(0, "/home/orangepi/vira/agent")
from rkllm_runtime import RKLLMRuntime, RKLLM_RUN_NORMAL, RKLLM_RUN_FINISH, RKLLM_RUN_ERROR

def read_status_mb():
    rss = hwm = -1.0
    with open("/proc/self/status", "r") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) / 1024.0
    return rss, hwm

def read_avail_mb():
    with open("/proc/meminfo", "r") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return -1.0

class PerfLLM(RKLLMRuntime):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.perf = {}

    def _on_result(self, result_ptr, userdata, state):
        res = result_ptr.contents
        if state == RKLLM_RUN_NORMAL and res.text:
            self._chunks.append(res.text.decode("utf-8", errors="replace"))
        elif state == RKLLM_RUN_FINISH:
            p = res.perf
            self.perf = {
                "prefill_ms": float(p.prefill_time_ms),
                "prefill_tok": int(p.prefill_tokens),
                "gen_ms": float(p.generate_time_ms),
                "gen_tok": int(p.generate_tokens),
                "mem_mb": float(p.memory_usage_mb),
            }
        elif state == RKLLM_RUN_ERROR:
            self._chunks.append("[rkllm error]")
        return 0

def main():
    lib_path = "/home/orangepi/vira/llm/librkllmrt.so"
    model_path = "/home/orangepi/vira/llm/Qwen2.5-0.5B-Instruct_W8A8_RK3588.rkllm"
    print(f"[LLM] START avail={read_avail_mb():.1f}MiB", flush=True)
    t0 = time.monotonic()
    rt = PerfLLM(lib_path, model_path, max_context=2048)
    rt.init(top_k=1, top_p=0.9, temperature=0.1)
    t_init = (time.monotonic() - t0) * 1000.0
    rss1, hwm1 = read_status_mb()
    print(f"[LLM] LOADED init={t_init:.1f}ms rss={rss1:.1f}MiB hwm={hwm1:.1f}MiB avail={read_avail_mb():.1f}MiB", flush=True)

    prompt = "巡检告警：检测到1名工人未佩戴安全帽，请用一句话给出简洁处置建议。"
    t1 = time.monotonic()
    out = rt.run("user", prompt, keep_history=0)
    t_run = (time.monotonic() - t1) * 1000.0
    rss2, hwm2 = read_status_mb()
    p = rt.perf
    tps = (p["gen_tok"] / (p["gen_ms"] / 1000.0)) if p.get("gen_ms", 0) > 0 else 0.0
    print(f"[LLM] DONE run={t_run:.1f}ms prefill={p.get('prefill_tok',0)}tok/{p.get('prefill_ms',0):.1f}ms gen={p.get('gen_tok',0)}tok/{p.get('gen_ms',0):.1f}ms ({tps:.2f} tok/s) rkllm_mem={p.get('mem_mb',0):.1f}MiB rss={rss2:.1f}MiB hwm={hwm2:.1f}MiB avail={read_avail_mb():.1f}MiB", flush=True)
    print(f"[LLM] TEXT={out.strip()[:120]}", flush=True)

    # Hold 3 seconds briefly so Vision heartbeat clearly captures steady coexistence
    time.sleep(3.0)
    rt.destroy()
    rss3, hwm3 = read_status_mb()
    print(f"[LLM] DESTROYED rss={rss3:.1f}MiB hwm={hwm3:.1f}MiB avail={read_avail_mb():.1f}MiB", flush=True)

if __name__ == "__main__":
    main()
