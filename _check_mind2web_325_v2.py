import json, os, statistics, random, sys

path = r"c:\Users\曾\Desktop\memcompiler\reference_policy_mind2web_325.jsonl"

fsize = os.path.getsize(path)
print(f"File size: {fsize/1024/1024:.1f} MB")

trajs = []
parse_fails = []
with open(path, encoding="utf-8") as f:
    for i, line in enumerate(f):
        line = line.strip()
        if not line:
            continue
        try:
            trajs.append(json.loads(line))
        except json.JSONDecodeError as e:
            parse_fails.append((i, str(e)))

print(f"Parsed: {len(trajs)} trajectories")
if parse_fails:
    print(f"Parse failures: {len(parse_fails)}")
    for i, e in parse_fails[:5]:
        print(f"  Line {i}: {e[:100]}")

if not trajs:
    sys.exit(1)

step_counts = [len(t.get("steps", [])) for t in trajs]
total_steps = sum(step_counts)

websites = {}
obs_lens = []
snippet_lens = []
snippet_counts = []
original_html_lens = []
target_none = 0
has_html_context = 0
has_cleaned_html = 0
compression_ratios = []

for t in trajs:
    w = t.get("website", "?")
    websites[w] = websites.get(w, 0) + 1
    for s in t.get("steps", []):
        o_t_str = s.get("o_t", "")
        obs_lens.append(len(o_t_str))
        try:
            o_t = json.loads(o_t_str) if o_t_str else {}
        except json.JSONDecodeError:
            o_t = {}

        mode = o_t.get("html_context_mode")
        if mode == "candidate_windows":
            has_html_context += 1
            context = o_t.get("html_context", [])
            snippet_counts.append(len(context))
            chars = sum(len(item.get("snippet", "")) for item in context)
            snippet_lens.append(chars)
        else:
            snippet_counts.append(0)
            snippet_lens.append(0)

        if o_t.get("cleaned_html"):
            has_cleaned_html += 1

        stats = o_t.get("html_stats", {})
        orig = stats.get("original_cleaned_html_chars", 0)
        if orig:
            original_html_lens.append(orig)
            cur_snip = snippet_lens[-1] if snippet_lens else 0
            if cur_snip > 0:
                compression_ratios.append(cur_snip / orig)

        ref = s.get("reference_next_action") or {}
        if isinstance(ref, dict) and not ref.get("target"):
            target_none += 1

obs_lens.sort()
print()
print("====== Overview ======")
print(f"Trajectories: {len(trajs)}")
print(f"Total steps: {total_steps}")
print(f"Avg steps/traj: {sum(step_counts)/len(step_counts):.1f}")
print(f"Step range: {min(step_counts)} ~ {max(step_counts)}")
print(f"Unique websites: {len(websites)}")

print()
print("====== Observation Compression ======")
if original_html_lens:
    print("Original cleaned_html (before compression):")
    print(f"  Min: {min(original_html_lens):,} chars")
    print(f"  Max: {max(original_html_lens):,} chars")
    print(f"  Median: {statistics.median(original_html_lens):,} chars")
    print(f"  Total: {sum(original_html_lens):,} chars")

if snippet_lens and any(snippet_lens):
    print("Compressed html_context snippets:")
    non_zero = [x for x in snippet_lens if x > 0]
    if non_zero:
        print(f"  Min: {min(non_zero):,} chars")
        print(f"  Max: {max(non_zero):,} chars")
        print(f"  Median: {statistics.median(non_zero):,} chars")
        print(f"  Avg: {sum(non_zero)/len(non_zero):,.0f} chars")
    print(f"  Total: {sum(snippet_lens):,} chars")

if compression_ratios:
    avg_ratio = sum(compression_ratios) / len(compression_ratios) * 100
    print(f"Avg compression ratio (snippet/original): {avg_ratio:.1f}%")
    reduction = (1 - avg_ratio/100) * 100
    print(f"Avg size reduction: {reduction:.1f}%")

print(f"Steps using candidate_windows mode: {has_html_context}/{total_steps}")
print(f"Steps still using raw cleaned_html: {has_cleaned_html}/{total_steps}")

if snippet_counts:
    non_zero_sc = [x for x in snippet_counts if x > 0]
    if non_zero_sc:
        print(f"Avg snippets per step: {sum(non_zero_sc)/len(non_zero_sc):.1f}")
        print(f"Snippet count range: {min(non_zero_sc)} ~ {max(non_zero_sc)}")

print()
print("Observation (o_t) length stats (overall):")
print(f"  Min: {min(obs_lens):,} chars")
print(f"  Max: {max(obs_lens):,} chars")
print(f"  Median: {statistics.median(obs_lens):,} chars")
if len(obs_lens) > 10:
    p90 = obs_lens[int(len(obs_lens) * 0.9)]
    p95 = obs_lens[int(len(obs_lens) * 0.95)]
    p99 = obs_lens[int(len(obs_lens) * 0.99)]
    print(f"  P90: {p90:,} chars")
    print(f"  P95: {p95:,} chars")
    print(f"  P99: {p99:,} chars")

pct = target_none / total_steps * 100 if total_steps > 0 else 0
print(f"Empty target: {target_none}/{total_steps} ({pct:.1f}%)")

# Sample check
random.seed(42)
samples = random.sample(range(len(trajs)), min(5, len(trajs)))
print()
print("====== Sampled Trajectories ======")
for idx in samples:
    t = trajs[idx]
    steps = t.get("steps", [])
    print()
    wid = t.get("website", "?")
    print(f"--- ep{idx} | {wid} | {len(steps)} steps ---")
    print(f"  goal: {t.get('goal', '')[:120]}")
    for j, s in enumerate(steps[:2]):
        o_t_str = s.get("o_t", "")
        try:
            o_t = json.loads(o_t_str)
        except Exception:
            o_t = {}
        ref = s.get("reference_next_action") or {}
        if isinstance(ref, str):
            try:
                ref = json.loads(ref)
            except Exception:
                ref = {}
        mode = o_t.get("html_context_mode", "unknown")
        snippets = o_t.get("html_context", [])
        snip_chars = sum(len(item.get("snippet", "")) for item in snippets)
        stats = o_t.get("html_stats", {})
        orig_chars = stats.get("original_cleaned_html_chars", "?")
        rtype = ref.get("action_type", "?")
        rtarget = str(ref.get("target", ""))[:50]
        rval = ref.get("value")
        print(f"  step{j}: mode={mode}, snippets={len(snippets)}, snip_chars={snip_chars:,}, orig={orig_chars:,}")
        print(f"          ref={rtype}, target={rtarget}, val={rval}")
        if snippets:
            preview = snippets[0].get("snippet", "")[:150]
            print(f"          first_snippet: {preview}...")

# Token estimate
total_obs_chars = sum(obs_lens)
obs_tokens = total_obs_chars // 3
extra = total_steps * 600
total_tk = obs_tokens + extra
cost_yuan = total_tk / 1_000_000
print()
print("====== Step B Token Estimate ======")
print(f"Total obs chars: {total_obs_chars:,}")
print(f"Obs -> tokens (3:1): {obs_tokens:,}")
print(f"Extra per step ~600: {extra:,}")
print(f"Total tokens: {total_tk:,}")
print(f"deepseek cost (~1 yuan/1M tok): ~{cost_yuan:.1f} yuan")

# Comparison with old version
if original_html_lens:
    old_total = sum(original_html_lens)
    new_total = sum(snippet_lens)
    print()
    print("====== Compression Summary ======")
    print(f"Old total obs chars (full HTML): {old_total:,}")
    print(f"New total obs chars (windows):   {new_total:,}")
    if old_total > 0:
        print(f"Reduction: {(1 - new_total/old_total)*100:.1f}%")
        old_tk = old_total // 3 + total_steps * 600
        new_tk_est = new_total // 3 + total_steps * 600
        print(f"Old estimated tokens: {old_tk:,}")
        print(f"New estimated tokens: {new_tk_est:,}")

print()
verdict = "SUITABLE" if has_html_context > total_steps * 0.9 and total_obs_chars // total_steps < 200000 else "CHECK"
print(f"Verdict: {verdict} - {'Compression working, suitable for Step B' if has_html_context > total_steps * 0.9 else 'Too many steps still using raw HTML, need fix'}")