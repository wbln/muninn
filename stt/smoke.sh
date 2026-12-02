#!/usr/bin/env bash
# Smoke test for the gigaam-stt service: health, model list, real Russian audio
# through the OpenAI endpoint, RTF measurement, IT-terms check, error paths.
#
#   ./smoke.sh                                  # against http://127.0.0.1:8080
#   BASE_URL=http://<host>:8080 ./smoke.sh
#   CONTAINER=gigaam-stt ./smoke.sh               # ffprobe is taken from this container if the host has none
#   KEEP_DATA=1 ./smoke.sh                      # keep downloaded audio in DATA_DIR
#
# Exit code 0 = every check passed.
set -uo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8080}"
CONTAINER="${CONTAINER:-gigaam-stt}"   # used only to ffprobe when the host has no ffmpeg
DATA_DIR="${DATA_DIR:-/tmp/gigaam-stt-testdata}"
KEEP_DATA="${KEEP_DATA:-0}"
# Byte range of the DevZen episode used as the "live IT speech" sample: 1.9 MB
# of 80 kbps mono mp3 is roughly 190 s.  This particular range is a discussion of
# static linking in Go, so the transcript really contains latin IT terms (Go,
# DNS); pick another range with IT_TERMS=... if it ever drifts.
DEVZEN_URL="${DEVZEN_URL:-https://devzen.ru/download/2026/devzen-0561-2026-11-28-9b3c6fc254c53fae.mp3}"
DEVZEN_RANGE="${DEVZEN_RANGE:-6000000-7900000}"
CDN="https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM"

PASS=0
FAIL=0
TOTAL_AUDIO=0
TOTAL_WALL=0

c_ok()   { printf '  PASS  %s\n' "$1"; PASS=$((PASS + 1)); }
c_fail() { printf '  FAIL  %s\n' "$1"; FAIL=$((FAIL + 1)); }
section() { printf '\n== %s\n' "$1"; }

need() {
    command -v "$1" >/dev/null 2>&1 || { echo "missing required command: $1" >&2; exit 2; }
}
need curl
need python3

json_get() {  # json_get <file> <python-expression on parsed json>
    python3 -c '
import json,sys
data=json.load(open(sys.argv[1]))
try:
    print(eval(sys.argv[2], {"data": data}))
except Exception as exc:
    print(f"<error: {exc}>")
' "$1" "$2"
}

audio_duration() {  # seconds (float) of an audio file
    if command -v ffprobe >/dev/null 2>&1; then
        ffprobe -v error -show_entries format=duration -of csv=p=0 "$1" 2>/dev/null
        return
    fi
    # No ffmpeg on the host: borrow the one inside the service container.
    if [[ -n "${CONTAINER:-}" ]] && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$CONTAINER"; then
        if docker cp "$1" "$CONTAINER:/tmp/smoke-probe.bin" >/dev/null 2>&1; then
            docker exec "$CONTAINER" ffprobe -v error -show_entries format=duration \
                -of csv=p=0 /tmp/smoke-probe.bin 2>/dev/null
            docker exec "$CONTAINER" rm -f /tmp/smoke-probe.bin >/dev/null 2>&1
            return
        fi
    fi
    python3 -c '
import sys, wave, contextlib
with contextlib.closing(wave.open(sys.argv[1])) as w:
    print(w.getnframes() / float(w.getframerate()))
' "$1" 2>/dev/null
}

fetch() {  # fetch <url> <dest> [range]
    local url="$1" dest="$2" range="${3:-}"
    if [[ -s "$dest" ]]; then
        return 0
    fi
    if [[ -n "$range" ]]; then
        curl -fsSL --retry 3 --max-time 300 -r "$range" -o "$dest" "$url" || return 1
    else
        curl -fsSL --retry 3 --max-time 300 -o "$dest" "$url" || return 1
    fi
}

transcribe() {  # transcribe <file> -> sets CODE, WALL, BODY
    local file="$1"
    local meta
    meta="$(curl -sS -o "$WORK/response.json" -w '%{http_code} %{time_total}' \
        -F "file=@${file}" -F "model=gigaam-v4" "${BASE_URL}/v1/audio/transcriptions")" || true
    CODE="${meta%% *}"
    WALL="${meta##* }"
    BODY="$(cat "$WORK/response.json" 2>/dev/null || true)"
}

check_sample() {  # check_sample <label> <file> <min_chars> [save_as]
    local label="$1" file="$2" min_chars="$3" save_as="${4:-}"
    local dur text_len
    dur="$(audio_duration "$file")"
    if [[ -z "$dur" || "$dur" == "0" ]]; then
        c_fail "$label: cannot measure audio duration of $file (install ffprobe)"
        return 1
    fi
    transcribe "$file"
    [[ -n "$save_as" ]] && cp "$WORK/response.json" "$WORK/$save_as"
    if [[ "$CODE" != "200" ]]; then
        c_fail "$label: HTTP $CODE -> ${BODY:0:200}"
        return 1
    fi
    text_len="$(json_get "$WORK/response.json" 'len(data["text"])')"
    local rtf
    rtf="$(python3 -c "import sys; print(f'{float(sys.argv[2])/float(sys.argv[1]):.3f}')" "$dur" "$WALL" 2>/dev/null || echo '?')"
    if [[ "$text_len" == "<error"* ]] || (( text_len < min_chars )); then
        c_fail "$label: too little text (${text_len} chars, want >= ${min_chars})"
        return 1
    fi
    TOTAL_AUDIO="$(python3 -c "print(float('$TOTAL_AUDIO') + float('$dur'))")"
    TOTAL_WALL="$(python3 -c "print(float('$TOTAL_WALL') + float('$WALL'))")"
    printf '  %-22s %6.1fs audio  %6.2fs wall  RTF %s  %5s chars\n' \
        "$label" "$dur" "$WALL" "$rtf" "$text_len"
    printf '  %s\n' "$(json_get "$WORK/response.json" 'data["text"][:240]')"
    c_ok "$label: transcribed"
    return 0
}

mkdir -p "$DATA_DIR"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"; [[ "$KEEP_DATA" == "1" ]] || rm -rf "$DATA_DIR"' EXIT

echo "gigaam-stt smoke: ${BASE_URL}"
echo "test data:        ${DATA_DIR}"

# ---------------------------------------------------------------- data
section "test audio"
for spec in "golos-like-short.wav|${CDN}/example.wav|" \
            "long-example.wav|${CDN}/long_example.wav|" \
            "devzen-it-speech.mp3|${DEVZEN_URL}|${DEVZEN_RANGE}"; do
    IFS='|' read -r name url range <<<"$spec"
    if fetch "$url" "${DATA_DIR}/${name}" "$range"; then
        printf '  ok    %-22s %8s bytes\n' "$name" "$(wc -c <"${DATA_DIR}/${name}")"
    else
        c_fail "cannot download ${url}"
    fi
done
[[ -s "${DATA_DIR}/golos-like-short.wav" ]] || { echo "no test audio, aborting" >&2; exit 2; }

# ---------------------------------------------------------------- 1. health
section "health and model list"
code="$(curl -sS -o "$WORK/health.json" -w '%{http_code}' "${BASE_URL}/health" || true)"
if [[ "$code" == "200" ]]; then
    c_ok "GET /health -> 200"
    python3 -c '
import json
d = json.load(open("'"$WORK"'/health.json"))
for key in ("status", "model", "model_revision", "head", "device", "threads", "loaded", "loaded_at", "load_seconds"):
    print(f"        {key:14s} {d.get(key)}")
'
    [[ "$(json_get "$WORK/health.json" 'data["model"]')" == "gigaam-v4" ]] \
        && c_ok "/health reports model gigaam-v4" \
        || c_fail "/health model is not gigaam-v4"
    [[ "$(json_get "$WORK/health.json" 'data["status"]')" == "ok" ]] \
        && c_ok "/health status ok" || c_fail "/health status is not ok"
else
    c_fail "GET /health -> ${code:-no answer}"
fi

code="$(curl -sS -o "$WORK/models.json" -w '%{http_code}' "${BASE_URL}/v1/models" || true)"
if [[ "$code" == "200" && "$(json_get "$WORK/models.json" 'data["data"][0]["id"]')" == "gigaam-v4" ]]; then
    c_ok "GET /v1/models -> gigaam-v4"
else
    c_fail "GET /v1/models -> ${code:-no answer} $(head -c 160 "$WORK/models.json" 2>/dev/null)"
fi

# ------------------------------------------------- 2. real Russian audio + RTF
section "transcriptions (real curl calls)"
check_sample "ru short (example)" "${DATA_DIR}/golos-like-short.wav" 20
check_sample "ru long (VAD path)" "${DATA_DIR}/long-example.wav" 200
check_sample "ru IT podcast" "${DATA_DIR}/devzen-it-speech.mp3" 200 "podcast.json"

# ------------------------------------------------- 3. latin IT terms in output
section "english/IT insertions"
# Word-boundary match, so "github" hits "GitHub Actions" but "api" does not
# hit "rapid".  Override with IT_TERMS="..." if your clip uses other jargon.
IT_TERMS="${IT_TERMS:-go,dns,libc,glibc,github,gitlab,kubernetes,docker,deploy,devops,pipeline,backend,frontend,serverless,microservice,jenkins,helm,terraform,ansible,kafka,postgres,mysql,redis,nginx,python,javascript,typescript,golang,rust,react,node,aws,azure,gcp,linux,ubuntu,dockerfile,api,cicd,ci,cd,prs,pr,commit,merge,branch,release,build,copilot,openai,gpt,llm,sdk,cli,ui,mvp,crm,erp}"
python3 - "$WORK/podcast.json" "$IT_TERMS" <<'PY'
import json, re, sys
path, terms = sys.argv[1], [t.strip().lower() for t in sys.argv[2].split(",") if t.strip()]
try:
    text = json.load(open(path))["text"]
except Exception as exc:
    print(f"  FAIL  cannot read podcast transcript: {exc}")
    sys.exit(1)
low = text.lower()
tokens = sorted(set(re.findall(r"[A-Za-z][A-Za-z0-9.+#_-]{2,}", low)))
hits = sorted({t for t in terms if re.search(rf"(?<![a-z]){re.escape(t)}(?![a-z])", low)})
print(f"  transcript head: {text[:160]}...")
print(f"  latin tokens ({len(tokens)}): {', '.join(tokens[:25]) or 'NONE'}")
print(f"  IT terms matched: {', '.join(hits) or 'NONE'}")
if not hits:
    print("  FAIL  no known IT/latin term found in the transcript")
    sys.exit(1)
i = low.find(hits[0])
print(f"  context: ...{text[max(0, i - 70):i + 90]}...")
PY
if [[ $? -eq 0 ]]; then c_ok "latin IT terms present in transcript"; else c_fail "latin IT terms missing"; fi

# ------------------------------------------------- 4. contract and error paths
section "contract and error handling"
code="$(curl -sS -o "$WORK/text.txt" -w '%{http_code}' \
    -F "file=@${DATA_DIR}/golos-like-short.wav" -F "model=whatever" -F "response_format=text" \
    "${BASE_URL}/v1/audio/transcriptions" || true)"
if [[ "$code" == "200" && -s "$WORK/text.txt" ]]; then
    c_ok "response_format=text returns plain text"
else
    c_fail "response_format=text -> ${code}"
fi

# LiteLLM always sends response_format=verbose_json - this is the real contract.
code="$(curl -sS -o "$WORK/vj.json" -w '%{http_code}' \
    -F "file=@${DATA_DIR}/long-example.wav" -F "model=gigaam-v4" -F "response_format=verbose_json" \
    "${BASE_URL}/v1/audio/transcriptions" || true)"
if [[ "$code" == "200" ]] && [[ "$(json_get "$WORK/vj.json" 'len(data["segments"])')" != "0" ]] \
   && [[ "$(json_get "$WORK/vj.json" 'len(data["text"])')" != "0" ]]; then
    c_ok "response_format=verbose_json returns text + segments (LiteLLM default)"
    python3 - "$WORK/vj.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
first = d["segments"][0]
print(f"        duration={d['duration']} segments={len(d['segments'])} first={first['start']}-{first['end']}s")
PY
else
    c_fail "response_format=verbose_json -> ${code} $(head -c 120 "$WORK/vj.json" 2>/dev/null)"
fi

code="$(curl -sS -o "$WORK/srt.json" -w '%{http_code}' \
    -F "file=@${DATA_DIR}/golos-like-short.wav" -F "response_format=srt" \
    "${BASE_URL}/v1/audio/transcriptions" || true)"
[[ "$code" == "400" ]] && c_ok "unsupported response_format rejected with 400" || c_fail "response_format=srt -> ${code}, want 400"

printf 'not audio at all' > "$WORK/garbage.bin"
code="$(curl -sS -o "$WORK/garbage.json" -w '%{http_code}' -F "file=@${WORK}/garbage.bin" "${BASE_URL}/v1/audio/transcriptions" || true)"
[[ "$code" == "400" ]] && c_ok "garbage upload rejected with 400" || c_fail "garbage upload -> ${code}, want 400"

code="$(curl -sS -o "$WORK/nofile.json" -w '%{http_code}' -X POST "${BASE_URL}/v1/audio/transcriptions" || true)"
[[ "$code" == "422" || "$code" == "400" ]] && c_ok "missing file rejected with ${code}" || c_fail "missing file -> ${code}, want 400/422"

code="$(curl -sS -o "$WORK/lang.json" -w '%{http_code}' -F "file=@${DATA_DIR}/golos-like-short.wav" -F "language=en" "${BASE_URL}/v1/audio/transcriptions" || true)"
[[ "$code" == "200" ]] && c_ok "language parameter accepted (and ignored)" || c_fail "language parameter -> ${code}"

# ---------------------------------------------------------------- summary
section "summary"
python3 -c "
audio, wall = float('$TOTAL_AUDIO'), float('$TOTAL_WALL')
print(f'  audio processed : {audio:.1f} s')
print(f'  wall time       : {wall:.1f} s')
print(f'  aggregate RTF   : {wall / audio:.3f}  (seconds of processing per second of audio)')
"
printf '  checks          : %d passed, %d failed\n' "$PASS" "$FAIL"
if (( FAIL > 0 )); then
    echo "RESULT: FAIL"
    exit 1
fi
echo "RESULT: OK"
