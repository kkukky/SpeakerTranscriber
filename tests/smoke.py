"""빌드 서버에서 완성된 exe로 실제 분석과 화면 열기를 확인한다."""
import json
import subprocess
import sys
import urllib.request
import wave

BASE = "https://huggingface.co/k2-fsa/sherpa-onnx-streaming-zipformer-korean-2024-06-16/resolve/main/test_wavs/"
EXE = sys.argv[1]

frames = []
for i in range(4):
    urllib.request.urlretrieve(BASE + f"{i}.wav", f"{i}.wav")
    with wave.open(f"{i}.wav") as w:
        frames += [w.readframes(w.getnframes()), b"\0" * 32000]
with wave.open("talk.wav", "wb") as out:
    out.setnchannels(1)
    out.setsampwidth(2)
    out.setframerate(16000)
    out.writeframes(b"".join(frames))

code = subprocess.run([EXE, "--selftest", "talk.wav", "out.json"], timeout=1200).returncode
report = open("out.json", encoding="utf-8").read()
print(report)
assert code == 0, "selftest failed"
result = json.loads(report)
for key in "ab":
    assert "지하철" in " ".join(line[key] for line in result["lines"]), "unexpected transcript"

subprocess.run([EXE, "--uitest", "ui.txt"], timeout=180, check=True)
ui = open("ui.txt", encoding="utf-8").read()
print("ui:", ui)
assert ui.startswith("True"), "window did not load"
