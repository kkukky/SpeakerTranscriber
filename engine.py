"""음성 추출, 화자 분리, 받아쓰기(chunk-32/64), 호칭 후보 찾기."""
import os
import re
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

SR = 16000
HF = "https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m/resolve/main/"
GH = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SEG_DIR = "sherpa-onnx-pyannote-segmentation-3-0"
EMB = "3dspeaker_speech_eres2net_base_200k_sv_zh-cn_16k-common.onnx"


def model_dir():
    base = os.environ.get("ST_MODEL_DIR")
    if not base:
        base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SpeakerTranscriber" / "models"
    Path(base).mkdir(parents=True, exist_ok=True)
    return Path(base)


def asr_files(chunk):
    return {k: f"{k}-epoch-99-avg-1-chunk-{chunk}-left-128.int8.onnx"
            for k in ("encoder", "decoder", "joiner")}


def download(url, path, label, progress):
    if path.exists():
        return
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
            done += len(block)
            progress(f"모델 내려받는 중 ({label})", done * 100 // total if total else 0)
    if total and done != total:
        raise RuntimeError("모델 내려받기가 중간에 끊겼습니다. 인터넷 연결을 확인하고 다시 시도해 주세요.")
    part.replace(path)


def ensure_models(progress):
    d = model_dir()
    names = ["tokens.txt"] + [n for c in (32, 64) for n in asr_files(c).values()]
    for i, name in enumerate(names, 1):
        download(HF + name, d / name, f"받아쓰기 {i}/{len(names)}", progress)
    seg = d / SEG_DIR / "model.onnx"
    if not seg.exists():
        tar = d / (SEG_DIR + ".tar.bz2")
        download(GH + "speaker-segmentation-models/" + tar.name, tar, "화자 구분", progress)
        with tarfile.open(tar) as t:
            member = t.getmember(SEG_DIR + "/model.onnx")
            t.extract(member, d)
        tar.unlink()
    download(GH + "speaker-recongition-models/" + EMB, d / EMB, "목소리 특징", progress)
    return d


def load_audio(path):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.run(cmd, capture_output=True, creationflags=flags)
    audio = np.frombuffer(p.stdout, dtype=np.float32)
    if p.returncode != 0 or audio.size < SR // 2:
        raise RuntimeError("소리를 읽을 수 없는 파일입니다. 음성이 들어 있는 파일인지 확인해 주세요.")
    return audio


def diarize(audio, d, count, progress):
    import sherpa_onnx
    threads = max(1, min(4, os.cpu_count() or 1))
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(d / SEG_DIR / "model.onnx")),
            num_threads=threads),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(d / EMB), num_threads=threads),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=count or -1, threshold=0.7),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("화자 구분 모델을 불러오지 못했습니다.")

    def callback(done, total):
        progress("화자 구분 중", done * 100 // max(total, 1))
        return 0

    result = sherpa_onnx.OfflineSpeakerDiarization(config).process(audio, callback=callback)
    return [(s.start, s.end, s.speaker) for s in result.sort_by_start_time()]


def arrange(segments, duration, max_len=20.0):
    """같은 사람의 이어진 말은 합치고, 너무 긴 말은 나눈다. 화자 번호는 등장 순서."""
    merged = []
    for start, end, who in segments:
        last = merged[-1] if merged else None
        if last and last[2] == who and start - last[1] < 1.0 and end - last[0] <= max_len:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end, who])
    if not merged:
        merged = [[0.0, duration, 0]]
    out, order = [], {}
    for start, end, who in merged:
        who = order.setdefault(who, len(order))
        pieces = max(1, int(np.ceil((end - start) / max_len)))
        step = (end - start) / pieces
        out += [(start + i * step, start + (i + 1) * step, who) for i in range(pieces)]
    return out


def recognizer(d, chunk):
    import sherpa_onnx
    files = {k: str(d / v) for k, v in asr_files(chunk).items()}
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"), num_threads=max(1, min(4, os.cpu_count() or 1)),
        sample_rate=SR, feature_dim=80, decoding_method="greedy_search", **files)


def transcribe(rec, samples):
    stream = rec.create_stream()
    stream.accept_waveform(SR, samples)
    stream.accept_waveform(SR, np.zeros(int(SR * 1.5), dtype=np.float32))
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    return rec.get_result(stream).strip()


def jamo(text):
    out = []
    for ch in text:
        n = ord(ch) - 0xAC00
        if 0 <= n < 11172:
            out += [("초", n // 588), ("중", n % 588 // 28)]
            if n % 28:
                out.append(("종", n % 28))
        else:
            out.append(("", ch))
    return out


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def find_wrong(texts, words):
    """등록 단어와 발음(자모)이 비슷하지만 다르게 적힌 부분을 {잘못: 바름}으로 돌려준다."""
    words = sorted({w.strip() for w in words if len(w.strip()) >= 2}, key=len, reverse=True)
    found = {}
    for token in {t for text in texts for t in re.findall(r"[가-힣]+", text)}:
        for w in words:
            if w in token:
                continue
            limit = 1 if len(w) <= 3 else 2
            for i in range(len(token) - len(w) + 1):
                part = token[i:i + len(w)]
                if part not in words and distance(jamo(part), jamo(w)) <= limit:
                    found.setdefault(part, w)
    return found


def analyze(path, count=0, words=(), progress=lambda step, pct: None):
    d = ensure_models(progress)
    progress("음성 추출 중", 0)
    audio = load_audio(path)
    duration = len(audio) / SR
    progress("화자 구분 중", 0)
    segments = arrange(diarize(audio, d, count, progress), duration)
    texts = {}
    for key, chunk in (("a", 32), ("b", 64)):
        label = f"받아쓰기 중 (chunk-{chunk})"
        progress(label, 0)
        rec = recognizer(d, chunk)
        texts[key] = []
        for i, (start, end, _) in enumerate(segments, 1):
            piece = audio[max(0, int((start - 0.15) * SR)):int((end + 0.15) * SR)]
            texts[key].append(transcribe(rec, piece))
            progress(label, i * 100 // len(segments))
    lines = [{"start": round(s, 2), "end": round(e, 2), "s": who, "a": texts["a"][i], "b": texts["b"][i]}
             for i, (s, e, who) in enumerate(segments) if texts["a"][i] or texts["b"][i]]
    if not lines:
        raise RuntimeError("받아쓸 말소리를 찾지 못했습니다.")
    order = {}
    for line in lines:
        line["s"] = order.setdefault(line["s"], len(order))
    progress("호칭 확인 중", 100)
    return {"duration": duration, "lines": lines,
            "wrong": find_wrong([l[k] for l in lines for k in "ab"], words)}
