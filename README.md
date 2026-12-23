# 화자별 받아쓰기 (SpeakerTranscriber)

음성·영상 파일을 화자별로 나누어 받아쓰는 Windows 프로그램입니다. 파일은 PC 안에서만 처리합니다.

## 내려받기
[SpeakerTranscriber.exe](https://github.com/kkukky/SpeakerTranscriber/releases/latest/download/SpeakerTranscriber.exe)

- 처음 분석할 때 모델 약 370MB를 내려받습니다(인터넷 필요).
- 서명되지 않은 프로그램이라 Windows 경고가 뜨면 `추가 정보` → `실행`을 누릅니다.
- 창이 뜨지 않으면 Microsoft Edge WebView2 런타임이 필요합니다.

## 사용한 것
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache-2.0)
- 받아쓰기 모델: [kangkyu/icefall-asr-ko-streaming-zipformer-174m](https://huggingface.co/kangkyu/icefall-asr-ko-streaming-zipformer-174m) (Apache-2.0, AI-Hub 데이터 이용 조건은 모델 설명 참고)
- 화자 구분: pyannote segmentation 3.0, 3D-Speaker
- FFmpeg (imageio-ffmpeg 포함본)
