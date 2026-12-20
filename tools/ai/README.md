# OV5647 실시간 물체 검출 (YOLO11n, CPU)

E850-96 CPU(Cortex-A55 8코어)에서 ONNX Runtime 또는 ncnn으로 YOLO11n을 돌린다. 카메라 영상(HDMI, 웹)에 박스와 이름을 그린다. NPU는 없고, GPU는 쓰지 않는다.

| 파일 | 실행 위치 | 하는 일 |
|---|---|---|
| `bench.py` | 보드 | ONNX 모델의 추론 시간을 스레드 수별로 잰다 |
| `ovdetect.py` | 보드 | `ov5647-cap.py --share`가 쓰는 320×240 프레임으로 검출하고, 결과를 JSON으로 쓴다. ONNX와 ncnn(`.param`) 모두 쓸 수 있다. `--bench N`은 전처리·추론·후처리 시간을 잰다 |
| `profile.py` | 보드/PC | onnxruntime 노드별 시간(`--csv`) |
| `ncnn_profile.py` | 보드/PC | ncnn 층별 시간, FLOPs, 바이트(`--csv`) |
| `ncnn_bench.py` | 보드/PC | ncnn FP32/FP16 시간, ONNX 출력과의 차이 |
| `roofmodels.py` | WSL | 천장 측정 모델(MatMul, 3×3 Conv, Add) |
| `roofline.py`, `roofline_html.py` | WSL | 노드별 roofline 표, PNG, 마우스를 올려 보는 HTML |
| `dfl_rewrite.py` | WSL | DFL Softmax를 마지막 축으로 옮긴다(출력 동일) |
| `dfl_cut.py` | WSL | DFL과 박스 계산을 모델 밖으로 뺀다(`ovdetect.py`가 기준을 넘은 후보만 계산) |
| `../linux510/ov5647-cap.py` | 보드 | `--share FILE`: 프레임 공유, `--overlay FILE`: 박스 그리기, `--flip`: 180° 회전 |
| `../wsl/acmpushw.py` | Windows | 큰 파일을 COM 포트로 보낸다(약 2.7 MB/s) |

## 모델 만들기 (WSL)

```sh
sudo apt-get install -y python3-venv python3-pip          # 별도 터미널, 한 번
mkdir -p ~/e850-build/ai && cd ~/e850-build/ai && python3 -m venv venv
./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
./venv/bin/pip install ultralytics onnx onnxslim onnxruntime
./venv/bin/yolo export model=yolo11n.pt format=onnx imgsz=320 simplify=True && mv yolo11n.onnx yolo11n-320.onnx
```

## 보드 준비

```sh
apt-get install -y --no-install-recommends python3-pip python3-venv python3-pil fonts-dejavu-core   # 시계가 맞아야 한다
python3 -m venv --system-site-packages /opt/ai && /opt/ai/bin/pip install onnxruntime
```

Windows에서 파일을 보낸다.

```text
python acmpushw.py COM5 yolo11n-320.onnx /opt/ai/models/yolo11n-320.onnx
python acmpushw.py COM5 ovdetect.py /opt/ai/ovdetect.py
python acmpushw.py COM5 ov5647-cap.py /usr/local/bin/ov5647-cap.py
```

## 실행

```sh
modprobe fimc-is && modprobe is-cis-ov5647
systemd-run --unit=ovlive /usr/local/bin/ov5647-cap.py --live -n 0 -b 8 --flip --share /dev/shm/ovframe --overlay /dev/shm/ovdet.json
systemd-run --unit=ovdetect /opt/ai/bin/python -u /opt/ai/ovdetect.py
systemd-run --unit=ovweb python3 /var/tmp/ovweb.py --port 8080 --allow <PC 주소>
journalctl -u ovdetect -f                      # 초당 검출 수와 찾은 물체
systemctl stop ovdetect ovlive ovweb           # 끄기
```

## 측정 (2026-12-20)

`bench.py`, yolo11n, 무작위 입력이다. 각 칸은 한 장 처리 시간의 중앙값이다.

| 스레드 | 1 | 2 | 4 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| 320×320 | 356 ms | 197 ms | 127 ms | 100 ms | 91 ms | 91 ms |
| 640×640 | 1428 ms | 778 ms | 484 ms | | | 312 ms |

카메라와 함께 돌리면 결과가 이렇다(320, 6스레드).

| 항목 | 값 |
|---|---|
| 검출 속도 | 7.5~8.5 fps (한 장 117~133 ms) |
| 실시간 영상 | 47 fps, `--flip`이면 44 fps (검출 없이는 52~56 fps) |

- 이번 보드는 센서가 거꾸로 달려 있다. `--flip` 없이는 거꾸로 된 얼굴을 사람으로 찾지 못했다(한 프레임 관찰).
- `--flip`을 켜자 `person` 83%, `cell phone`을 찾았다.

## ncnn (지금 실시간에 쓰는 것)

```sh
./venv/bin/yolo export model=yolo11n.pt format=ncnn imgsz=320       # WSL: yolo11n_ncnn_model/model.ncnn.{param,bin}
/opt/ai/bin/pip install ncnn                                        # 보드: aarch64 wheel이 있다
systemd-run --unit=ovdetect -p WorkingDirectory=/opt/ai /opt/ai/bin/python -u /opt/ai/ovdetect.py \
    --model /opt/ai/models/yolo11n-320.ncnn.param --threads 4      # FP16. --fp32로 끈다
```

- 보드에서 ncnn FP16은 4스레드 52~56 ms다. 6스레드도 같은 속도이고, 7~8스레드는 7~12배 느려진다(카메라·웹과 코어 경쟁으로 추정).
- 버스 사진(`/var/tmp/busframe`, `--share`로 넣는다)에서 검출 결과가 onnxruntime과 같았다. FP16은 박스가 1.3 px 이내로 달랐다.

## roofline 그리기

```sh
# 보드: 천장과 노드별 시간
/opt/ai/bin/python bench.py models/roof-matmul.onnx --threads 6        # 2.147 GFLOP / 시간
/opt/ai/bin/python bench.py models/roof-add.onnx --threads 6           # 128 MiB / 시간
/opt/ai/bin/python profile.py models/yolo11n-320.onnx --threads 6 --csv /var/tmp/nodes.csv
/opt/ai/bin/python ncnn_profile.py models/yolo11n-320.ncnn.param --threads 4 --csv /var/tmp/ncnn-fp16.csv
# WSL: 그림
./venv/bin/python roofline.py yolo11n-320.onnx nodes.csv --peak 30.5 --bw 8.55 --out out/
./venv/bin/python roofline.py - ncnn-fp16.csv --dtype fp16 --peak 27.6 --peak2 55.2 --bw 8.55 --out out-ncnn/
```

- 천장은 같은 엔진으로 잰 실측값이다(하드웨어 이론값 아님). 흔들림이 큰 PC에 맞춰 최고 기록을 쓴다.
- ncnn은 3×3 stride-1 Conv에 Winograd를 쓴다. 그래서 직접 방식으로 센 FLOPs로는 천장 위에 찍힌다.
- 결과와 해석은 [docs 11.51](../../docs/E85096-LINUX510-BOOT.md)에 있다.
