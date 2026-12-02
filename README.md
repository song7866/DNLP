# DNLP | 한국어 뉴스 제목 분야 분류

건양대학교 딥러닝 자연어처리 · 송지성

연합뉴스 제목 한 줄을 7개 분야로 분류하는 실험. 단어만 사용할 때와 이웃한 두 단어를 함께 사용할 때의 성능을 비교했음.

## PyCharm에서 실행

프로젝트 폴더를 열고 하단 Terminal에서 실행. 실험 환경은 macOS, Python 3.13.5.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
python predict.py "자율주행차 보행자 인식 센서 개발"
```

첫 실행 시 연합뉴스 제목과 KLUE 주석이 담긴 원본 파일 2개(약 55 MB)를 내려받고 SHA-256 검증. 학습한 모델은 `.cache/`에 저장하며, 예측할 때 재사용. [원본 데이터](https://github.com/KLUE-benchmark/KLUE/tree/3efd98708a40ff49251fddde35453f8fbb11f536/klue_benchmark/ynat-v1.1) · [실험 설정](config.json)

## 데이터와 어휘

빈 제목은 제외하고, 같은 기사 ID나 정규화한 제목이 겹치는 원문 및 유사한 속보·후속 판본을 같은 그룹으로 묶었음. 그룹을 유지한 채 공식 train에서 학습·검증을 나눴음.

문자는 NFKC로 통일한 뒤 영문 대소문자를 구분하지 않고, 문장부호·공백을 경계로 단어를 추출했음. 학습 제목 2건 이상에 나온 단어를 등록. 나머지는 `<UNK>`(ID 0)로 처리했음.

## 실험 결과

공식 train에서 학습 41,045건과 검증 4,559건을 구성. 중복을 정리한 공식 dev 9,106건을 과제 시험용으로 사용. 학습 데이터로만 어휘와 IDF를 계산하고, 검증 macro-F1로 모델을 선택한 뒤 시험 성능을 비교했음.

| 모델 | 검증 정확도 | 검증 macro-F1 | 시험 정확도 | 시험 macro-F1 |
|---|---:|---:|---:|---:|
| A · 최빈 분야 ‘세계’ | 18.05% | 0.0437 | 9.17% | 0.0240 |
| **B · 단어 TF-IDF + 선형 SVM** | **80.74%** | **0.7929** | **70.31%** | **0.7083** |
| C · B에 인접 단어 쌍 추가 | 80.59% | 0.7917 | 68.93% | 0.6970 |

검증 macro-F1이 가장 높았던 B를 선택했음. [비교표 원본](results/metrics.csv) · [오답 10개](results/errors.md)

## 새 제목 5개 예측

[시연 파일](examples/demo_inputs.json)은 AI가 작성한 가상 제목 5개. 아래처럼 파일을 복사한 뒤, `title`에 직접 쓴 제목, `expected`에 실행 전 예상 분야, `author`에 작성자 입력. 개별 시연은 시험 점수에서 제외.

```bash
cp examples/demo_inputs.json examples/my_inputs.json
# 복사한 JSON의 다섯 항목을 직접 작성한 내용으로 수정한 뒤 실행
python predict.py --file examples/my_inputs.json --output results/my_predictions.csv
```

분야는 IT과학 / 경제 / 사회 / 생활문화 / 세계 / 스포츠 / 정치. [기존 시연 결과](results/demo_predictions.csv)

## 파일 안내

- [구현 코드](src/) · 분할, 어휘 구축, 모델 학습과 평가
- [어휘](vocab.json) · [토큰·ID 예시 3개](results/token_examples.json) · [분할·미등록어 요약](results/summary.json)
- [분야별 혼동행렬](results/confusion.csv) · 행은 정답, 열은 예측 분야
- 기사별 분할·예측, 분야별 F1, 길이별 검증 결과는 실행 후 `.cache/details/`에서 확인
- [구현 및 AI 활용 기록](changes.md)
