# DNLP · 뉴스 제목 분야 분류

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

빈 제목과 중복 기사를 제외했음. 기존 기사 ID·제목 비교에 더해, 발행일이 같고 보도 표지(속보·1보·2보·종합·종합2보 등)와 공백·문장부호를 정리한 제목 전체가 일치하면 같은 그룹에 넣었음. 예를 들어 ‘네이버 CEO 아름다운 바통 터치’와 ‘네이버 CEO 아름다운 바통 터치종합’은 학습 그룹 하나에 들어감. 이 규칙은 분할에만 사용하며 모델에는 원래 제목을 입력함.

공식 dev와 겹치는 그룹은 시험용으로 우선 배정하고 해당 그룹의 공식 train 행은 제외했음. 나머지 공식 train 기사는 같은 그룹이 학습·검증 양쪽에 들어가지 않도록 분할했음. 수정 전 양쪽에 걸쳐 있던 같은 날의 제목 변형 8개 그룹(9쌍)은 재분할 후 모두 한쪽에만 포함됐음. 제목을 크게 바꿔 쓴 후속 보도는 별도 그룹으로 남을 수 있음.

문자는 NFKC로 통일한 뒤 영문 대소문자를 구분하지 않고, 문장부호·공백을 경계로 단어를 추출했음. 학습 제목 2건 이상에 나온 단어를 등록. 나머지는 `<UNK>`(ID 0)로 처리했음.

## 실험 결과

공식 train을 학습 41,040건과 검증 4,564건으로 나누고, 중복을 정리한 공식 dev 9,106건을 시험에 사용했음. 세 모델에 같은 분할을 적용하고, 어휘와 IDF는 학습 제목에서만 계산했음.

| 모델 | 입력과 분류 방식 | 검증 정확도 | 검증 macro-F1 | 시험 정확도 | 시험 macro-F1 |
|---|---|---:|---:|---:|---:|
| A | 최빈 분야 기준선 | 17.55% | 0.0427 | 9.17% | 0.0240 |
| B | 단어 TF-IDF + 선형 SVM | 80.94% | 0.7939 | 70.65% | 0.7126 |
| C | 단어 및 인접 단어 쌍 TF-IDF + 선형 SVM | 81.20% | 0.7963 | 69.29% | 0.7002 |

검증 macro-F1을 기준으로 모델 C를 선택했음. 시험 제목 9,106건 중 6,310건을 맞혔음. [전체 비교표 CSV](results/metrics.csv) · [오답 10건](results/errors.md)

## 새 제목 5개 예측

[시연 제목과 예측 결과](examples/demo.json)에 송지성이 제공한 모빌리티 뉴스 제목 5개와 실행 전 예상 분야(`expected`), 모델의 실제 예측(`prediction`)을 담았음. 직접 시연하려면 파일을 복사해 `title`에 새 제목, `expected`에 예상 분야, `author`에 작성자를 입력. 모델은 제목만 읽어 분야를 예측하며 시연 결과는 시험 점수에서 제외.

```bash
cp examples/demo.json examples/my_inputs.json
# 복사한 파일의 제목 5개를 수정한 뒤 실행
python predict.py --file examples/my_inputs.json --output results/my_predictions.csv
```

분야는 IT과학 / 경제 / 사회 / 생활문화 / 세계 / 스포츠 / 정치.

## 파일 안내

- [구현 코드](src/) · 분할, 어휘 구축, 모델 학습과 평가
- [어휘](vocab.json) · [토큰·ID 예시 3개](results/token_examples.json) · [분할·미등록어 요약](results/summary.json)
- [분야별 혼동행렬](results/confusion.csv) · 행은 정답, 열은 예측 분야
- 기사별 분할·예측, 분야별 F1, 길이별 검증 결과는 실행 후 `.cache/details/`에서 확인
- [구현 및 AI 활용 기록](changes.md)
