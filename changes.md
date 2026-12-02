# 구현 기록

- **송지성** · 뉴스 제목 분류를 주제로 정하고, 코드를 직접 실행해 예측 결과를 확인함.
- **데이터 처리** · 같은 발행일의 기사 제목에서 앞뒤 보도 표지를 정리한 뒤 같은 판본을 묶음. ‘터치’와 ‘터치종합’처럼 붙여 쓴 표지를 놓친 문제를 수정하고, 기존 교차 9쌍이 한 분할에 들어갔는지 확인함.
- **모델 비교** · 단어 하나씩만 사용한 모델과 이웃한 두 단어의 조합까지 사용한 모델을 같은 데이터에서 비교함.
- **AI 활용** · OpenAI Codex로 실험 코드 작성·재실행과 결과 검산, 오답 분석, 초기 시연 예시와 소재 제안, 보고서 초안 작성과 표·예시 갱신을 진행함. 최종 시연 제목 5개와 예상 분야는 송지성이 제공함.
- **참고 자료** · 특징 추출에는 scikit-learn의 [TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction), 분류에는 [선형 SVM](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)을 사용함.

원문 제목은 연합뉴스, 분야 라벨과 주석은 KLUE YNAT v1.1에서 제공함. 발췌·정규화한 데이터에는 원본과 같은 CC BY-SA 4.0을 적용함. [데이터 출처](https://github.com/KLUE-benchmark/KLUE) · [라이선스](https://creativecommons.org/licenses/by-sa/4.0/)
