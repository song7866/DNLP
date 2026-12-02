# 구현 기록

- **송지성** · 과제 주제와 보고서 형식을 정했음.
- **구현** · 같은 기사의 속보와 후속 보도를 묶어 분할했음. 단어 하나만 쓸 때와 이웃한 두 단어도 쓸 때를 비교했음.
- **AI 활용** · OpenAI Codex로 코드를 작성·실행했고, 결과 검산과 오답 분석, 보고서 초안, 시연 제목 5개 작성에 활용했음.
- **참고 자료** · scikit-learn의 [TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)와 [선형 SVM](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)을 사용했음.

원문 제목은 연합뉴스, 분야 라벨과 주석은 KLUE YNAT v1.1에서 제공함. 발췌·정규화한 데이터에는 원본과 같은 CC BY-SA 4.0을 적용함. [데이터 출처](https://github.com/KLUE-benchmark/KLUE) · [라이선스](https://creativecommons.org/licenses/by-sa/4.0/)
