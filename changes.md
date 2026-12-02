# 구현 기록

- **송지성** · 과제 주제와 보고서 형식을 정함. 코드를 직접 실행하고 결과를 검산했으며, 오답을 분석하고 보고서 초안을 작성함.
- **구현** · 같은 기사의 속보와 후속 보도를 묶어 분할했음. 단어 하나만 쓸 때와 이웃한 두 단어도 쓸 때를 비교했음.
- **GPT 활용** · 실험 코드와 시연용 뉴스 제목 5개를 작성하는 데 사용함. GPT로도 코드를 재실행해 결과를 확인했고, 오답 해석과 보고서 문안 작성에 활용함.
- **참고 자료** · scikit-learn의 [TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)와 [선형 SVM](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)을 사용했음.

원문 제목은 연합뉴스, 분야 라벨과 주석은 KLUE YNAT v1.1에서 제공함. 발췌·정규화한 데이터에는 원본과 같은 CC BY-SA 4.0을 적용함. [데이터 출처](https://github.com/KLUE-benchmark/KLUE) · [라이선스](https://creativecommons.org/licenses/by-sa/4.0/)
