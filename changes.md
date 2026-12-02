# 구현 기록

- **송지성** · 뉴스 제목 분류를 주제로 정하고, 코드를 직접 실행해 예측 결과를 확인함.
- **데이터 처리** · 같은 기사의 속보와 후속 보도를 한 그룹으로 묶어 학습·검증·시험 데이터에 나뉘어 들어가지 않도록 함.
- **모델 비교** · 단어 하나씩만 사용한 모델과 이웃한 두 단어의 조합까지 사용한 모델을 비교함.
- **GPT 활용** · 실험 코드 작성·재실행, 결과 검토, 시연 제목 5개 생성, 기존 PPT 초안 작성에 활용함.
- **참고 자료** · 특징 추출에는 scikit-learn의 [TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction), 분류에는 [선형 SVM](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)을 사용함.

원문 제목은 연합뉴스, 분야 라벨과 주석은 KLUE YNAT v1.1에서 제공함. 발췌·정규화한 데이터에는 원본과 같은 CC BY-SA 4.0을 적용함. [데이터 출처](https://github.com/KLUE-benchmark/KLUE) · [라이선스](https://creativecommons.org/licenses/by-sa/4.0/)
