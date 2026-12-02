# 구현 기록

- **송지성** · 뉴스 제목 분류를 주제로 정하고 실험 코드를 직접 실행함. 결과를 검산하고 오답을 분석했으며, 최종 시연 제목 5개와 예상 분야를 정함.
- **데이터 처리** · ‘터치’와 ‘터치종합’처럼 보도 표지만 다른 제목을 같은 그룹으로 묶음. 한광성 계약 기사는 원문을 대조해 초판과 종합판임을 확인하고, 학습용 종합판을 제외해 시험에 초판만 남김.
- **모델 비교** · A는 학습 데이터에서 가장 흔한 분야를 예측하는 기준선으로 사용함. B는 개별 단어를 사용하고, C는 이웃한 두 단어의 조합까지 사용함. B와 C는 같은 선형 SVM으로 학습함.
- **AI 활용** · 실험 코드 작성에 OpenAI Codex를 활용함. Codex로도 실험을 재실행해 결과와 오답을 대조했으며, 시연 예시 제안과 보고서 초안 정리에 활용함.
- **외부 라이브러리** · scikit-learn의 `TfidfVectorizer`로 뉴스 제목을 숫자 특징으로 변환하고, `LinearSVC`로 분야를 분류함. [TF-IDF 문서](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) · [선형 SVM 문서](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)

원문 제목은 연합뉴스, 분야 라벨과 주석은 KLUE YNAT v1.1에서 제공함. 발췌·정규화한 데이터에는 원본과 같은 CC BY-SA 4.0을 적용함. [데이터 출처](https://github.com/KLUE-benchmark/KLUE) · [라이선스](https://creativecommons.org/licenses/by-sa/4.0/)
