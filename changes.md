# 구현 기록

- **송지성** · 뉴스 제목 분류를 주제로 정하고 코드를 직접 실행해 예측 결과와 오답을 확인함. 최종 시연 제목 5개와 예상 분야를 정함.
- **데이터 처리** · ‘터치’와 ‘터치종합’처럼 보도 표지만 다른 제목을 같은 그룹으로 묶음. 한광성 계약 기사는 연합뉴스 원문을 대조해 초판과 종합판임을 확인했고, 시험에 초판만 남김.
- **모델 비교** · A는 가장 자주 등장한 분야를 예측하는 기준선으로 사용함. B와 C는 같은 선형 SVM을 사용하고, C에만 이웃한 두 단어의 조합을 추가해 비교함.
- **AI 활용** · 실험 코드 작성·재실행과 결과 검산, 오답 분석 등에 OpenAI Codex를 활용함. 보고서 관련 활용은 제출 PDF 4쪽에 기재함.
- **외부 라이브러리** · scikit-learn의 `TfidfVectorizer`로 제목을 숫자 특징으로 변환하고, `LinearSVC`로 분야를 분류함. [TF-IDF 문서](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) · [선형 SVM 문서](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)

원문 제목은 연합뉴스, 분야 라벨과 주석은 KLUE YNAT v1.1에서 제공함. 발췌·정규화한 데이터에는 원본과 같은 CC BY-SA 4.0을 적용함. [데이터 출처](https://github.com/KLUE-benchmark/KLUE) · [라이선스](https://creativecommons.org/licenses/by-sa/4.0/)
