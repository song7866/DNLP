# 구현·참고 기록

- **개인 과제** · 송지성이 뉴스 제목 분류를 주제로 선택하고 보고서 구성을 정했음.
- **구현** · 비슷한 기사 제목을 묶어 데이터를 분할하고, 학습 제목으로 어휘를 만들었음. 단어만 썼을 때와 이웃한 두 단어까지 썼을 때의 성능을 비교했음.
- **AI 사용** · OpenAI Codex로 전처리·학습·평가 코드를 작성하고 실행했음. 결과 검산, 오답 해석, 보고서 초안과 시연 제목 5개 작성에도 사용했음.
- **참고 코드** · 특징 추출과 분류에는 scikit-learn을 사용했음. [TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) · [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)

원문 제목은 연합뉴스, 분야 라벨과 주석은 KLUE YNAT v1.1에서 제공함. 발췌·정규화한 데이터에는 원본과 같은 CC BY-SA 4.0을 적용함. [데이터 출처](https://github.com/KLUE-benchmark/KLUE) · [라이선스](https://creativecommons.org/licenses/by-sa/4.0/)
