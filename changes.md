# 구현 기록

**송지성** · 개인 과제 주제로 KLUE YNAT 뉴스 제목 분야 분류 선택, 표를 활용한 보고서 형식 지정

**OpenAI Codex** · 전처리·학습·평가 코드 작성 및 실행, 결과 검산, 오답 해석, 보고서 초안 작성에 활용. 시연 제목 5개도 AI가 작성했으며, 입력 파일의 `author`에 출처 표기.

## 구현한 내용과 이유

- **기사 단위 분할** · 같은 기사나 일부 표현을 바꾼 판본이 학습과 평가에 함께 들어가는 문제를 줄이기 위해 기사 ID와 제목을 기준으로 그룹화.
- **어휘와 모델** · 학습 제목 두 건 이상에 등장한 어절을 어휘에 등록. 단독 어절과 인접 어절 쌍의 효과를 비교하려고 B·C의 분류기와 규제 설정을 동일하게 고정.
- **추가 분석** · 같은 검증 제목에서 B와 C 중 어느 쪽만 맞혔는지 집계. 선택 모델은 제목 길이·미등록어 유무별 정확도를 계산하고, 시험 오답 10개에서 단어별 점수 기여와 주석자의 판단을 대조.
- **사용한 라이브러리** · TF-IDF 계산, 선형 SVM 학습, 분류 지표는 scikit-learn 사용. 데이터 분할 절차, 입력 변환, 오답 추출과 결과 저장은 과제에 맞게 구성. [TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) · [선형 SVM](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)

원문 제목은 연합뉴스, 분야 라벨과 주석은 KLUE YNAT v1.1. 발췌·정규화한 데이터와 가공본은 원본과 동일한 CC BY-SA 4.0 적용. [KLUE 원 논문](https://arxiv.org/abs/2105.09680) · [데이터 출처](https://github.com/KLUE-benchmark/KLUE) · [라이선스](https://creativecommons.org/licenses/by-sa/4.0/)
