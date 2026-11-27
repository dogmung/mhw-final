"""모델 파일을 읽기 위한 최소 모듈.

models/final_ulsan.joblib 의 보정기는 B 저장소의 `b_final.Platt` 클래스로 저장돼 있다.
joblib 이 같은 이름의 클래스를 찾을 수 있도록, 계산은 B 의 해양열파/mhw_01/src/b_final.py 와
똑같이 옮겨 둔다 (학습 코드는 옮기지 않는다 — 앱은 추론만 한다).
"""
import numpy as np


class Platt:
    """logit(p) 위의 1차원 로지스틱. IsotonicRegression 과 같은 .predict(p) 인터페이스."""

    def fit(self, p, y):  # 앱에서는 부르지 않는다
        from sklearn.linear_model import LogisticRegression
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(self._z(p), np.asarray(y).astype(int))
        return self

    @staticmethod
    def _z(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict(self, p):
        return self.lr_.predict_proba(self._z(p))[:, 1]
