"""모델 파일을 읽기 위한 최소 모듈.

final_ulsan.joblib 의 보정기는 B 코드의 `b_final.Platt` 로 저장돼 있어, 같은 이름의 클래스가 있어야 읽힌다.
계산은 해양열파/mhw_01/src/b_final.py 의 Platt 과 같다 (학습 코드는 두지 않는다 — 앱은 추론만 한다).
"""
import numpy as np


class Platt:
    @staticmethod
    def _z(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict(self, p):
        return self.lr_.predict_proba(self._z(p))[:, 1]
