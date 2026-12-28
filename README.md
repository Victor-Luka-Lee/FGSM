# FGSM 적대적 공격 실습

Streamlit 화면에서 ResNet-50의 Top-5 분류 결과, FGSM 공격, 입력 변환 방어를 비교합니다. 모델은 CPU에서 실행합니다.

## 실행

Python 3.12 환경에서 다음 명령을 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

첫 실행 시 ImageNet-1K V2 가중치를 내려받습니다. 왼쪽 사이드바에서 이미지를 업로드하지 않으면 `images/sample.jpg`를 사용합니다. **① 분류** 탭에서는 224×224 입력 이미지와 Top-5 예측 막대 그래프를 확인할 수 있습니다. **② 공격** 탭에서는 FGSM 또는 I-FGSM(10회 반복, α=ε/4, 원본 기준 ε 범위 제한)을 선택합니다. 공격을 실행하면 이미지 3장, 예측 결과, PSNR을 보여주고 `results/adv.png`를 저장합니다. **최소 ε 찾기**는 선택한 방식으로 1/255부터 16/255까지 시도하며, 처음 예측이 바뀌는 값을 표로 보여줍니다. **③ 방어** 탭에서는 세션의 공격 이미지 또는 업로드한 PNG에 JPEG 압축, 가우시안 블러, 미디언 필터, 비트 깊이 감소, 50% 축소 후 확대를 적용하고 예측 결과를 비교합니다. PNG를 별도로 업로드한 경우 성공 판정의 원본 기준은 ① 분류 탭의 현재 이미지입니다.

## 확인

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
