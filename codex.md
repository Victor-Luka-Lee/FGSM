# FGSM 실습 프로젝트 규칙

- 모델은 `torchvision`의 ResNet-50과 `ResNet50_Weights.IMAGENET1K_V2` 가중치를 사용한다.
- 모델 실행과 FGSM 공격은 CPU에서만 수행한다.
- 웹 앱은 Streamlit으로 만들고, 앱 코드는 `app.py` 한 파일에 둔다.
- 입력 이미지는 공격 전에 정확히 224×224 픽셀로 맞춘다.
- FGSM은 0~1 범위의 이미지 텐서에서 수행하며, ImageNet 정규화는 모델의 `forward` 안에서 처리한다.
- 공격 결과 이미지는 다시 리사이즈하지 않고 PNG로만 저장하거나 다운로드한다.
- 코드 주석과 화면 문구는 한국어로 작성한다.
