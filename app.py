import io
import hashlib
import math
from pathlib import Path
from typing import Callable

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from torchvision.transforms import functional as TF
from torchvision.models import ResNet50_Weights, resnet50


SAMPLE_IMAGE = Path(__file__).parent / "images" / "sample.jpg"
RESULT_IMAGE = Path(__file__).parent / "results" / "adv.png"
MAX_EPSILON_STEPS = 16


class NormalizedResNet(torch.nn.Module):
    def __init__(self, backbone: torch.nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.backbone((image - self.mean) / self.std)


def prepare_image(image: Image.Image) -> torch.Tensor:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    return TF.to_tensor(image).unsqueeze(0)


def fgsm_attack(
    model: torch.nn.Module, image: torch.Tensor, target_class: int, epsilon: float
) -> torch.Tensor:
    attack_input = image.detach().clone().requires_grad_(True)
    target = torch.tensor([target_class], dtype=torch.long, device="cpu")
    loss = F.cross_entropy(model(attack_input), target)
    gradient = torch.autograd.grad(loss, attack_input)[0]
    return (attack_input + epsilon * gradient.sign()).clamp(0, 1).detach()


def ifgsm_attack(
    model: torch.nn.Module, image: torch.Tensor, target_class: int, epsilon: float
) -> torch.Tensor:
    target = torch.tensor([target_class], dtype=torch.long, device="cpu")
    lower = (image - epsilon).clamp(0, 1)
    upper = (image + epsilon).clamp(0, 1)
    attacked = image.detach().clone()
    alpha = epsilon / 4
    for _ in range(10):
        step_input = attacked.detach().requires_grad_(True)
        loss = F.cross_entropy(model(step_input), target)
        gradient = torch.autograd.grad(loss, step_input)[0]
        attacked = (step_input + alpha * gradient.sign()).clamp(min=lower, max=upper).detach()
    return attacked


def run_attack(
    model: torch.nn.Module, image: torch.Tensor, target_class: int, epsilon: float, method: str
) -> torch.Tensor:
    if method == "FGSM":
        return fgsm_attack(model, image, target_class, epsilon)
    if method == "I-FGSM(반복 FGSM)":
        return ifgsm_attack(model, image, target_class, epsilon)
    raise ValueError("지원하지 않는 공격 방식입니다.")


def find_minimum_epsilon(
    model: torch.nn.Module,
    image: torch.Tensor,
    categories: list[str],
    original_class: int,
    method: str,
    max_steps: int = MAX_EPSILON_STEPS,
    on_step: Callable[[int], None] | None = None,
) -> list[dict]:
    trials = []
    for epsilon_steps in range(1, max_steps + 1):
        attacked = run_attack(model, image, original_class, epsilon_steps / 255, method)
        class_index, class_name, confidence = predict_topk(model, attacked, categories, k=1)[0]
        changed = class_index != original_class
        trials.append(
            {
                "epsilon_steps": epsilon_steps,
                "class_index": class_index,
                "class_name": class_name,
                "confidence": confidence,
                "changed": changed,
            }
        )
        if on_step is not None:
            on_step(epsilon_steps)
        if changed:
            break
    return trials


def to_png_bytes(image: torch.Tensor) -> bytes:
    output = io.BytesIO()
    TF.to_pil_image(image.squeeze(0).detach().cpu()).save(output, format="PNG")
    return output.getvalue()


def calculate_psnr(original: torch.Tensor, attacked: torch.Tensor) -> float:
    mse = torch.mean((original - attacked).square()).item()
    return math.inf if mse == 0 else 10 * math.log10(1 / mse)


def save_attack_png(image: torch.Tensor, path: Path) -> bytes:
    data = to_png_bytes(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def apply_defense(
    image: torch.Tensor,
    method: str,
    jpeg_quality: int = 75,
    sigma: float = 1.0,
    bit_depth: int = 4,
) -> torch.Tensor:
    if method == "비트 깊이 감소":
        levels = 2**bit_depth - 1
        return (image * levels).round().div(levels).clamp(0, 1)

    pil_image = TF.to_pil_image(image.squeeze(0).detach().cpu())
    if method == "JPEG 압축":
        buffer = io.BytesIO()
        pil_image.save(buffer, format="JPEG", quality=jpeg_quality)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            defended = compressed.convert("RGB")
    elif method == "가우시안 블러":
        defended = pil_image.filter(ImageFilter.GaussianBlur(radius=sigma))
    elif method == "미디언 필터":
        defended = pil_image.filter(ImageFilter.MedianFilter(size=3))
    elif method == "축소 후 확대(50%)":
        defended = pil_image.resize((112, 112), Image.Resampling.BILINEAR)
        defended = defended.resize((224, 224), Image.Resampling.BILINEAR)
    else:
        raise ValueError("지원하지 않는 방어 방법입니다.")
    return TF.to_tensor(defended).unsqueeze(0)


def predict_top3(
    model: torch.nn.Module, image: torch.Tensor, categories: list[str]
) -> list[tuple[int, str, float]]:
    return predict_topk(model, image, categories, k=3)


def predict_topk(
    model: torch.nn.Module, image: torch.Tensor, categories: list[str], k: int
) -> list[tuple[int, str, float]]:
    with torch.no_grad():
        probabilities = model(image).softmax(dim=1)[0]
        confidences, indices = probabilities.topk(k)
    return [
        (index.item(), categories[index.item()], confidence.item())
        for index, confidence in zip(indices, confidences)
    ]


@st.cache_resource
def load_model() -> tuple[NormalizedResNet, list[str]]:
    weights = ResNet50_Weights.IMAGENET1K_V2
    backbone = resnet50(weights=weights).cpu().eval()
    model = NormalizedResNet(backbone).cpu().eval()
    model.requires_grad_(False)
    return model, weights.meta["categories"]


def main() -> None:
    st.set_page_config(page_title="AI의 눈을 속여라 - FGSM 공격·방어 실습실", layout="wide")
    st.title("AI의 눈을 속여라 - FGSM 공격·방어 실습실")
    st.caption("ResNet-50 · ImageNet-1K V2 가중치 · CPU 실행")

    with st.sidebar:
        uploaded = st.file_uploader("이미지 업로드 (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if uploaded is None:
            st.caption("업로드한 이미지가 없어 images/sample.jpg를 사용합니다.")

    source = uploaded if uploaded is not None else SAMPLE_IMAGE
    try:
        with Image.open(source) as opened:
            image = prepare_image(opened)
    except (OSError, ValueError) as error:
        st.error(f"이미지를 열 수 없습니다: {error}")
        st.stop()

    with st.spinner("ResNet-50 가중치를 불러오는 중입니다..."):
        model, categories = load_model()

    top5 = predict_topk(model, image, categories, k=5)
    original_prediction = top5[0]
    image_key = hashlib.sha256(image.numpy().tobytes()).hexdigest()
    if "attack_result" in st.session_state:
        if st.session_state["attack_result"]["source_key"] != image_key:
            del st.session_state["attack_result"]
    if "epsilon_search" in st.session_state:
        if st.session_state["epsilon_search"]["source_key"] != image_key:
            del st.session_state["epsilon_search"]

    classification_tab, attack_tab, defense_tab = st.tabs(["① 분류", "② 공격", "③ 방어"])
    with classification_tab:
        image_column, chart_column = st.columns([1, 2])
        with image_column:
            st.subheader("입력 이미지")
            st.image(TF.to_pil_image(image[0]), caption="224×224 입력 이미지", width=224)
        with chart_column:
            st.subheader("Top-5 예측")
            chart_data = [
                {"클래스명": name, "신뢰도 (%)": confidence * 100}
                for _, name, confidence in top5
            ]
            st.bar_chart(
                chart_data,
                x="클래스명",
                y="신뢰도 (%)",
                horizontal=True,
                sort=False,
                height=300,
            )
    with attack_tab:
        st.subheader("FGSM / I-FGSM 공격")
        method = st.radio("공격 방식", ["FGSM", "I-FGSM(반복 FGSM)"], horizontal=True)
        epsilon_steps = st.slider("ε (단위: /255)", min_value=0, max_value=MAX_EPSILON_STEPS, value=4)
        if "epsilon_search" in st.session_state:
            if st.session_state["epsilon_search"]["method"] != method:
                del st.session_state["epsilon_search"]

        if st.button("공격 실행", type="primary"):
            with st.spinner("공격 이미지를 계산하는 중입니다..."):
                attacked = run_attack(model, image, original_prediction[0], epsilon_steps / 255, method)
                attacked_prediction = predict_topk(model, attacked, categories, k=1)[0]
                png_bytes = save_attack_png(attacked, RESULT_IMAGE)
            st.session_state["attack_result"] = {
                "source_key": image_key,
                "method": method,
                "epsilon_steps": epsilon_steps,
                "image": attacked,
                "original_prediction": original_prediction,
                "attacked_prediction": attacked_prediction,
                "psnr": calculate_psnr(image, attacked),
                "png_bytes": png_bytes,
            }

        if st.button("최소 ε 찾기"):
            progress = st.progress(0, text="최소 ε를 찾는 중입니다...")

            def update_progress(step: int) -> None:
                progress.progress(step / MAX_EPSILON_STEPS, text=f"ε = {step}/255 확인 중...")

            trials = find_minimum_epsilon(
                model,
                image,
                categories,
                original_prediction[0],
                method,
                on_step=update_progress,
            )
            progress.empty()
            st.session_state["epsilon_search"] = {
                "source_key": image_key,
                "method": method,
                "trials": trials,
            }

        if "epsilon_search" in st.session_state:
            search = st.session_state["epsilon_search"]
            trials = search["trials"]
            st.subheader("최소 ε 탐색 결과")
            st.caption(f"공격 방식: {search['method']} · 탐색 범위: 1~{MAX_EPSILON_STEPS}/255")
            if trials[-1]["changed"]:
                st.success(f"처음으로 예측이 바뀐 값: ε = {trials[-1]['epsilon_steps']}/255")
            else:
                st.warning(f"ε = {MAX_EPSILON_STEPS}/255까지 예측이 바뀌지 않았습니다.")
            st.table(
                [
                    {
                        "ε": f"{trial['epsilon_steps']}/255",
                        "공격 후 클래스": trial["class_name"],
                        "신뢰도": f"{trial['confidence']:.2%}",
                        "예측": "변경" if trial["changed"] else "유지",
                    }
                    for trial in trials
                ]
            )

        if "attack_result" in st.session_state:
            result = st.session_state["attack_result"]
            attacked = result["image"]
            used_epsilon = result["epsilon_steps"] / 255
            noise_scale = max(used_epsilon, 1 / 255)
            noise_preview = (0.5 + (attacked - image) / (2 * noise_scale)).clamp(0, 1)

            st.caption(f"최근 실행: {result['method']} · ε = {result['epsilon_steps']}/255")
            original_column, noise_column, attacked_column = st.columns(3)
            with original_column:
                st.image(TF.to_pil_image(image[0]), caption="원본", width=224)
            with noise_column:
                st.image(TF.to_pil_image(noise_preview[0]), caption="노이즈 (표시용 증폭)", width=224)
            with attacked_column:
                st.image(TF.to_pil_image(attacked[0]), caption="공격 이미지", width=224)

            before_column, after_column = st.columns(2)
            with before_column:
                _, name, confidence = result["original_prediction"]
                st.metric("원본 예측", name)
                st.markdown(f"### 신뢰도 {confidence:.2%}")
            with after_column:
                _, name, confidence = result["attacked_prediction"]
                st.metric("공격 후 예측", name)
                st.markdown(f"### 신뢰도 {confidence:.2%}")

            if result["original_prediction"][0] != result["attacked_prediction"][0]:
                st.markdown(
                    '<span style="display:inline-block;background:#b91c1c;color:white;'
                    'border-radius:999px;padding:0.35rem 0.9rem;font-weight:700">공격 성공!</span>',
                    unsafe_allow_html=True,
                )

            psnr = result["psnr"]
            st.metric("PSNR", "∞ dB" if math.isinf(psnr) else f"{psnr:.2f} dB")
            st.caption("공격 이미지를 results/adv.png에 저장했습니다.")
            st.download_button(
                "공격 이미지 PNG 다운로드",
                data=result["png_bytes"],
                file_name="adv.png",
                mime="image/png",
            )
    with defense_tab:
        st.subheader("입력 변환 방어")
        defense_input = None
        defense_original_prediction = original_prediction
        if "attack_result" in st.session_state:
            attack_result = st.session_state["attack_result"]
            defense_input = attack_result["image"]
            defense_original_prediction = attack_result["original_prediction"]
            st.caption("② 공격 탭에서 만든 공격 이미지를 사용합니다.")
        else:
            defense_upload = st.file_uploader("공격 이미지 PNG 업로드", type=["png"], key="defense_png")
            if defense_upload is not None:
                st.caption("방어 성공 기준은 ① 분류 탭의 현재 원본 예측입니다.")
                try:
                    with Image.open(defense_upload) as opened:
                        defense_input = prepare_image(opened)
                except (OSError, ValueError) as error:
                    st.error(f"PNG 이미지를 열 수 없습니다: {error}")
            else:
                st.info("② 공격 탭에서 공격을 실행하거나 공격 이미지 PNG를 업로드하세요.")

        defense_methods = [
            "JPEG 압축",
            "가우시안 블러",
            "미디언 필터",
            "비트 깊이 감소",
            "축소 후 확대(50%)",
        ]
        defense_method = st.selectbox("방어 방법", defense_methods)
        jpeg_quality = 75
        sigma = 1.0
        bit_depth = 4
        if defense_method == "JPEG 압축":
            jpeg_quality = st.slider("JPEG 품질", min_value=10, max_value=95, value=75)
        elif defense_method == "가우시안 블러":
            sigma = st.slider("가우시안 σ", min_value=0.5, max_value=2.0, value=1.0, step=0.1)
        elif defense_method == "비트 깊이 감소":
            bit_depth = st.slider("비트 깊이", min_value=3, max_value=8, value=4)

        if defense_input is not None:
            defense_input_key = hashlib.sha256(defense_input.numpy().tobytes()).hexdigest()
            if "defense_result" in st.session_state:
                previous = st.session_state["defense_result"]
                if previous["input_key"] != defense_input_key or previous["original_key"] != image_key:
                    del st.session_state["defense_result"]
        else:
            st.session_state.pop("defense_result", None)

        if st.button("방어 적용", type="primary", disabled=defense_input is None):
            with st.spinner("방어 후 예측을 계산하는 중입니다..."):
                defended = apply_defense(
                    defense_input,
                    defense_method,
                    jpeg_quality=jpeg_quality,
                    sigma=sigma,
                    bit_depth=bit_depth,
                )
                attacked_prediction = predict_topk(model, defense_input, categories, k=1)[0]
                defended_prediction = predict_topk(model, defended, categories, k=1)[0]
            st.session_state["defense_result"] = {
                "input_key": defense_input_key,
                "original_key": image_key,
                "method": defense_method,
                "image": defended,
                "attacked_prediction": attacked_prediction,
                "defended_prediction": defended_prediction,
                "original_prediction": defense_original_prediction,
            }

        if "defense_result" in st.session_state and defense_input is not None:
            result = st.session_state["defense_result"]
            st.caption(f"최근 적용한 방법: {result['method']}")
            attacked_column, defended_column = st.columns(2)
            with attacked_column:
                st.image(TF.to_pil_image(defense_input[0]), caption="공격 이미지", width=224)
                _, name, confidence = result["attacked_prediction"]
                st.metric("공격 이미지 예측", name)
                st.markdown(f"### 신뢰도 {confidence:.2%}")
            with defended_column:
                st.image(TF.to_pil_image(result["image"][0]), caption="방어 후 이미지", width=224)
                _, name, confidence = result["defended_prediction"]
                st.metric("방어 후 예측", name)
                st.markdown(f"### 신뢰도 {confidence:.2%}")

            if result["defended_prediction"][0] == result["original_prediction"][0]:
                st.markdown(
                    '<span style="display:inline-block;background:#15803d;color:white;'
                    'border-radius:999px;padding:0.35rem 0.9rem;font-weight:700">'
                    '방어 성공! 원래대로 인식</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span style="display:inline-block;background:#6b7280;color:white;'
                    'border-radius:999px;padding:0.35rem 0.9rem;font-weight:700">'
                    '아직 속는 중</span>',
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
