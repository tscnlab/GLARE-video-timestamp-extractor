"""Download and validate the OCR models bundled in the Apptainer image."""

from collections.abc import Sequence
from pathlib import Path


MODEL_NAMES = ("PP-OCRv6_medium_rec",)
REQUIRED_MODEL_FILES = ("inference.json", "inference.pdiparams", "inference.yml")


def install_models(model_names: Sequence[str] = MODEL_NAMES) -> tuple[Path, ...]:
    """Install the requested PaddleOCR models and return their cache directories.

    Args:
        model_names: PaddleOCR recognition model names to download and validate.

    Returns:
        Paths to the installed model directories, in ``model_names`` order.

    Raises:
        RuntimeError: If PaddleOCR does not expose a model directory or an
            expected inference artifact is missing after installation.
    """
    from paddleocr import TextRecognition

    installed_paths = []
    for model_name in model_names:
        recognizer = None
        try:
            # Match the extractor's runtime configuration so the same model
            # variant is downloaded and its predictor is validated at build time.
            recognizer = TextRecognition(
                model_name=model_name,
                device="cpu",
                enable_mkldnn=False,
            )
            model_dir = getattr(recognizer.paddlex_predictor, "model_dir", None)
            if model_dir is None:
                raise RuntimeError(
                    f"PaddleOCR did not expose an installation path for {model_name}."
                )

            model_path = Path(model_dir)
            missing = [
                filename
                for filename in REQUIRED_MODEL_FILES
                if not (model_path / filename).is_file()
            ]
            if missing:
                raise RuntimeError(
                    f"Model {model_name} is missing required files: {', '.join(missing)}"
                )

            installed_paths.append(model_path)
            print(f"Installed {model_name} in {model_path}")
        finally:
            if recognizer is not None:
                recognizer.close()

    return tuple(installed_paths)


def main() -> None:
    """Install every OCR model required by the extractor."""
    install_models()


if __name__ == "__main__":
    main()
